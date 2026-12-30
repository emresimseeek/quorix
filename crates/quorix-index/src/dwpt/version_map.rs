//! Sharded concurrent `LiveVersionMap` with exact OpenSearch 3.10.1 optimistic concurrency
//! control.
//!
//! # Bounded window
//!
//! The map holds the entries of the documents that searchers cannot see yet, plus delete
//! tombstones. Once a [`PublishedIdLookup`] is installed ([`LiveVersionMap::set_published_lookup`])
//! the owner calls [`LiveVersionMap::retire_published`] after it published a segment set, which
//! drops every live entry whose document sits in a published segment. A lookup that misses the
//! map then asks the lookup, which resolves the `_id` against the `_id` tables of the published
//! segments (Bloom filter first, live documents only). Without an installed lookup the map keeps
//! every entry, as before.
//!
//! ## Readers and writers
//!
//! Writers of map entries (all hold the write lock of the id's stripe):
//! - `commit_write*` (index, create): replaces the entry with a live entry without a location,
//!   after validating the previous state; records a tombstone for the replaced document location.
//! - `commit_auto_generated*`: inserts a live entry without a location, no lookup (the id is
//!   unique by construction).
//! - `delete*` and `apply_replicated_delete`: replace the entry with a delete tombstone entry
//!   (`deleted == true`) and record a tombstone for the deleted document location.
//! - `attach_flushed_location` and `attach_flushed_segment`: set the location of the entry whose
//!   `seq_no` matches the flushed document; a flushed document that is no longer current gets a
//!   tombstone instead.
//! - `retire_published`: removes live entries located in published segments.
//! - [`SegmentSwap::relocate_entries`]: moves entries from merged-away segments to the merged one.
//!
//! Readers of the previous state: `validate_write`, `commit_write*`, `delete*`,
//! `delete_version_if_sequenced`, `apply_replicated_delete` and [`LiveVersionMap::get_or_published`]
//! (map entry first, published lookup on a miss). The raw map-only `get` is private so no caller
//! can mistake a miss for absence; use [`Self::is_unflushed_at`], [`Self::has_newer_live_write`] or
//! [`Self::live_len_excluding`] for map-only checks.
//!
//! ## Invariants
//!
//! 1. Per `_id` the authoritative state is the map entry if there is one. Without an entry it is
//!    the live document of the published segments, or "absent" if there is none.
//! 2. A live entry is removed only after the segment holding its document was published to the
//!    lookup, so the lookup returns the same `seq_no`, `primary_term`, `version` and location.
//! 3. A delete tombstone entry keeps the version of a deleted document, so external versions and
//!    `if_seq_no` checks still see it. It is removed only by [`LiveVersionMap::prune_deleted`],
//!    once it is older than `index.gc_deletes`, its `seq_no` is at or below the local checkpoint
//!    (every lower operation was processed, so a late out-of-order operation cannot overtake it)
//!    and no pending tombstone of the segment tombstone log has a `seq_no` at or below it (the
//!    delete is applied to the live docs of the published segments). Afterwards the `_id` is
//!    absent, exactly like an id OpenSearch no longer has a tombstone for.
//! 4. Every tombstone is recorded under the stripe lock of its `_id`, and a [`SegmentSwap`] holds
//!    all stripe locks. A swap therefore sees every tombstone naming a merged-away location, and no
//!    writer can still be holding a location of a segment that was swapped out.
//! 5. A published document whose location carries a pending tombstone counts as absent.
//! 6. With an explicit `_id` a writer holds the `docIdLock` of the id from validation to commit, so
//!    an id that was absent at validation is still absent at commit.

use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockWriteGuard};
use std::time::Instant;

use quorix_common::{
    Aligned64, CoarseMap, PrimaryTerm, QuorixError, QuorixResult, SegmentUlid, SeqNo, ShardId,
};

use crate::id_index::{IdIndexError, hash_doc_id};

/// Default number of cache-line-isolated `RwLock` shards inside [`LiveVersionMap`].
pub const DEFAULT_VERSION_MAP_SHARDS: usize = 64;

/// Maximum number of documents buffered in temporary vectors during flush attach/retire.
pub const FLUSH_DOC_BATCH: usize = 2_048;

/// Maximum permitted shard count inside [`LiveVersionMap`].
pub const MAX_VERSION_MAP_SHARDS: usize = 1024;

/// OpenSearch document versioning mode for optimistic concurrency checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VersionType {
    /// Internal monotonically increasing version numbers managed by the primary shard.
    #[default]
    Internal,
    /// Caller-managed version numbers requiring `provided > current`.
    External,
    /// Caller-managed version numbers requiring `provided >= current`.
    ExternalGte,
}

/// Optimistic concurrency precondition evaluated against [`LiveVersionMap`] under `docIdLock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ConcurrencyCheck {
    /// Unconditional write or delete.
    #[default]
    None,
    /// Exact OpenSearch `if_seq_no` + `if_primary_term` check (`if_seq_no = -2, if_primary_term = 0`
    /// asserts the document does not currently exist).
    IfSeqNoAndTerm {
        /// Required sequence number (`-2` = unassigned/absent, `>= 0` = assigned).
        if_seq_no: i64,
        /// Required primary term (`0` when `if_seq_no == -2`, `>= 1` otherwise).
        if_primary_term: u64,
    },
    /// Explicit `version` + `version_type` precondition.
    Version {
        /// Requested document version.
        version: u64,
        /// Comparison semantics ([`VersionType::Internal`], `External`, or `ExternalGte`).
        version_type: VersionType,
    },
}

impl ConcurrencyCheck {
    /// Returns `true` when this check imposes an explicit optimistic concurrency precondition.
    #[inline]
    #[must_use]
    pub const fn has_precondition(&self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Document write operation kind accepted by the DWPT write path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DocOpType {
    /// Insert or overwrite an existing document.
    Index,
    /// Insert only; fails with HTTP `409 version_conflict_engine_exception` if a live doc exists.
    Create,
    /// Delete the document and record a tombstone for any flushed segment location.
    Delete,
}

/// Outcome of a successful index or create operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexResultKind {
    /// Document did not previously exist (or had been deleted).
    Created,
    /// An existing live document was overwritten.
    Updated,
}

/// Outcome of a successful delete operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeleteResultKind {
    /// A live document existed and was marked deleted.
    Deleted,
    /// No live document existed for the requested `_id`.
    NotFound,
}

/// Latest committed version metadata tracked for a single document `_id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveVersionEntry {
    /// Last assigned shard sequence number.
    pub seq_no: SeqNo,
    /// Primary term active when `seq_no` was committed.
    pub primary_term: PrimaryTerm,
    /// Current document version.
    pub version: u64,
    /// `true` when this entry represents a delete tombstone.
    pub deleted: bool,
    /// Flushed `.qseg` segment currently holding the live version, if flushed and not deleted.
    pub segment_ulid: Option<SegmentUlid>,
    /// Segment-local document ordinal matching [`Self::segment_ulid`].
    pub doc_id: Option<u32>,
}

/// Tombstone recorded when a previously flushed `(segment_ulid, doc_id)` is superseded or deleted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TombstoneRef {
    /// Immutable segment containing the obsolete document ordinal.
    pub segment_ulid: SegmentUlid,
    /// Obsolete segment-local document ordinal to hide on subsequent NRT refreshes.
    pub doc_id: u32,
    /// Sequence number of the delete or superseding write.
    pub seq_no: SeqNo,
    /// NRT generation of the operation that made the document obsolete. A refresh whose cut
    /// generation is below it leaves the tombstone for the next refresh. `0` applies at the
    /// next refresh.
    pub nrt_generation: u64,
}

/// Result returned by [`LiveVersionMap::commit_write`] and [`LiveVersionMap::commit_auto_generated`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommittedWrite {
    /// Assigned shard sequence number.
    pub seq_no: SeqNo,
    /// Primary term recorded with the write.
    pub primary_term: PrimaryTerm,
    /// Resulting document version.
    pub version: u64,
    /// Whether the operation created a new document or updated a live one.
    pub result: IndexResultKind,
    /// Prior flushed `(segment_ulid, doc_id)` tombstoned by this overwrite, if any.
    pub tombstoned: Option<(SegmentUlid, u32)>,
}

/// Result returned by [`LiveVersionMap::delete`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeleteOpResult {
    /// Assigned shard sequence number (or [`SeqNo::UNASSIGNED`] on a no-op `not_found`).
    pub seq_no: SeqNo,
    /// Primary term supplied to the delete call.
    pub primary_term: PrimaryTerm,
    /// Resulting document version.
    pub version: u64,
    /// Whether a live document was deleted or not found.
    pub result: DeleteResultKind,
    /// Prior flushed `(segment_ulid, doc_id)` tombstoned by this delete, if any.
    pub tombstoned: Option<(SegmentUlid, u32)>,
}

/// Newest live version of an `_id` found in a published segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublishedVersion {
    /// Sequence number of the operation that wrote the document.
    pub seq_no: SeqNo,
    /// Primary term of that operation.
    pub primary_term: PrimaryTerm,
    /// Document version.
    pub version: u64,
    /// Published segment holding the document.
    pub segment_ulid: SegmentUlid,
    /// Segment-local ordinal of the document.
    pub doc_id: u32,
}

/// Resolves an `_id` against the segments that searchers can see.
///
/// Implementations must return the live document only (deleted documents of the published
/// segments are invisible) and must probe a Bloom filter before any dictionary lookup, because
/// every write of a new explicit `_id` ends up here.
pub trait PublishedIdLookup: Send + Sync + fmt::Debug {
    /// Returns the live version of `id`, where `hash` is [`hash_doc_id`] of `id`.
    fn lookup(&self, id: &str, hash: u64) -> Option<PublishedVersion>;
}

/// What a validation learned about the previous state of an `_id`, handed to the commit that
/// follows it under the same `docIdLock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Presence {
    /// Nothing is known; the commit resolves the previous state itself.
    Unknown,
    /// Neither the map nor the published segments knew the id, so the commit may skip the
    /// published lookup (invariant 6).
    Absent,
}

/// Capacity per stripe that a stripe keeps after [`LiveVersionMap::retire_published`] so the
/// next refresh window does not have to regrow its table from nothing.
const RETAINED_STRIPE_CAPACITY: usize = 1024;

#[derive(Debug)]
struct CheckpointState {
    checkpoint: i64,
    pending: BTreeSet<i64>,
}

impl CheckpointState {
    const fn new() -> Self {
        Self {
            checkpoint: SeqNo::NO_OPS_PERFORMED.as_i64(),
            pending: BTreeSet::new(),
        }
    }

    /// Declares every sequence number up to `seq_no` complete (recovery from a commit).
    fn advance_to(&mut self, seq_no: i64) -> i64 {
        if seq_no > self.checkpoint {
            self.checkpoint = seq_no;
            self.pending = self.pending.split_off(&(seq_no + 1));
            while let Some(&next) = self.pending.first() {
                if next == self.checkpoint + 1 {
                    self.pending.pop_first();
                    self.checkpoint = next;
                } else {
                    break;
                }
            }
        }
        self.checkpoint
    }

    fn mark_completed(&mut self, seq_no: i64) -> i64 {
        if seq_no <= self.checkpoint {
            return self.checkpoint;
        }
        if seq_no == self.checkpoint + 1 {
            self.checkpoint = seq_no;
            while let Some(&next) = self.pending.first() {
                if next == self.checkpoint + 1 {
                    self.pending.pop_first();
                    self.checkpoint = next;
                } else {
                    break;
                }
            }
        } else {
            self.pending.insert(seq_no);
        }
        self.checkpoint
    }
}

#[derive(Debug, Default)]
struct TombstoneLog {
    entries: Vec<TombstoneRef>,
    lookup: CoarseMap<(SegmentUlid, u32), SeqNo>,
}

impl TombstoneLog {
    /// Adds `tombstone`, or merges it into the entry of the same `(segment, doc)`: the merged
    /// entry applies at the smallest generation and keeps the smallest `seq_no`, so it never
    /// claims more coverage than its earliest operation; the lookup keeps the largest `seq_no`.
    fn insert(&mut self, tombstone: TombstoneRef) {
        let key = (tombstone.segment_ulid, tombstone.doc_id);
        if let Some(prev) = self.lookup.get_mut(&key) {
            if tombstone.seq_no > *prev {
                *prev = tombstone.seq_no;
            }
            if let Some(entry) = self
                .entries
                .iter_mut()
                .find(|t| (t.segment_ulid, t.doc_id) == key)
            {
                entry.nrt_generation = entry.nrt_generation.min(tombstone.nrt_generation);
                entry.seq_no = entry.seq_no.min(tombstone.seq_no);
            }
            return;
        }
        self.lookup.insert(key, tombstone.seq_no);
        self.entries.push(tombstone);
    }
}

/// Creation record of a delete tombstone entry, queued in deletion order so that pruning only
/// touches the entries that are old enough.
#[derive(Debug)]
struct DeleteStamp {
    /// [`LiveVersionMap::now_ms`] when the delete was recorded.
    at_ms: u64,
    /// `seq_no` of the delete; a stamp whose entry carries another `seq_no` is stale.
    seq_no: SeqNo,
    id: Arc<str>,
}

/// One stripe of the map. Delete tombstone entries live in their own table so that retiring
/// published entries and relocating entries after a merge only walk the live unpublished window,
/// not every delete that was ever made. `deleted_queue` orders them by deletion time for
/// [`LiveVersionMap::prune_deleted`]; stamps of entries that were replaced since are skipped.
#[derive(Debug, Default)]
struct VersionTable {
    live: CoarseMap<Box<str>, LiveVersionEntry>,
    deleted: CoarseMap<Arc<str>, LiveVersionEntry>,
    deleted_queue: VecDeque<DeleteStamp>,
    /// Versions that a write or delete replaced while they had no segment location yet, keyed
    /// by their `seq_no`: the superseding `seq_no` and the NRT generation of that operation.
    /// [`LiveVersionMap::attach_flushed_location`] takes the entry out and records the
    /// tombstone of the flushed copy under that generation. Nothing is stored for appends.
    superseded: CoarseMap<i64, (SeqNo, u64)>,
}

impl VersionTable {
    fn get(&self, id: &str) -> Option<&LiveVersionEntry> {
        self.live.get(id).or_else(|| self.deleted.get(id))
    }

    fn get_mut(&mut self, id: &str) -> Option<&mut LiveVersionEntry> {
        match self.live.get_mut(id) {
            Some(entry) => Some(entry),
            None => self.deleted.get_mut(id),
        }
    }

    /// Stores a live `entry` and drops the delete tombstone entry of the id, if any.
    fn insert(&mut self, id: Box<str>, entry: LiveVersionEntry) {
        debug_assert!(!entry.deleted);
        self.deleted.remove(&*id);
        self.live.insert(id, entry);
    }

    /// Stores a delete tombstone `entry` recorded at `now_ms` and drops the live entry of the id.
    fn insert_deleted(&mut self, id: Box<str>, entry: LiveVersionEntry, now_ms: u64) {
        debug_assert!(entry.deleted);
        self.live.remove(&*id);
        let id: Arc<str> = Arc::from(id);
        self.deleted_queue.push_back(DeleteStamp {
            at_ms: now_ms,
            seq_no: entry.seq_no,
            id: Arc::clone(&id),
        });
        self.deleted.insert(id, entry);
    }

    /// Number of delete tombstone entries.
    fn deleted_len(&self) -> usize {
        self.deleted.len()
    }

    /// Bucket capacity of the tombstone table plus its queue.
    #[cfg(test)]
    fn deleted_capacity(&self) -> usize {
        self.deleted.capacity() + self.deleted_queue.capacity()
    }

    fn len(&self) -> usize {
        self.live.len() + self.deleted.len()
    }

    fn is_empty(&self) -> bool {
        self.live.is_empty() && self.deleted.is_empty()
    }

    /// Number of entries that are not delete tombstones.
    fn live_len(&self) -> usize {
        self.live.len()
    }

    /// Bucket capacity of the live table (the one that grows and shrinks with the window).
    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.live.capacity()
    }
}
type VersionShard = Aligned64<RwLock<VersionTable>>;

/// Sharded concurrent `_id -> LiveVersionEntry` map with OpenSearch 3.10.1 optimistic concurrency
/// checks, contiguous `local_checkpoint` tracking, and NRT tombstone recording.
#[derive(Debug)]
pub struct LiveVersionMap {
    index_name: String,
    index_uuid: Option<String>,
    shard_id: ShardId,
    shards: Box<[VersionShard]>,
    shard_mask: usize,
    next_seq_no: AtomicI64,
    max_seq_no: AtomicI64,
    local_checkpoint: AtomicI64,
    checkpoint_tracker: Mutex<CheckpointState>,
    nrt_generation: AtomicU64,
    tombstones: RwLock<TombstoneLog>,
    published: OnceLock<Arc<dyn PublishedIdLookup>>,
    /// Origin of [`Self::now_ms`], the clock that stamps delete tombstone entries.
    epoch: Instant,
}

impl LiveVersionMap {
    /// Creates a new map with [`DEFAULT_VERSION_MAP_SHARDS`] (`64`) cache-line-isolated shards.
    #[must_use]
    pub fn new(index_name: impl Into<String>, shard_id: ShardId) -> Self {
        Self::with_shards(index_name, shard_id, DEFAULT_VERSION_MAP_SHARDS)
            .expect("default version map shard count is valid")
    }

    /// Creates a new map with an explicit power-of-two shard count in `1..=MAX_VERSION_MAP_SHARDS`.
    pub fn with_shards(
        index_name: impl Into<String>,
        shard_id: ShardId,
        shard_count: usize,
    ) -> QuorixResult<Self> {
        if shard_count == 0
            || shard_count > MAX_VERSION_MAP_SHARDS
            || !shard_count.is_power_of_two()
        {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid LiveVersionMap shard_count ({shard_count}): must be a power of two in 1..={MAX_VERSION_MAP_SHARDS}"
                ),
            });
        }
        let mut shards = Vec::with_capacity(shard_count);
        for _ in 0..shard_count {
            shards.push(Aligned64::new(RwLock::new(VersionTable::default())));
        }
        Ok(Self {
            index_name: index_name.into(),
            index_uuid: None,
            shard_id,
            shards: shards.into_boxed_slice(),
            shard_mask: shard_count - 1,
            next_seq_no: AtomicI64::new(0),
            max_seq_no: AtomicI64::new(SeqNo::NO_OPS_PERFORMED.as_i64()),
            local_checkpoint: AtomicI64::new(SeqNo::NO_OPS_PERFORMED.as_i64()),
            checkpoint_tracker: Mutex::new(CheckpointState::new()),
            nrt_generation: AtomicU64::new(0),
            tombstones: RwLock::new(TombstoneLog::default()),
            published: OnceLock::new(),
            epoch: Instant::now(),
        })
    }

    /// Installs the lookup that resolves ids missing from the map against the published
    /// segments. Only the first call takes effect; returns `false` if one was installed already.
    ///
    /// From then on the owner is expected to call [`Self::retire_published`] whenever it publishes
    /// segments (invariant 2).
    pub fn set_published_lookup(&self, lookup: Arc<dyn PublishedIdLookup>) -> bool {
        self.published.set(lookup).is_ok()
    }

    /// Attaches an optional OpenSearch `index_uuid` included in `409` conflict envelopes.
    #[must_use]
    pub fn with_index_uuid(mut self, index_uuid: impl Into<String>) -> Self {
        self.index_uuid = Some(index_uuid.into());
        self
    }

    /// Returns the index name associated with this shard version map.
    #[inline]
    #[must_use]
    pub fn index_name(&self) -> &str {
        &self.index_name
    }

    /// Returns the optional index UUID included in error envelopes.
    #[inline]
    #[must_use]
    pub fn index_uuid(&self) -> Option<&str> {
        self.index_uuid.as_deref()
    }

    /// Returns the shard identifier associated with this version map.
    #[inline]
    #[must_use]
    pub const fn shard_id(&self) -> ShardId {
        self.shard_id
    }

    /// Returns the number of internal `RwLock` shards.
    #[inline]
    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Looks up the map entry for `id` (including delete tombstones). Restricted to unit tests so
    /// production code always goes through [`Self::get_or_published`].
    #[cfg(test)]
    #[must_use]
    pub fn get(&self, id: &str) -> Option<LiveVersionEntry> {
        let idx = self.shard_index(id);
        let guard = self.shards[idx]
            .0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.get(id).copied()
    }

    /// Returns `true` when `id` is tracked as a live, not-yet-flushed entry at `seq_no`.
    /// Never consults the published lookup: a flushed-and-retired entry returns `false`.
    #[must_use]
    pub fn is_unflushed_at(&self, id: &str, seq_no: SeqNo) -> bool {
        let idx = self.shard_index(id);
        let guard = self.shards[idx]
            .0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .live
            .get(id)
            .is_some_and(|entry| entry.segment_ulid.is_none() && entry.seq_no == seq_no)
    }

    /// Returns `true` when `id` has a live entry in the map with a sequence number above `seq_no`.
    /// Never consults the published lookup (already-flushed entries are absent from `pending`).
    #[must_use]
    pub fn has_newer_live_write(&self, id: &str, seq_no: u64) -> bool {
        let idx = self.shard_index(id);
        let guard = self.shards[idx]
            .0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .live
            .get(id)
            .is_some_and(|entry| u64::try_from(entry.seq_no.as_i64()).is_ok_and(|s| s > seq_no))
    }

    /// Runs `f` with the authoritative version of `id` (map entry, or published lookup on a miss)
    /// while holding the id's stripe read lock, so no flush attachment, retirement, overwrite, or
    /// delete of `id` can race with `f`.
    pub fn with_entry_locked<R>(
        &self,
        id: &str,
        f: impl FnOnce(Option<LiveVersionEntry>) -> R,
    ) -> R {
        let hash = hash_doc_id(id);
        let guard = self.shards[self.stripe_for_hash(hash)]
            .0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let entry = self.previous_state(&guard, id, hash, Presence::Unknown);
        f(entry)
    }

    /// Acquires read locks on every stripe in ascending order so callers can read segment
    /// snapshots alongside live entry counts without racing a concurrent retirement.
    pub fn with_locked_counts<R>(&self, f: impl FnOnce(VersionMapCounts<'_>) -> R) -> R {
        let mut guards = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            guards.push(
                shard
                    .0
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            );
        }
        f(VersionMapCounts { guards })
    }

    /// Looks up the latest version of `id`: the map entry if there is one, otherwise the live
    /// document of the published segments.
    #[must_use]
    pub fn get_or_published(&self, id: &str) -> Option<LiveVersionEntry> {
        let hash = hash_doc_id(id);
        let guard = self.shards[self.stripe_for_hash(hash)]
            .0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.previous_state(&guard, id, hash, Presence::Unknown)
    }

    /// Returns the total number of tracked `_id` entries across all shards (including tombstones).
    #[must_use]
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| {
                shard
                    .0
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len()
            })
            .sum()
    }

    /// Returns the number of entries that are not delete tombstones. With a published lookup
    /// installed these are the live documents that searchers cannot see yet.
    #[must_use]
    pub fn live_len(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| {
                shard
                    .0
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .live_len()
            })
            .sum()
    }

    /// Returns the number of live entries that are not located in a segment matching `exclude`.
    /// Used by rollover counting to avoid double-counting flushed segments between registration
    /// and retirement.
    #[must_use]
    pub fn live_len_excluding(&self, exclude: impl Fn(SegmentUlid) -> bool) -> usize {
        self.shards
            .iter()
            .map(|shard| {
                shard
                    .0
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .live
                    .values()
                    .filter(|entry| entry.segment_ulid.is_none_or(|ulid| !exclude(ulid)))
                    .count()
            })
            .sum()
    }

    /// Returns `true` when no `_id` entries are currently tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.shards.iter().all(|shard| {
            shard
                .0
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_empty()
        })
    }

    /// Returns the highest allocated shard sequence number (`-1` before the first operation).
    #[inline]
    #[must_use]
    pub fn max_seq_no(&self) -> SeqNo {
        let raw = self.max_seq_no.load(Ordering::Acquire);
        SeqNo::from_raw(raw).unwrap_or(SeqNo::NO_OPS_PERFORMED)
    }

    /// Ensures the next allocated shard sequence number is at least `min_next_seq_no`.
    ///
    /// Used after disk/WAL recovery to seed the in-memory sequence counter strictly above
    /// `max(committed_max_seq_no, replayed_max_seq_no)` so restarted writes never reuse
    /// sequence numbers from before a crash.
    pub fn advance_seq_no(&self, min_next_seq_no: u64) {
        let next = i64::try_from(min_next_seq_no).unwrap_or(i64::MAX);
        self.next_seq_no.fetch_max(next, Ordering::AcqRel);
        if next > 0 {
            let completed = next - 1;
            self.max_seq_no.fetch_max(completed, Ordering::AcqRel);
            let mut tracker = self
                .checkpoint_tracker
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let advanced = tracker.advance_to(completed);
            self.local_checkpoint.fetch_max(advanced, Ordering::AcqRel);
        }
    }

    /// Ensures the next allocated shard sequence number is at least `min_next_seq_no` without
    /// advancing `max_seq_no` or `local_checkpoint`.
    ///
    /// Used after promotion when another in-sync copy reported a higher `max_seq_no` so new
    /// writes never reuse sequence numbers that another copy may already hold.
    pub fn raise_next_seq_no(&self, min_next_seq_no: u64) {
        let next = i64::try_from(min_next_seq_no).unwrap_or(i64::MAX);
        self.next_seq_no.fetch_max(next, Ordering::AcqRel);
    }

    /// Lets every sequence number up to the highest one that was seen count as completed, so
    /// holes that no operation will ever fill (a crash between taking a number and logging it)
    /// do not hold the checkpoint back. Only a node that is not replicated may do this.
    pub fn complete_holes(&self) {
        let max = self.max_seq_no.load(Ordering::Acquire);
        let mut tracker = self
            .checkpoint_tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let advanced = tracker.advance_to(max);
        self.local_checkpoint.fetch_max(advanced, Ordering::AcqRel);
    }

    /// The sequence numbers between the local checkpoint and the highest one seen that are not
    /// completed, up to `limit` of them.
    pub fn missing_seq_nos(&self, limit: usize) -> Vec<SeqNo> {
        let tracker = self
            .checkpoint_tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let max = self.max_seq_no.load(Ordering::Acquire);
        let mut out = Vec::new();
        let mut seq = tracker.checkpoint + 1;
        while seq <= max && out.len() < limit {
            if !tracker.pending.contains(&seq)
                && let Ok(seq_no) = SeqNo::from_raw(seq)
            {
                out.push(seq_no);
            }
            seq += 1;
        }
        out
    }

    /// Records a sequence number that recovery or a copy takes over, so the next local number
    /// lies above it. It is not completed here.
    pub fn note_seq_no(&self, seq_no: SeqNo) {
        self.note_external_seq_no(seq_no);
    }

    /// Returns the highest contiguous completed shard sequence number (`-1` before completion).
    #[inline]
    #[must_use]
    pub fn local_checkpoint(&self) -> SeqNo {
        let raw = self.local_checkpoint.load(Ordering::Acquire);
        SeqNo::from_raw(raw).unwrap_or(SeqNo::NO_OPS_PERFORMED)
    }

    /// Returns the current NRT refresh generation counter.
    #[inline]
    #[must_use]
    pub fn nrt_generation(&self) -> u64 {
        self.nrt_generation.load(Ordering::Acquire)
    }

    /// Atomically increments the NRT generation counter and returns the new value.
    #[inline]
    pub fn bump_nrt_generation(&self) -> u64 {
        self.nrt_generation.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Returns a snapshot copy of all recorded tombstones.
    #[must_use]
    pub fn tombstones(&self) -> Vec<TombstoneRef> {
        let guard = self
            .tombstones
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.entries.clone()
    }

    /// Returns the number of recorded tombstones pending `.del` materialization.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        let guard = self
            .tombstones
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.entries.len()
    }

    /// Returns how many pending tombstones name a document of a segment for which `in_segments`
    /// returns `true`.
    pub fn tombstone_count_in(&self, in_segments: impl Fn(SegmentUlid) -> bool) -> usize {
        self.tombstones
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entries
            .iter()
            .filter(|t| in_segments(t.segment_ulid))
            .count()
    }

    /// Returns `true` when `(segment_ulid, doc_id)` has been tombstoned by a delete or overwrite.
    #[must_use]
    pub fn is_tombstoned(&self, segment_ulid: SegmentUlid, doc_id: u32) -> bool {
        let guard = self
            .tombstones
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.lookup.contains_key(&(segment_ulid, doc_id))
    }

    /// Drains all accumulated tombstones and clears the pending lookup table.
    pub fn drain_tombstones(&self) -> Vec<TombstoneRef> {
        let mut guard = self
            .tombstones
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.lookup.clear();
        std::mem::take(&mut guard.entries)
    }

    /// Drains the tombstones whose generation is at most `generation` (the cut of a refresh).
    /// The others, and their lookup entries, stay in the log, so [`Self::is_tombstoned`] keeps
    /// answering for them.
    pub fn drain_tombstones_through(&self, generation: u64) -> Vec<TombstoneRef> {
        let mut guard = self
            .tombstones
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.entries.iter().all(|t| t.nrt_generation <= generation) {
            guard.lookup.clear();
            return std::mem::take(&mut guard.entries);
        }
        let entries = std::mem::take(&mut guard.entries);
        let (drained, kept): (Vec<TombstoneRef>, Vec<TombstoneRef>) = entries
            .into_iter()
            .partition(|t| t.nrt_generation <= generation);
        guard.lookup.clear();
        for tombstone in &kept {
            let key = (tombstone.segment_ulid, tombstone.doc_id);
            match guard.lookup.get_mut(&key) {
                Some(seq_no) => {
                    if tombstone.seq_no > *seq_no {
                        *seq_no = tombstone.seq_no;
                    }
                }
                None => {
                    guard.lookup.insert(key, tombstone.seq_no);
                }
            }
        }
        guard.entries = kept;
        drained
    }

    /// Puts tombstones back that a refresh drained but could not apply because the segment they
    /// name is not published yet (it was flushed after the refresh took its segment list).
    pub fn requeue_tombstones(&self, tombstones: impl IntoIterator<Item = TombstoneRef>) {
        let mut guard = self
            .tombstones
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for tombstone in tombstones {
            guard.insert(tombstone);
        }
    }

    /// Forgets the superseded-version records of operations at or before `generation`. Once
    /// every flush that was in flight at that cut has finished, each such record was either
    /// taken by [`Self::attach_flushed_location`] or belongs to a buffer that is gone. Returns
    /// the number of dropped records.
    pub fn purge_superseded_through(&self, generation: u64) -> usize {
        let mut dropped = 0usize;
        for shard in &self.shards {
            if shard
                .0
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .superseded
                .is_empty()
            {
                continue;
            }
            let mut table = shard
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let before = table.superseded.len();
            table.superseded.retain(|_, (_, g)| *g > generation);
            dropped += before - table.superseded.len();
            if table.superseded.is_empty() && table.superseded.capacity() > 64 {
                table.superseded.shrink_to(0);
            }
        }
        dropped
    }

    /// Number of superseded-version records held (see [`Self::purge_superseded_through`]).
    #[must_use]
    pub fn superseded_len(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| {
                shard
                    .0
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .superseded
                    .len()
            })
            .sum()
    }

    /// Performs a read-only optimistic concurrency validation for an index or create operation.
    ///
    /// Returns `(next_version, result_kind)` when the write is allowed, or
    /// [`QuorixError::VersionConflict`] (HTTP `409`) / [`QuorixError::IllegalArgument`] (HTTP `400`).
    pub fn validate_write(
        &self,
        id: &str,
        op_type: DocOpType,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<(u64, IndexResultKind)> {
        self.validate_write_probe(id, op_type, concurrency)
            .map(|(version, kind, _)| (version, kind))
    }

    /// [`Self::validate_write`] that also reports whether the id was known at all.
    pub(crate) fn validate_write_probe(
        &self,
        id: &str,
        op_type: DocOpType,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<(u64, IndexResultKind, Presence)> {
        if id.is_empty() {
            return Err(QuorixError::from(IdIndexError::EmptyDocumentId));
        }
        if op_type == DocOpType::Delete {
            return Err(QuorixError::IllegalArgument {
                reason: "DocOpType::Delete must be executed via LiveVersionMap::delete".to_owned(),
            });
        }
        let hash = hash_doc_id(id);
        let guard = self.shards[self.stripe_for_hash(hash)]
            .0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let existing = self.previous_state(&guard, id, hash, Presence::Unknown);
        let presence = if existing.is_none() {
            Presence::Absent
        } else {
            Presence::Unknown
        };
        let (version, kind) = self.validate_entry(id, op_type, concurrency, existing.as_ref())?;
        Ok((version, kind, presence))
    }

    /// Validates preconditions, allocates a shard `seq_no`, updates `_id`, and records any
    /// superseded flushed `(segment_ulid, doc_id)` tombstone.
    ///
    /// Callers must call [`Self::mark_seq_no_completed`] once the write is durable/buffered in DWPT.
    pub fn commit_write(
        &self,
        id: &str,
        op_type: DocOpType,
        concurrency: ConcurrencyCheck,
        primary_term: PrimaryTerm,
    ) -> QuorixResult<CommittedWrite> {
        self.commit_write_internal(
            id,
            op_type,
            concurrency,
            primary_term,
            None,
            Presence::Unknown,
        )
    }

    /// Commits a write after a validation that reported `presence` under the same `docIdLock`.
    pub(crate) fn commit_write_hinted(
        &self,
        id: &str,
        op_type: DocOpType,
        concurrency: ConcurrencyCheck,
        primary_term: PrimaryTerm,
        presence: Presence,
    ) -> QuorixResult<CommittedWrite> {
        self.commit_write_internal(id, op_type, concurrency, primary_term, None, presence)
    }

    /// Commits a write whose sequence number was reserved before its WAL append; the version is
    /// the one the caller validated under the same `docIdLock`.
    pub(crate) fn commit_write_with_seq_no(
        &self,
        id: &str,
        op_type: DocOpType,
        concurrency: ConcurrencyCheck,
        primary_term: PrimaryTerm,
        seq_no: SeqNo,
        presence: Presence,
    ) -> QuorixResult<CommittedWrite> {
        self.commit_write_internal(
            id,
            op_type,
            concurrency,
            primary_term,
            Some(seq_no),
            presence,
        )
    }

    /// Commits an operation of another copy or of the WAL with exactly its sequence number and,
    /// when known, its version (`None`: the version that follows the current one). An operation
    /// whose sequence number is not above the one stored for the id changes nothing and gives
    /// `None`; its sequence number still counts as completed.
    pub(crate) fn commit_replicated_write(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        seq_no: SeqNo,
        version: Option<u64>,
        presence: Presence,
    ) -> QuorixResult<Option<CommittedWrite>> {
        if id.is_empty() {
            return Err(QuorixError::from(IdIndexError::EmptyDocumentId));
        }
        let hash = hash_doc_id(id);
        let idx = self.stripe_for_hash(hash);
        let committed = {
            let mut guard = self.shards[idx]
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let existing = self.previous_state(&guard, id, hash, presence);
            if existing.is_some_and(|e| e.seq_no >= seq_no) {
                None
            } else {
                let live = existing.filter(|e| !e.deleted);
                let version =
                    version.unwrap_or_else(|| existing.map_or(1, |e| e.version.saturating_add(1)));
                let tombstoned = live.and_then(|e| match (e.segment_ulid, e.doc_id) {
                    (Some(ulid), Some(doc_id)) => Some((ulid, doc_id)),
                    _ => None,
                });
                guard.insert(
                    id.into(),
                    LiveVersionEntry {
                        seq_no,
                        primary_term,
                        version,
                        deleted: false,
                        segment_ulid: None,
                        doc_id: None,
                    },
                );
                if let Some((segment_ulid, doc_id)) = tombstoned {
                    self.record_tombstone(segment_ulid, doc_id, seq_no);
                } else if let Some(e) = existing {
                    self.note_superseded(&mut guard, e, seq_no);
                }
                Some(CommittedWrite {
                    seq_no,
                    primary_term,
                    version,
                    result: if live.is_some() {
                        IndexResultKind::Updated
                    } else {
                        IndexResultKind::Created
                    },
                    tombstoned,
                })
            }
        };
        self.note_external_seq_no(seq_no);
        Ok(committed)
    }

    fn commit_write_internal(
        &self,
        id: &str,
        op_type: DocOpType,
        concurrency: ConcurrencyCheck,
        primary_term: PrimaryTerm,
        preassigned_seq_no: Option<SeqNo>,
        presence: Presence,
    ) -> QuorixResult<CommittedWrite> {
        if id.is_empty() {
            return Err(QuorixError::from(IdIndexError::EmptyDocumentId));
        }
        if op_type == DocOpType::Delete {
            return Err(QuorixError::IllegalArgument {
                reason: "DocOpType::Delete must be executed via LiveVersionMap::delete".to_owned(),
            });
        }

        let hash = hash_doc_id(id);
        let idx = self.stripe_for_hash(hash);
        let (seq_no, version, result, tombstoned) = {
            let mut guard = self.shards[idx]
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let existing = self.previous_state(&guard, id, hash, presence);
            let (next_version, result) =
                self.validate_entry(id, op_type, concurrency, existing.as_ref())?;
            let seq_no = match preassigned_seq_no {
                Some(seq_no) => seq_no,
                None => self.allocate_seq_no()?,
            };
            let tombstoned = existing.and_then(|e| {
                if !e.deleted {
                    match (e.segment_ulid, e.doc_id) {
                        (Some(ulid), Some(doc_id)) => Some((ulid, doc_id)),
                        _ => None,
                    }
                } else {
                    None
                }
            });
            guard.insert(
                id.into(),
                LiveVersionEntry {
                    seq_no,
                    primary_term,
                    version: next_version,
                    deleted: false,
                    segment_ulid: None,
                    doc_id: None,
                },
            );
            if let Some((segment_ulid, doc_id)) = tombstoned {
                self.record_tombstone(segment_ulid, doc_id, seq_no);
            } else if let Some(e) = existing {
                self.note_superseded(&mut guard, e, seq_no);
            }
            (seq_no, next_version, result, tombstoned)
        };

        if preassigned_seq_no.is_some() {
            self.note_external_seq_no(seq_no);
        }

        Ok(CommittedWrite {
            seq_no,
            primary_term,
            version,
            result,
            tombstoned,
        })
    }

    /// Append-only fast-path for server-generated unique [`crate::id_index::FlakeId`]s.
    ///
    /// Allocates a shard `seq_no` and inserts the entry directly without checking prior existence
    /// or evaluating optimistic concurrency rules.
    pub fn commit_auto_generated(
        &self,
        id: String,
        primary_term: PrimaryTerm,
    ) -> QuorixResult<CommittedWrite> {
        self.commit_auto_internal(id, primary_term, None)
    }

    /// Commits an auto-generated-ID write using a previously reserved sequence number.
    pub(crate) fn commit_auto_generated_with_seq_no(
        &self,
        id: String,
        primary_term: PrimaryTerm,
        seq_no: SeqNo,
    ) -> QuorixResult<CommittedWrite> {
        self.commit_auto_internal(id, primary_term, Some(seq_no))
    }

    fn commit_auto_internal(
        &self,
        id: String,
        primary_term: PrimaryTerm,
        preassigned_seq_no: Option<SeqNo>,
    ) -> QuorixResult<CommittedWrite> {
        let seq_no = match preassigned_seq_no {
            Some(seq_no) => seq_no,
            None => self.allocate_seq_no()?,
        };
        let idx = self.shard_index(&id);
        {
            let mut guard = self.shards[idx]
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.insert(
                id.into_boxed_str(),
                LiveVersionEntry {
                    seq_no,
                    primary_term,
                    version: 1,
                    deleted: false,
                    segment_ulid: None,
                    doc_id: None,
                },
            );
        }
        if preassigned_seq_no.is_some() {
            self.note_external_seq_no(seq_no);
        }
        Ok(CommittedWrite {
            seq_no,
            primary_term,
            version: 1,
            result: IndexResultKind::Created,
            tombstoned: None,
        })
    }

    /// Marks `seq_no` completed and advances `local_checkpoint` across any contiguous prefix.
    pub fn mark_seq_no_completed(&self, seq_no: SeqNo) -> SeqNo {
        if !seq_no.is_assigned() {
            return self.local_checkpoint();
        }
        let mut tracker = self
            .checkpoint_tracker
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let advanced = tracker.mark_completed(seq_no.as_i64());
        self.local_checkpoint.fetch_max(advanced, Ordering::AcqRel);
        SeqNo::from_raw(advanced).unwrap_or(SeqNo::NO_OPS_PERFORMED)
    }

    /// Executes a delete against `LiveVersionMap`, enforcing OpenSearch 3.10.1 optimistic
    /// concurrency rules, incrementing version, and recording any flushed tombstone.
    pub fn delete(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<DeleteOpResult> {
        self.delete_internal(id, primary_term, concurrency, None)
    }

    /// Executes a delete using a previously reserved sequence number.
    pub(crate) fn delete_with_reserved_seq(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        concurrency: ConcurrencyCheck,
        reserved_seq_no: Option<SeqNo>,
    ) -> QuorixResult<DeleteOpResult> {
        self.delete_internal(id, primary_term, concurrency, reserved_seq_no)
    }

    /// Validates a delete and returns the version it will get when it allocates a sequence
    /// number. Every valid delete (including of a missing document) is sequenced and persisted.
    pub(crate) fn delete_version_if_sequenced(
        &self,
        id: &str,
        concurrency: ConcurrencyCheck,
    ) -> QuorixResult<Option<u64>> {
        if id.is_empty() {
            return Err(QuorixError::from(IdIndexError::EmptyDocumentId));
        }
        let hash = hash_doc_id(id);
        let guard = self.shards[self.stripe_for_hash(hash)]
            .0
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let existing = self.previous_state(&guard, id, hash, Presence::Unknown);
        let (version, _result) = self.validate_delete_entry(id, concurrency, existing.as_ref())?;
        Ok(Some(version))
    }

    /// Applies a delete of another copy or of the WAL with exactly its sequence number and,
    /// when known, its version (`None`: the version that follows the current one). A delete
    /// whose sequence number is not above the one stored for the id changes nothing and gives
    /// `None`. The sequence number counts as completed either way.
    pub fn apply_replicated_delete(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        seq_no: SeqNo,
        version: Option<u64>,
        previous_version: u64,
        segment_location: Option<(SegmentUlid, u32)>,
    ) -> QuorixResult<Option<DeleteOpResult>> {
        if id.is_empty() {
            return Err(QuorixError::from(IdIndexError::EmptyDocumentId));
        }
        let hash = hash_doc_id(id);
        let idx = self.stripe_for_hash(hash);
        let applied = {
            let mut guard = self.shards[idx]
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let existing = self.previous_state(&guard, id, hash, Presence::Unknown);
            if existing.is_some_and(|e| e.seq_no >= seq_no) {
                None
            } else {
                let tombstoned = existing
                    .filter(|e| !e.deleted)
                    .and_then(|e| match (e.segment_ulid, e.doc_id) {
                        (Some(ulid), Some(doc_id)) => Some((ulid, doc_id)),
                        _ => None,
                    })
                    .or(segment_location);
                let version = version.unwrap_or_else(|| match existing {
                    Some(entry) if entry.deleted => entry.version,
                    Some(entry) => entry.version.saturating_add(1),
                    None => previous_version.saturating_add(1).max(1),
                });
                let now_ms = self.now_ms();
                guard.insert_deleted(
                    id.into(),
                    LiveVersionEntry {
                        seq_no,
                        primary_term,
                        version,
                        deleted: true,
                        segment_ulid: None,
                        doc_id: None,
                    },
                    now_ms,
                );
                if let Some((segment_ulid, doc_id)) = tombstoned {
                    self.record_tombstone(segment_ulid, doc_id, seq_no);
                }
                if let Some(e) = existing {
                    self.note_superseded(&mut guard, e, seq_no);
                }
                Some(DeleteOpResult {
                    seq_no,
                    primary_term,
                    version,
                    result: DeleteResultKind::Deleted,
                    tombstoned,
                })
            }
        };
        self.note_external_seq_no(seq_no);
        self.mark_seq_no_completed(seq_no);
        Ok(applied)
    }

    fn delete_internal(
        &self,
        id: &str,
        primary_term: PrimaryTerm,
        concurrency: ConcurrencyCheck,
        reserved_seq_no: Option<SeqNo>,
    ) -> QuorixResult<DeleteOpResult> {
        if id.is_empty() {
            return Err(QuorixError::from(IdIndexError::EmptyDocumentId));
        }

        let hash = hash_doc_id(id);
        let idx = self.stripe_for_hash(hash);
        let outcome = {
            let mut guard = self.shards[idx]
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let existing = self.previous_state(&guard, id, hash, Presence::Unknown);
            let (next_version, result) =
                self.validate_delete_entry(id, concurrency, existing.as_ref())?;

            match result {
                DeleteResultKind::Deleted => {
                    let seq_no = match reserved_seq_no {
                        Some(seq_no) => seq_no,
                        None => self.allocate_seq_no()?,
                    };
                    let tombstoned = existing.and_then(|e| match (e.segment_ulid, e.doc_id) {
                        (Some(ulid), Some(doc_id)) => Some((ulid, doc_id)),
                        _ => None,
                    });
                    let now_ms = self.now_ms();
                    guard.insert_deleted(
                        id.into(),
                        LiveVersionEntry {
                            seq_no,
                            primary_term,
                            version: next_version,
                            deleted: true,
                            segment_ulid: None,
                            doc_id: None,
                        },
                        now_ms,
                    );
                    if let Some((segment_ulid, doc_id)) = tombstoned {
                        self.record_tombstone(segment_ulid, doc_id, seq_no);
                    } else if let Some(e) = existing {
                        self.note_superseded(&mut guard, e, seq_no);
                    }
                    (seq_no, next_version, result, tombstoned, true)
                }
                DeleteResultKind::NotFound => {
                    // OpenSearch InternalEngine.delete sequences every delete of a missing document,
                    // records a tombstone (respecting index.gc_deletes), and replicates it.
                    let seq_no = match reserved_seq_no {
                        Some(seq_no) => seq_no,
                        None => self.allocate_seq_no()?,
                    };
                    let now_ms = self.now_ms();
                    guard.insert_deleted(
                        id.into(),
                        LiveVersionEntry {
                            seq_no,
                            primary_term,
                            version: next_version,
                            deleted: true,
                            segment_ulid: None,
                            doc_id: None,
                        },
                        now_ms,
                    );
                    (seq_no, next_version, result, None, true)
                }
            }
        };

        let (seq_no, version, result, tombstoned, allocated_seq) = outcome;
        if allocated_seq {
            self.mark_seq_no_completed(seq_no);
        }

        Ok(DeleteOpResult {
            seq_no,
            primary_term,
            version,
            result,
            tombstoned,
        })
    }

    /// Associates a newly flushed `(segment_ulid, doc_id)` with `id` only if `seq_no` is still the
    /// live current entry. Otherwise records `(segment_ulid, doc_id)` as a tombstone immediately
    /// so superseded or deleted flushed docs stay invisible on subsequent NRT refreshes.
    ///
    /// The tombstone carries the sequence number and NRT generation of the operation that
    /// superseded this version (see [`VersionTable::superseded`]), so a refresh applies it
    /// exactly when that operation is part of the refresh. Without such a record the
    /// tombstone takes the current entry's `seq_no` and a fresh generation; when the id is gone
    /// from the map it applies at the next refresh.
    pub fn attach_flushed_location(
        &self,
        id: &str,
        seq_no: SeqNo,
        segment_ulid: SegmentUlid,
        doc_id: u32,
    ) -> bool {
        self.attach_flushed_location_with_hash(id, hash_doc_id(id), seq_no, segment_ulid, doc_id)
    }

    fn attach_flushed_location_with_hash(
        &self,
        id: &str,
        hash: u64,
        seq_no: SeqNo,
        segment_ulid: SegmentUlid,
        doc_id: u32,
    ) -> bool {
        let idx = self.stripe_for_hash(hash);
        let mut guard = self.shards[idx]
            .0
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let current_seq_no = match guard.get_mut(id) {
            Some(entry) if !entry.deleted && entry.seq_no == seq_no => {
                entry.segment_ulid = Some(segment_ulid);
                entry.doc_id = Some(doc_id);
                return true;
            }
            Some(entry) => Some(entry.seq_no),
            None => None,
        };
        let (tombstone_seq, generation) = match guard.superseded.remove(&seq_no.as_i64()) {
            Some((superseding, generation)) => (superseding, generation),
            None => match current_seq_no {
                Some(current) => (current, self.bump_nrt_generation()),
                None => (seq_no, 0),
            },
        };
        self.record_tombstone_at(segment_ulid, doc_id, tombstone_seq, generation);
        false
    }

    /// Attaches all flushed `(id, seq_no, doc_id)` entries for `segment_ulid` and advances the
    /// NRT generation once. Returns the count of entries still live in the map.
    pub fn attach_flushed_segment(
        &self,
        segment_ulid: SegmentUlid,
        docs: &[(String, SeqNo, u32)],
    ) -> usize {
        let mut live = 0usize;
        for (id, seq_no, doc_id) in docs {
            if self.attach_flushed_location(id, *seq_no, segment_ulid, *doc_id) {
                live += 1;
            }
        }
        self.bump_nrt_generation();
        live
    }

    /// Like [`Self::attach_flushed_segment`], reusing precomputed `XXH3-64` hashes.
    pub fn attach_flushed_segment_with_hashes(
        &self,
        segment_ulid: SegmentUlid,
        docs: &[(String, SeqNo, u32)],
        hashes: &[u64],
    ) -> usize {
        let mut live = 0usize;
        for ((id, seq_no, doc_id), &hash) in docs.iter().zip(hashes.iter()) {
            if self.attach_flushed_location_with_hash(id, hash, *seq_no, segment_ulid, *doc_id) {
                live += 1;
            }
        }
        self.bump_nrt_generation();
        live
    }

    /// Attaches borrowed `(id, seq_no, doc_id)` entries reusing precomputed `XXH3-64` hashes.
    pub fn attach_flushed_refs_with_hashes(
        &self,
        segment_ulid: SegmentUlid,
        docs: &[(&str, SeqNo, u32)],
        hashes: &[u64],
        bump_generation: bool,
    ) -> usize {
        let mut live = 0usize;
        for (&(id, seq_no, doc_id), &hash) in docs.iter().zip(hashes.iter()) {
            if self.attach_flushed_location_with_hash(id, hash, seq_no, segment_ulid, doc_id) {
                live += 1;
            }
        }
        if bump_generation {
            self.bump_nrt_generation();
        }
        live
    }

    /// Drops live entries belonging to `segment_ulid` using the flushed segment's own document
    /// list and precomputed hashes in bounded batches instead of scanning every stripe of the map
    /// or allocating a vector proportional to segment size.
    pub fn retire_segment_docs(
        &self,
        segment_ulid: SegmentUlid,
        docs: &[(String, SeqNo, u32)],
        hashes: &[u64],
    ) -> usize {
        if self.published.get().is_none() || docs.is_empty() || docs.len() != hashes.len() {
            return 0;
        }
        let stripe_count = self.shards.len();
        let mut counts = vec![0usize; stripe_count];
        let mut offsets = vec![0usize; stripe_count + 1];
        let mut cursor = vec![0usize; stripe_count];
        let mut grouped = Vec::with_capacity(docs.len().min(FLUSH_DOC_BATCH));
        let mut refs = Vec::with_capacity(docs.len().min(FLUSH_DOC_BATCH));
        let mut dropped = 0usize;
        for (doc_chunk, hash_chunk) in docs
            .chunks(FLUSH_DOC_BATCH)
            .zip(hashes.chunks(FLUSH_DOC_BATCH))
        {
            refs.clear();
            refs.extend(
                doc_chunk
                    .iter()
                    .map(|(id, seq_no, doc_id)| (id.as_str(), *seq_no, *doc_id)),
            );
            dropped += self.retire_segment_batch(
                segment_ulid,
                &refs,
                hash_chunk,
                &mut counts,
                &mut offsets,
                &mut cursor,
                &mut grouped,
            );
        }
        dropped
    }

    /// Borrowed variant of [`Self::retire_segment_docs`], processing in bounded batches.
    pub fn retire_segment_doc_refs(
        &self,
        segment_ulid: SegmentUlid,
        docs: &[(&str, SeqNo, u32)],
        hashes: &[u64],
    ) -> usize {
        if self.published.get().is_none() || docs.is_empty() || docs.len() != hashes.len() {
            return 0;
        }
        let stripe_count = self.shards.len();
        let mut counts = vec![0usize; stripe_count];
        let mut offsets = vec![0usize; stripe_count + 1];
        let mut cursor = vec![0usize; stripe_count];
        let mut grouped = Vec::with_capacity(docs.len().min(FLUSH_DOC_BATCH));
        let mut dropped = 0usize;
        for (doc_chunk, hash_chunk) in docs
            .chunks(FLUSH_DOC_BATCH)
            .zip(hashes.chunks(FLUSH_DOC_BATCH))
        {
            dropped += self.retire_segment_batch(
                segment_ulid,
                doc_chunk,
                hash_chunk,
                &mut counts,
                &mut offsets,
                &mut cursor,
                &mut grouped,
            );
        }
        dropped
    }

    #[allow(clippy::too_many_arguments)]
    fn retire_segment_batch(
        &self,
        segment_ulid: SegmentUlid,
        docs: &[(&str, SeqNo, u32)],
        hashes: &[u64],
        counts: &mut [usize],
        offsets: &mut [usize],
        cursor: &mut [usize],
        grouped: &mut Vec<u32>,
    ) -> usize {
        let stripe_count = self.shards.len();
        counts.fill(0);
        for &hash in hashes {
            counts[self.stripe_for_hash(hash)] += 1;
        }
        offsets[0] = 0;
        for s in 0..stripe_count {
            offsets[s + 1] = offsets[s] + counts[s];
        }
        cursor.copy_from_slice(&offsets[..stripe_count]);
        grouped.clear();
        grouped.resize(docs.len(), 0);
        for (idx, &hash) in hashes.iter().enumerate() {
            let s = self.stripe_for_hash(hash);
            grouped[cursor[s]] = idx as u32;
            cursor[s] += 1;
        }
        let mut dropped = 0usize;
        for stripe in 0..stripe_count {
            let start = offsets[stripe];
            let end = offsets[stripe + 1];
            if start == end {
                continue;
            }
            let mut table = self.shards[stripe]
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let live = &mut table.live;
            for &raw_idx in &grouped[start..end] {
                let (id, seq_no, _) = docs[raw_idx as usize];
                let should_drop = live
                    .get(id)
                    .is_some_and(|e| e.segment_ulid == Some(segment_ulid) && e.seq_no == seq_no);
                if should_drop && live.remove(id).is_some() {
                    dropped += 1;
                }
            }
            let target = RETAINED_STRIPE_CAPACITY.max(live.len().saturating_mul(2));
            if live.capacity() > target.saturating_mul(2) {
                live.shrink_to(target);
            }
        }
        dropped
    }

    #[inline]
    fn shard_index(&self, id: &str) -> usize {
        self.stripe_for_hash(hash_doc_id(id))
    }

    #[inline]
    fn stripe_for_hash(&self, hash: u64) -> usize {
        (hash as usize) & self.shard_mask
    }

    /// Resolves the previous state of `id` while its stripe is locked: the map entry, or else the
    /// live document of the published segments unless `presence` already ruled that out.
    #[inline]
    fn previous_state(
        &self,
        table: &VersionTable,
        id: &str,
        hash: u64,
        presence: Presence,
    ) -> Option<LiveVersionEntry> {
        if let Some(entry) = table.get(id) {
            return Some(*entry);
        }
        if presence == Presence::Absent {
            return None;
        }
        self.published_entry(id, hash)
    }

    fn published_entry(&self, id: &str, hash: u64) -> Option<LiveVersionEntry> {
        let found = self.published.get()?.lookup(id, hash)?;
        if self.is_tombstoned(found.segment_ulid, found.doc_id) {
            return None;
        }
        Some(LiveVersionEntry {
            seq_no: found.seq_no,
            primary_term: found.primary_term,
            version: found.version,
            deleted: false,
            segment_ulid: Some(found.segment_ulid),
            doc_id: Some(found.doc_id),
        })
    }

    /// Drops every live entry whose document sits in a segment for which `is_published` returns
    /// `true`, then shrinks the stripe tables that are mostly empty. Returns the number of
    /// dropped entries.
    ///
    /// Call this only after the segments were made visible to the installed
    /// [`PublishedIdLookup`] (invariant 2). Delete tombstone entries and entries without a
    /// location, or with the location of a segment that is not published yet, are kept.
    pub fn retire_published(&self, is_published: impl Fn(SegmentUlid) -> bool) -> usize {
        if self.published.get().is_none() {
            return 0;
        }
        let mut dropped = 0usize;
        for shard in &self.shards {
            let mut table = shard
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let live = &mut table.live;
            let before = live.len();
            if before > 0 {
                live.retain(|_, entry| entry.segment_ulid.is_none_or(|ulid| !is_published(ulid)));
            }
            dropped += before - live.len();
            let target = RETAINED_STRIPE_CAPACITY.max(live.len().saturating_mul(2));
            if live.capacity() > target.saturating_mul(2) {
                live.shrink_to(target);
            }
        }
        dropped
    }

    /// Milliseconds since this map was created on a monotonic clock; the clock that stamps delete
    /// tombstone entries for [`Self::prune_deleted`].
    #[must_use]
    pub fn now_ms(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    /// Returns the number of delete tombstone entries still held.
    #[must_use]
    pub fn deleted_len(&self) -> usize {
        self.shards
            .iter()
            .map(|shard| {
                shard
                    .0
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .deleted_len()
            })
            .sum()
    }

    /// [`Self::prune_deleted_at`] at the current time.
    pub fn prune_deleted(&self, gc_deletes_ms: u64) -> usize {
        self.prune_deleted_at(self.now_ms(), gc_deletes_ms)
    }

    /// [`Self::prune_deleted`] that only forgets deletes with `seq_no <= settled_seq_no`. Pass
    /// the pool's settled sequence number when documents may still be buffered: a delete must
    /// outlive the unflushed older versions it hides, because the flush consults it.
    pub fn prune_deleted_through(&self, gc_deletes_ms: u64, settled_seq_no: i64) -> usize {
        self.prune_deleted_at_through(self.now_ms(), gc_deletes_ms, settled_seq_no)
    }

    /// Removes the delete tombstone entries that are older than `gc_deletes_ms` (`index.gc_deletes`)
    /// at `now_ms` on the [`Self::now_ms`] clock and that are safe to forget, then shrinks the
    /// tables that were emptied. Returns the number of removed entries.
    ///
    /// An entry is safe when its `seq_no` is at or below [`Self::local_checkpoint`] (every lower
    /// operation was processed, so no late out-of-order operation can resurrect the document) and
    /// no pending segment tombstone has a `seq_no` at or below it (the delete already hides the
    /// document in the published segments). Call this after a refresh applied the tombstones.
    ///
    /// Only the deletion-ordered queue of the tombstone entries is walked, up to the first entry
    /// that is too young or not safe yet; live entries are never visited.
    pub fn prune_deleted_at(&self, now_ms: u64, gc_deletes_ms: u64) -> usize {
        self.prune_deleted_at_through(now_ms, gc_deletes_ms, i64::MAX)
    }

    /// [`Self::prune_deleted_at`] limited to deletes with `seq_no <= settled_seq_no`.
    pub fn prune_deleted_at_through(
        &self,
        now_ms: u64,
        gc_deletes_ms: u64,
        settled_seq_no: i64,
    ) -> usize {
        let Some(horizon) = now_ms.checked_sub(gc_deletes_ms) else {
            return 0;
        };
        let checkpoint = self.local_checkpoint().as_i64().min(settled_seq_no);
        let pending_floor = self.pending_tombstone_floor();
        let mut pruned = 0usize;
        for shard in &self.shards {
            let expired = |table: &VersionTable| {
                table
                    .deleted_queue
                    .front()
                    .is_some_and(|stamp| stamp.at_ms < horizon)
            };
            if !expired(
                &shard
                    .0
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            ) {
                continue;
            }
            let mut guard = shard
                .0
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let table = &mut *guard;
            while let Some(front) = table.deleted_queue.front() {
                if front.at_ms >= horizon {
                    break;
                }
                let current = table
                    .deleted
                    .get(&*front.id)
                    .is_some_and(|entry| entry.seq_no == front.seq_no);
                if current {
                    let seq_no = front.seq_no.as_i64();
                    if seq_no > checkpoint || seq_no >= pending_floor {
                        break;
                    }
                }
                if let Some(stamp) = table.deleted_queue.pop_front()
                    && current
                {
                    table.deleted.remove(&*stamp.id);
                    pruned += 1;
                }
            }
            let kept = table.deleted.len();
            let target = kept.saturating_mul(2);
            if table.deleted.capacity() > target.saturating_mul(2).max(16) {
                table.deleted.shrink_to(target);
            }
            if table.deleted_queue.capacity() > table.deleted_queue.len().saturating_mul(4).max(16)
            {
                let queue_target = table.deleted_queue.len().saturating_mul(2);
                table.deleted_queue.shrink_to(queue_target);
            }
        }
        pruned
    }

    /// Lowest `seq_no` among the pending segment tombstones, `i64::MAX` when there is none.
    pub fn pending_tombstone_floor(&self) -> i64 {
        self.tombstones
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entries
            .iter()
            .map(|tombstone| tombstone.seq_no.as_i64())
            .min()
            .unwrap_or(i64::MAX)
    }

    /// Locks every stripe so a merged segment can replace merged-away ones atomically with
    /// respect to all writers (invariant 4). Keep the guard only for the in-memory swap.
    pub fn begin_segment_swap(&self) -> SegmentSwap<'_> {
        let tables = self
            .shards
            .iter()
            .map(|shard| {
                shard
                    .0
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            })
            .collect();
        SegmentSwap { map: self, tables }
    }

    pub(crate) fn allocate_seq_no(&self) -> QuorixResult<SeqNo> {
        let raw = self.next_seq_no.fetch_add(1, Ordering::AcqRel);
        if raw < 0 {
            return Err(QuorixError::Internal {
                reason: "LiveVersionMap sequence number space exhausted".to_owned(),
                caused_by: None,
            });
        }
        let seq_no = SeqNo::from_raw(raw)?;
        self.max_seq_no.fetch_max(raw, Ordering::AcqRel);
        Ok(seq_no)
    }

    fn note_external_seq_no(&self, seq_no: SeqNo) {
        let raw = seq_no.as_i64();
        self.next_seq_no
            .fetch_max(raw.saturating_add(1), Ordering::AcqRel);
        self.max_seq_no.fetch_max(raw, Ordering::AcqRel);
    }

    fn record_tombstone(&self, segment_ulid: SegmentUlid, doc_id: u32, seq_no: SeqNo) {
        let generation = self.bump_nrt_generation();
        self.record_tombstone_at(segment_ulid, doc_id, seq_no, generation);
    }

    fn record_tombstone_at(
        &self,
        segment_ulid: SegmentUlid,
        doc_id: u32,
        seq_no: SeqNo,
        nrt_generation: u64,
    ) {
        self.tombstones
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(TombstoneRef {
                segment_ulid,
                doc_id,
                seq_no,
                nrt_generation,
            });
    }

    /// Remembers that the operation `superseding` replaced `previous` while the stripe `table`
    /// is locked, when `previous` is a live version that no flush has located yet (see
    /// [`VersionTable::superseded`]).
    fn note_superseded(
        &self,
        table: &mut VersionTable,
        previous: LiveVersionEntry,
        superseding: SeqNo,
    ) {
        if previous.deleted || previous.segment_ulid.is_some() {
            return;
        }
        let generation = self.bump_nrt_generation();
        table
            .superseded
            .insert(previous.seq_no.as_i64(), (superseding, generation));
    }

    fn validate_if_seq_no_args(if_seq_no: i64, if_primary_term: u64) -> QuorixResult<()> {
        if if_seq_no < SeqNo::UNASSIGNED.as_i64() || if_seq_no == SeqNo::NO_OPS_PERFORMED.as_i64() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "invalid if_seq_no [{if_seq_no}]: must be >= 0 or -2 (UNASSIGNED_SEQ_NO)"
                ),
            });
        }
        if if_seq_no == SeqNo::UNASSIGNED.as_i64() && if_primary_term != 0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "if_primary_term must be 0 when if_seq_no is -2, got [{if_primary_term}]"
                ),
            });
        }
        if if_seq_no >= 0 && if_primary_term == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "if_primary_term must be >= 1 when if_seq_no is [{if_seq_no}], got [0]"
                ),
            });
        }
        Ok(())
    }

    fn version_conflict(&self, reason: String) -> QuorixError {
        QuorixError::VersionConflict {
            index: self.index_name.clone(),
            index_uuid: self.index_uuid.clone(),
            shard: Some(self.shard_id),
            reason,
        }
    }

    fn validate_entry(
        &self,
        id: &str,
        op_type: DocOpType,
        concurrency: ConcurrencyCheck,
        existing: Option<&LiveVersionEntry>,
    ) -> QuorixResult<(u64, IndexResultKind)> {
        let live_entry = existing.filter(|e| !e.deleted);
        let result_kind = if live_entry.is_some() {
            IndexResultKind::Updated
        } else {
            IndexResultKind::Created
        };

        if let ConcurrencyCheck::IfSeqNoAndTerm {
            if_seq_no,
            if_primary_term,
        } = concurrency
        {
            Self::validate_if_seq_no_args(if_seq_no, if_primary_term)?;
            match live_entry {
                None => {
                    if if_seq_no != SeqNo::UNASSIGNED.as_i64() {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, required seqNo [{if_seq_no}], primary term [{if_primary_term}]. but no document was found"
                        )));
                    }
                }
                Some(entry) => {
                    if entry.seq_no.as_i64() != if_seq_no
                        || entry.primary_term.as_u64() != if_primary_term
                    {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, required seqNo [{if_seq_no}], primary term [{if_primary_term}]. current document has seqNo [{}] and primary term [{}]",
                            entry.seq_no.as_i64(),
                            entry.primary_term.as_u64()
                        )));
                    }
                }
            }
        }

        if op_type == DocOpType::Create
            && let Some(entry) = live_entry
        {
            return Err(self.version_conflict(format!(
                "[{id}]: version conflict, document already exists (current version [{}])",
                entry.version
            )));
        }

        let next_version = match concurrency {
            ConcurrencyCheck::None | ConcurrencyCheck::IfSeqNoAndTerm { .. } => {
                existing.map_or(1, |entry| entry.version.saturating_add(1))
            }
            ConcurrencyCheck::Version {
                version,
                version_type,
            } => match version_type {
                VersionType::Internal => match live_entry {
                    Some(entry) if entry.version == version => entry.version.saturating_add(1),
                    Some(entry) => {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, required version [{version}]. current version is [{}]",
                            entry.version
                        )));
                    }
                    None => {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, required version [{version}]. but no document was found"
                        )));
                    }
                },
                VersionType::External => {
                    if let Some(entry) = existing
                        && version <= entry.version
                    {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, current version [{}] is higher or equal to the one provided [{version}]",
                            entry.version
                        )));
                    }
                    version
                }
                VersionType::ExternalGte => {
                    if let Some(entry) = existing
                        && version < entry.version
                    {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, current version [{}] is higher than the one provided [{version}]",
                            entry.version
                        )));
                    }
                    version
                }
            },
        };

        Ok((next_version, result_kind))
    }

    fn validate_delete_entry(
        &self,
        id: &str,
        concurrency: ConcurrencyCheck,
        existing: Option<&LiveVersionEntry>,
    ) -> QuorixResult<(u64, DeleteResultKind)> {
        let live_entry = existing.filter(|e| !e.deleted);
        let result_kind = if live_entry.is_some() {
            DeleteResultKind::Deleted
        } else {
            DeleteResultKind::NotFound
        };

        if let ConcurrencyCheck::IfSeqNoAndTerm {
            if_seq_no,
            if_primary_term,
        } = concurrency
        {
            Self::validate_if_seq_no_args(if_seq_no, if_primary_term)?;
            match live_entry {
                None => {
                    if if_seq_no != SeqNo::UNASSIGNED.as_i64() {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, required seqNo [{if_seq_no}], primary term [{if_primary_term}]. but no document was found"
                        )));
                    }
                }
                Some(entry) => {
                    if entry.seq_no.as_i64() != if_seq_no
                        || entry.primary_term.as_u64() != if_primary_term
                    {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, required seqNo [{if_seq_no}], primary term [{if_primary_term}]. current document has seqNo [{}] and primary term [{}]",
                            entry.seq_no.as_i64(),
                            entry.primary_term.as_u64()
                        )));
                    }
                }
            }
        }

        let next_version = match concurrency {
            ConcurrencyCheck::None | ConcurrencyCheck::IfSeqNoAndTerm { .. } => match live_entry {
                Some(entry) => entry.version.saturating_add(1),
                None => existing.map_or(1, |entry| entry.version.saturating_add(1)),
            },
            ConcurrencyCheck::Version {
                version,
                version_type,
            } => match version_type {
                VersionType::Internal => match live_entry {
                    Some(entry) if entry.version == version => entry.version.saturating_add(1),
                    Some(entry) => {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, required version [{version}]. current version is [{}]",
                            entry.version
                        )));
                    }
                    None => {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, required version [{version}]. but no document was found"
                        )));
                    }
                },
                VersionType::External => {
                    if let Some(entry) = existing
                        && version <= entry.version
                    {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, current version [{}] is higher or equal to the one provided [{version}]",
                            entry.version
                        )));
                    }
                    version
                }
                VersionType::ExternalGte => {
                    if let Some(entry) = existing
                        && version < entry.version
                    {
                        return Err(self.version_conflict(format!(
                            "[{id}]: version conflict, current version [{}] is higher than the one provided [{version}]",
                            entry.version
                        )));
                    }
                    version
                }
            },
        };

        Ok((next_version, result_kind))
    }
}

/// All stripes of a [`LiveVersionMap`] read-locked together so segment counts and live entry
/// counts are observed consistently without racing a concurrent retirement.
pub struct VersionMapCounts<'a> {
    guards: Vec<std::sync::RwLockReadGuard<'a, VersionTable>>,
}

impl VersionMapCounts<'_> {
    /// Number of live entries not located in any segment matching `exclude`.
    #[must_use]
    pub fn live_len_excluding(&self, exclude: impl Fn(SegmentUlid) -> bool) -> usize {
        self.guards
            .iter()
            .map(|guard| {
                guard
                    .live
                    .values()
                    .filter(|entry| entry.segment_ulid.is_none_or(|ulid| !exclude(ulid)))
                    .count()
            })
            .sum()
    }
}

/// All stripes of a [`LiveVersionMap`] locked for a segment swap; see
/// [`LiveVersionMap::begin_segment_swap`].
pub struct SegmentSwap<'a> {
    map: &'a LiveVersionMap,
    tables: Vec<RwLockWriteGuard<'a, VersionTable>>,
}

impl SegmentSwap<'_> {
    /// Rewrites the pending tombstones that name a document of a `retired` segment. `relocate`
    /// returns the location of that document in the merged segment, or `None` if the merge
    /// dropped it (it was already deleted), in which case the tombstone is discarded.
    pub fn remap_tombstones(
        &mut self,
        retired: &[SegmentUlid],
        mut relocate: impl FnMut(SegmentUlid, u32) -> Option<(SegmentUlid, u32)>,
    ) {
        let mut log = self
            .map
            .tombstones
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if !log
            .entries
            .iter()
            .any(|t| retired.contains(&t.segment_ulid))
        {
            return;
        }
        let entries = std::mem::take(&mut log.entries);
        let mut kept: Vec<TombstoneRef> = Vec::with_capacity(entries.len());
        for mut tombstone in entries {
            if retired.contains(&tombstone.segment_ulid) {
                let Some((segment_ulid, doc_id)) =
                    relocate(tombstone.segment_ulid, tombstone.doc_id)
                else {
                    continue;
                };
                tombstone.segment_ulid = segment_ulid;
                tombstone.doc_id = doc_id;
            }
            kept.push(tombstone);
        }
        log.lookup.clear();
        for tombstone in &kept {
            let key = (tombstone.segment_ulid, tombstone.doc_id);
            match log.lookup.get_mut(&key) {
                Some(seq_no) => {
                    if tombstone.seq_no > *seq_no {
                        *seq_no = tombstone.seq_no;
                    }
                }
                None => {
                    log.lookup.insert(key, tombstone.seq_no);
                }
            }
        }
        log.entries = kept;
    }

    /// Moves every live entry located in a `retired` segment to the merged segment. `relocate`
    /// receives the current location of the entry and returns the location of that document in
    /// the merged segment; an entry it returns `None` for keeps its old location (the document
    /// does not exist any more). Returns the number of moved entries.
    ///
    /// An entry's location always names the exact version the entry describes, so no `_id`
    /// lookup is needed to follow it through the merge.
    pub fn relocate_entries(
        &mut self,
        retired: &[SegmentUlid],
        mut relocate: impl FnMut(SegmentUlid, u32) -> Option<(SegmentUlid, u32)>,
    ) -> usize {
        let mut moved = 0usize;
        for table in &mut self.tables {
            for entry in table.live.values_mut() {
                let (Some(old_segment), Some(old_doc)) = (entry.segment_ulid, entry.doc_id) else {
                    continue;
                };
                if !retired.contains(&old_segment) {
                    continue;
                }
                if let Some((segment_ulid, doc_id)) = relocate(old_segment, old_doc) {
                    entry.segment_ulid = Some(segment_ulid);
                    entry.doc_id = Some(doc_id);
                    moved += 1;
                }
            }
        }
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn occ_seq_no_create_external_delete_and_recreate() {
        let map = LiveVersionMap::new("logs", ShardId::new(0)).with_index_uuid("uuid-1");
        assert!(map.is_empty());
        assert_eq!(map.max_seq_no(), SeqNo::NO_OPS_PERFORMED);
        assert_eq!(map.local_checkpoint(), SeqNo::NO_OPS_PERFORMED);

        // Missing doc fails if_seq_no >= 0, passes if_seq_no = -2.
        let err = map
            .commit_write(
                "d1",
                DocOpType::Index,
                ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no: 0,
                    if_primary_term: 1,
                },
                PrimaryTerm::INITIAL,
            )
            .expect_err("missing doc must conflict");
        assert_eq!(err.status_code(), 409);
        assert_eq!(err.error_type(), "version_conflict_engine_exception");

        let c1 = map
            .commit_write(
                "d1",
                DocOpType::Create,
                ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no: SeqNo::UNASSIGNED.as_i64(),
                    if_primary_term: 0,
                },
                PrimaryTerm::INITIAL,
            )
            .expect("create with -2");
        assert_eq!(c1.seq_no.as_i64(), 0);
        assert_eq!(c1.version, 1);
        assert_eq!(c1.result, IndexResultKind::Created);
        map.mark_seq_no_completed(c1.seq_no);
        assert_eq!(map.local_checkpoint().as_i64(), 0);

        // Duplicate create returns 409.
        let dup = map
            .commit_write(
                "d1",
                DocOpType::Create,
                ConcurrencyCheck::None,
                PrimaryTerm::INITIAL,
            )
            .expect_err("duplicate create");
        assert_eq!(dup.status_code(), 409);
        assert!(dup.to_string().contains("document already exists"));

        // Flush location attachment + overwrite records tombstone.
        let seg1 = SegmentUlid::from_bytes([0x11; 16]);
        assert!(map.attach_flushed_location("d1", c1.seq_no, seg1, 3));

        // Mismatched seq_no and primary_term return 409.
        assert_eq!(
            map.commit_write(
                "d1",
                DocOpType::Index,
                ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no: 99,
                    if_primary_term: 1,
                },
                PrimaryTerm::INITIAL,
            )
            .expect_err("seq mismatch")
            .status_code(),
            409
        );
        assert_eq!(
            map.commit_write(
                "d1",
                DocOpType::Index,
                ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no: 0,
                    if_primary_term: 2,
                },
                PrimaryTerm::INITIAL,
            )
            .expect_err("term mismatch")
            .status_code(),
            409
        );

        let u1 = map
            .commit_write(
                "d1",
                DocOpType::Index,
                ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no: 0,
                    if_primary_term: 1,
                },
                PrimaryTerm::new(2),
            )
            .expect("conditional update");
        assert_eq!(u1.result, IndexResultKind::Updated);
        assert_eq!(u1.version, 2);
        assert_eq!(u1.tombstoned, Some((seg1, 3)));
        assert!(map.is_tombstoned(seg1, 3));
        assert_eq!(map.tombstone_count(), 1);

        // External / ExternalGte checks.
        assert_eq!(
            map.commit_write(
                "d1",
                DocOpType::Index,
                ConcurrencyCheck::Version {
                    version: 2,
                    version_type: VersionType::External,
                },
                PrimaryTerm::new(2),
            )
            .expect_err("external equal must fail")
            .status_code(),
            409
        );
        let ext_gte = map
            .commit_write(
                "d1",
                DocOpType::Index,
                ConcurrencyCheck::Version {
                    version: 2,
                    version_type: VersionType::ExternalGte,
                },
                PrimaryTerm::new(2),
            )
            .expect("external_gte equal allowed");
        assert_eq!(ext_gte.version, 2);

        let ext = map
            .commit_write(
                "d1",
                DocOpType::Index,
                ConcurrencyCheck::Version {
                    version: 10,
                    version_type: VersionType::External,
                },
                PrimaryTerm::new(2),
            )
            .expect("external higher allowed");
        assert_eq!(ext.version, 10);

        let seg2 = SegmentUlid::from_bytes([0x22; 16]);
        assert!(map.attach_flushed_location("d1", ext.seq_no, seg2, 7));

        // Delete marks tombstone and increments version.
        let del = map
            .delete("d1", PrimaryTerm::new(2), ConcurrencyCheck::None)
            .expect("delete");
        assert_eq!(del.result, DeleteResultKind::Deleted);
        assert_eq!(del.version, 11);
        assert_eq!(del.tombstoned, Some((seg2, 7)));
        assert!(map.is_tombstoned(seg2, 7));

        // Recreate after delete increments version cleanly.
        let rec = map
            .commit_write(
                "d1",
                DocOpType::Create,
                ConcurrencyCheck::None,
                PrimaryTerm::new(2),
            )
            .expect("recreate after delete");
        assert_eq!(rec.result, IndexResultKind::Created);
        assert_eq!(rec.version, 12);

        // Stale flush attachment immediately tombstones the flushed ordinal.
        let seg_stale = SegmentUlid::from_bytes([0x33; 16]);
        assert!(!map.attach_flushed_location("d1", ext.seq_no, seg_stale, 1));
        assert!(map.is_tombstoned(seg_stale, 1));
    }

    #[derive(Debug, Default)]
    struct FakePublished {
        docs: Mutex<std::collections::BTreeMap<String, PublishedVersion>>,
    }

    impl FakePublished {
        fn put(&self, id: &str, seq_no: i64, version: u64, segment: SegmentUlid, doc_id: u32) {
            self.docs.lock().unwrap().insert(
                id.to_owned(),
                PublishedVersion {
                    seq_no: SeqNo::new(u64::try_from(seq_no).unwrap()).unwrap(),
                    primary_term: PrimaryTerm::INITIAL,
                    version,
                    segment_ulid: segment,
                    doc_id,
                },
            );
        }
    }

    impl PublishedIdLookup for FakePublished {
        fn lookup(&self, id: &str, _hash: u64) -> Option<PublishedVersion> {
            self.docs.lock().unwrap().get(id).copied()
        }
    }

    fn bounded_map() -> (LiveVersionMap, Arc<FakePublished>) {
        let map = LiveVersionMap::with_shards("bounded", ShardId::new(0), 4).unwrap();
        let published = Arc::new(FakePublished::default());
        assert!(map.set_published_lookup(Arc::clone(&published) as Arc<dyn PublishedIdLookup>));
        assert!(!map.set_published_lookup(Arc::clone(&published) as Arc<dyn PublishedIdLookup>));
        (map, published)
    }

    #[test]
    fn miss_resolves_published_document_for_every_check() {
        let (map, published) = bounded_map();
        let seg = SegmentUlid::from_bytes([0x41; 16]);
        published.put("a", 5, 3, seg, 9);
        assert!(map.get("a").is_none());
        let seen = map.get_or_published("a").expect("published");
        assert_eq!((seen.seq_no.as_i64(), seen.version), (5, 3));
        assert_eq!((seen.segment_ulid, seen.doc_id), (Some(seg), Some(9)));

        // if_seq_no / if_primary_term
        let stale = ConcurrencyCheck::IfSeqNoAndTerm {
            if_seq_no: 4,
            if_primary_term: 1,
        };
        assert_eq!(
            map.validate_write("a", DocOpType::Index, stale)
                .expect_err("stale")
                .status_code(),
            409
        );
        let absent = ConcurrencyCheck::IfSeqNoAndTerm {
            if_seq_no: SeqNo::UNASSIGNED.as_i64(),
            if_primary_term: 0,
        };
        assert!(map.validate_write("a", DocOpType::Index, absent).is_err());
        // create conflicts, index overwrites with version + 1
        assert!(
            map.validate_write("a", DocOpType::Create, ConcurrencyCheck::None)
                .is_err()
        );
        let (next, kind) = map
            .validate_write("a", DocOpType::Index, ConcurrencyCheck::None)
            .unwrap();
        assert_eq!((next, kind), (4, IndexResultKind::Updated));
        // external versions compare against the published version
        let ext = |version| ConcurrencyCheck::Version {
            version,
            version_type: VersionType::External,
        };
        assert!(map.validate_write("a", DocOpType::Index, ext(3)).is_err());
        assert_eq!(
            map.validate_write("a", DocOpType::Index, ext(4)).unwrap().0,
            4
        );
        // unknown ids are absent
        let (version, kind, presence) = map
            .validate_write_probe("zz", DocOpType::Create, ConcurrencyCheck::None)
            .unwrap();
        assert_eq!(
            (version, kind, presence),
            (1, IndexResultKind::Created, Presence::Absent)
        );
    }

    #[test]
    fn commit_and_delete_over_published_document_record_its_location() {
        let (map, published) = bounded_map();
        let seg = SegmentUlid::from_bytes([0x42; 16]);
        published.put("a", 0, 1, seg, 0);
        published.put("b", 1, 7, seg, 1);

        let write = map
            .commit_write(
                "a",
                DocOpType::Index,
                ConcurrencyCheck::None,
                PrimaryTerm::INITIAL,
            )
            .unwrap();
        assert_eq!(write.version, 2);
        assert_eq!(write.tombstoned, Some((seg, 0)));
        assert!(map.is_tombstoned(seg, 0));

        let del = map
            .delete("b", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .unwrap();
        assert_eq!(del.result, DeleteResultKind::Deleted);
        assert_eq!(del.version, 8);
        assert_eq!(del.tombstoned, Some((seg, 1)));

        // The tombstone entry survives retirement and hides the still-published copy.
        assert_eq!(map.retire_published(|_| true), 0);
        assert!(map.get("b").unwrap().deleted);
        assert_eq!(
            map.delete("b", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
                .unwrap()
                .result,
            DeleteResultKind::NotFound
        );
        // A published copy with a pending tombstone counts as absent.
        published.put("c", 2, 1, seg, 0);
        assert!(map.get_or_published("c").is_none());
    }

    #[test]
    fn retire_published_drops_only_live_located_entries() {
        let (map, _published) = bounded_map();
        let seg_a = SegmentUlid::from_bytes([0x43; 16]);
        let seg_b = SegmentUlid::from_bytes([0x44; 16]);
        for id in ["p", "q", "r"] {
            map.commit_write(
                id,
                DocOpType::Index,
                ConcurrencyCheck::None,
                PrimaryTerm::INITIAL,
            )
            .unwrap();
        }
        let seq = |id: &str| map.get(id).unwrap().seq_no;
        assert!(map.attach_flushed_location("p", seq("p"), seg_a, 0));
        assert!(map.attach_flushed_location("q", seq("q"), seg_b, 0));
        map.delete("r", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .unwrap();
        assert_eq!(map.retire_published(|ulid| ulid == seg_a), 1);
        assert!(map.get("p").is_none());
        assert!(map.get("q").is_some(), "segment b is not published");
        assert!(map.get("r").unwrap().deleted);
        assert_eq!(map.len(), 2);
        assert_eq!(
            map.live_len(),
            1,
            "the delete tombstone entry is not a live entry"
        );
    }

    #[test]
    fn tombstone_entries_move_between_tables_with_their_id_and_survive_retirement() {
        let (map, _published) = bounded_map();
        let seg = SegmentUlid::from_bytes([0x47; 16]);
        let write = |id: &str| {
            map.commit_write(
                id,
                DocOpType::Index,
                ConcurrencyCheck::None,
                PrimaryTerm::INITIAL,
            )
            .unwrap()
        };
        write("a");
        let seq = map.get("a").unwrap().seq_no;
        assert!(map.attach_flushed_location("a", seq, seg, 0));
        map.delete("a", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .unwrap();
        assert_eq!(map.len(), 1, "a deleted id has exactly one entry");
        assert_eq!(map.live_len(), 0);
        assert!(map.get("a").unwrap().deleted);

        // Recreating the id replaces the tombstone entry with a live one.
        write("a");
        assert_eq!(map.len(), 1);
        assert_eq!(map.live_len(), 1);
        assert!(!map.get("a").unwrap().deleted);

        // Retirement and relocation never touch tombstone entries.
        map.delete("a", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .unwrap();
        for i in 0..100 {
            let id = format!("live-{i}");
            write(&id);
            let seq = map.get(&id).unwrap().seq_no;
            assert!(map.attach_flushed_location(&id, seq, seg, i + 1));
        }
        assert_eq!(map.retire_published(|ulid| ulid == seg), 100);
        assert_eq!(map.len(), 1);
        assert!(map.get("a").unwrap().deleted);
        let mut swap = map.begin_segment_swap();
        assert_eq!(swap.relocate_entries(&[seg], |_, _| None), 0);
    }

    #[test]
    fn tombstone_count_in_counts_only_the_named_segments() {
        let map = LiveVersionMap::new("count", ShardId::new(0));
        let a = SegmentUlid::from_bytes([0x71; 16]);
        let b = SegmentUlid::from_bytes([0x72; 16]);
        map.record_tombstone(a, 1, SeqNo::new(1).unwrap());
        map.record_tombstone(a, 2, SeqNo::new(2).unwrap());
        map.record_tombstone(b, 1, SeqNo::new(3).unwrap());
        assert_eq!(map.tombstone_count_in(|ulid| ulid == a), 2);
        assert_eq!(map.tombstone_count_in(|_| true), 3);
        assert_eq!(map.tombstone_count_in(|_| false), 0);
    }

    #[test]
    fn retire_without_lookup_keeps_everything() {
        let map = LiveVersionMap::new("legacy", ShardId::new(0));
        let seg = SegmentUlid::from_bytes([0x45; 16]);
        map.commit_write(
            "p",
            DocOpType::Index,
            ConcurrencyCheck::None,
            PrimaryTerm::INITIAL,
        )
        .unwrap();
        let seq = map.get("p").unwrap().seq_no;
        assert!(map.attach_flushed_location("p", seq, seg, 0));
        assert_eq!(map.retire_published(|_| true), 0);
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn retire_shrinks_emptied_tables() {
        let (map, _published) = bounded_map();
        let seg = SegmentUlid::from_bytes([0x46; 16]);
        for i in 0..20_000u32 {
            let id = format!("id-{i}");
            map.commit_auto_generated(id.clone(), PrimaryTerm::INITIAL)
                .unwrap();
            let seq = map.get(&id).unwrap().seq_no;
            assert!(map.attach_flushed_location(&id, seq, seg, i));
        }
        let grown: usize = map
            .shards
            .iter()
            .map(|s| s.0.read().unwrap().capacity())
            .sum();
        assert_eq!(map.retire_published(|_| true), 20_000);
        let kept: usize = map
            .shards
            .iter()
            .map(|s| s.0.read().unwrap().capacity())
            .sum();
        assert!(map.is_empty());
        assert!(kept < grown / 2, "kept {kept} of {grown} buckets");
        assert!(kept <= map.shard_count() * RETAINED_STRIPE_CAPACITY * 2);
    }

    const GC_MS: u64 = 60_000;

    fn index_and_complete(map: &LiveVersionMap, id: &str) -> CommittedWrite {
        let write = map
            .commit_write(
                id,
                DocOpType::Index,
                ConcurrencyCheck::None,
                PrimaryTerm::INITIAL,
            )
            .unwrap();
        map.mark_seq_no_completed(write.seq_no);
        write
    }

    #[test]
    fn prune_deleted_waits_for_gc_deletes_and_then_forgets_the_version() {
        let map = LiveVersionMap::new("gc", ShardId::new(0));
        index_and_complete(&map, "a");
        let before = map.now_ms();
        let del = map
            .delete("a", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .unwrap();
        let after = map.now_ms();
        assert_eq!(del.version, 2);
        let external = |version| ConcurrencyCheck::Version {
            version,
            version_type: VersionType::External,
        };
        // While the tombstone is kept, an external version must beat the deleted version.
        assert!(
            map.validate_write("a", DocOpType::Index, external(2))
                .is_err()
        );
        assert_eq!(map.prune_deleted_at(before, GC_MS), 0);
        assert_eq!(map.prune_deleted_at(before + GC_MS, GC_MS), 0);
        assert_eq!(map.deleted_len(), 1);

        assert_eq!(map.prune_deleted_at(after + GC_MS + 1, GC_MS), 1);
        assert_eq!(map.deleted_len(), 0);
        assert!(map.get("a").is_none());
        // Missing document: an external version is accepted as a create, if_seq_no conflicts.
        let (version, kind) = map
            .validate_write("a", DocOpType::Index, external(2))
            .unwrap();
        assert_eq!((version, kind), (2, IndexResultKind::Created));
        let err = map
            .validate_write(
                "a",
                DocOpType::Index,
                ConcurrencyCheck::IfSeqNoAndTerm {
                    if_seq_no: del.seq_no.as_i64(),
                    if_primary_term: 1,
                },
            )
            .unwrap_err();
        assert!(matches!(
            &err,
            QuorixError::VersionConflict { reason, .. } if reason.contains("but no document was found")
        ));
    }

    #[test]
    fn prune_deleted_keeps_tombstones_above_the_local_checkpoint() {
        let map = LiveVersionMap::new("gc-cp", ShardId::new(0));
        // A lower operation that is still in flight holds the checkpoint back.
        let hole = map.allocate_seq_no().unwrap();
        map.delete(
            "x",
            PrimaryTerm::INITIAL,
            ConcurrencyCheck::Version {
                version: 5,
                version_type: VersionType::External,
            },
        )
        .unwrap();
        let later = map.now_ms() + 10 * GC_MS;
        assert_eq!(map.prune_deleted_at(later, GC_MS), 0);
        assert_eq!(map.deleted_len(), 1);
        map.mark_seq_no_completed(hole);
        assert_eq!(map.prune_deleted_at(later, GC_MS), 1);
        assert_eq!(map.deleted_len(), 0);
    }

    #[test]
    fn prune_deleted_through_keeps_deletes_above_the_settled_seq_no() {
        let map = LiveVersionMap::new("gc-settled", ShardId::new(0));
        map.delete(
            "x",
            PrimaryTerm::INITIAL,
            ConcurrencyCheck::Version {
                version: 5,
                version_type: VersionType::External,
            },
        )
        .unwrap();
        let later = map.now_ms() + 10 * GC_MS;
        // The delete is older than gc_deletes and below the checkpoint, but an unflushed older
        // version may still be buffered below the settled sequence number.
        assert_eq!(map.prune_deleted_at_through(later, GC_MS, -1), 0);
        assert_eq!(map.deleted_len(), 1);
        assert_eq!(map.prune_deleted_at_through(later, GC_MS, 0), 1);
        assert_eq!(map.deleted_len(), 0);
    }

    #[test]
    fn prune_deleted_keeps_tombstones_until_the_delete_is_applied_to_published_segments() {
        let (map, published) = bounded_map();
        let seg = SegmentUlid::from_bytes([0x71; 16]);
        published.put("p", 0, 3, seg, 4);
        map.advance_seq_no(1);
        let del = map
            .delete("p", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .unwrap();
        assert_eq!(del.tombstoned, Some((seg, 4)));
        // The delete is processed, so only the pending segment tombstone can keep the entry.
        map.mark_seq_no_completed(SeqNo::from_raw(0).expect("seq_no"));
        map.mark_seq_no_completed(del.seq_no);
        assert_eq!(map.local_checkpoint(), del.seq_no);
        let later = map.now_ms() + 10 * GC_MS;
        // The segment tombstone is still pending: the published copy would resurrect.
        assert_eq!(map.prune_deleted_at(later, GC_MS), 0);
        assert!(map.get_or_published("p").unwrap().deleted);
        // A refresh drains and applies it to the live docs; now the entry may go.
        map.drain_tombstones();
        assert_eq!(map.prune_deleted_at(later, GC_MS), 1);
    }

    #[test]
    fn prune_deleted_skips_entries_that_were_replaced_and_never_touches_live_ones() {
        let map = LiveVersionMap::new("gc-stale", ShardId::new(0));
        index_and_complete(&map, "a");
        map.delete("a", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .unwrap();
        let recreated = index_and_complete(&map, "a");
        index_and_complete(&map, "b");
        assert_eq!(map.deleted_len(), 0);
        let later = map.now_ms() + 10 * GC_MS;
        assert_eq!(map.prune_deleted_at(later, GC_MS), 0);
        assert_eq!(map.get("a").unwrap().seq_no, recreated.seq_no);
        assert_eq!(map.live_len(), 2);
        // Deleting again queues a second stamp; only that one prunes the entry.
        map.delete("a", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .unwrap();
        assert_eq!(map.prune_deleted_at(later + 10 * GC_MS, GC_MS), 1);
        assert_eq!(map.live_len(), 1);
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn prune_deleted_shrinks_emptied_tables() {
        let map = LiveVersionMap::new("gc-shrink", ShardId::new(0));
        for i in 0..20_000u32 {
            let id = format!("id-{i}");
            index_and_complete(&map, &id);
            map.delete(&id, PrimaryTerm::INITIAL, ConcurrencyCheck::None)
                .unwrap();
        }
        let capacity = |map: &LiveVersionMap| -> usize {
            map.shards
                .iter()
                .map(|s| s.0.read().unwrap().deleted_capacity())
                .sum()
        };
        let grown = capacity(&map);
        assert_eq!(map.deleted_len(), 20_000);
        let later = map.now_ms() + 10 * GC_MS;
        assert_eq!(map.prune_deleted_at(later, GC_MS), 20_000);
        assert_eq!(map.deleted_len(), 0);
        let kept = capacity(&map);
        assert!(kept < grown / 8, "kept {kept} of {grown}");
    }

    #[test]
    fn segment_swap_moves_tombstones_and_entries() {
        let (map, published) = bounded_map();
        let old_a = SegmentUlid::from_bytes([0x51; 16]);
        let old_b = SegmentUlid::from_bytes([0x52; 16]);
        let other = SegmentUlid::from_bytes([0x53; 16]);
        let merged = SegmentUlid::from_bytes([0x54; 16]);
        published.put("x", 0, 1, old_a, 0);
        published.put("y", 1, 1, other, 4);
        // Overwrite x (tombstone for old_a doc 0) and delete y (tombstone for `other`).
        map.commit_write(
            "x",
            DocOpType::Index,
            ConcurrencyCheck::None,
            PrimaryTerm::INITIAL,
        )
        .unwrap();
        map.delete("y", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .unwrap();
        // A tombstone of old_b doc 3 that the merge dropped, and an entry located in old_b.
        map.record_tombstone(old_b, 3, SeqNo::new(9).unwrap());
        map.commit_write(
            "z",
            DocOpType::Index,
            ConcurrencyCheck::None,
            PrimaryTerm::INITIAL,
        )
        .unwrap();
        let z_seq = map.get("z").unwrap().seq_no;
        assert!(map.attach_flushed_location("z", z_seq, old_b, 2));

        {
            let mut swap = map.begin_segment_swap();
            swap.remap_tombstones(&[old_a, old_b], |ulid, doc| {
                (ulid == old_a && doc == 0).then_some((merged, 11))
            });
            let moved = swap.relocate_entries(&[old_a, old_b], |ulid, doc| {
                (ulid == old_b && doc == 2).then_some((merged, 12))
            });
            assert_eq!(moved, 1);
        }

        assert!(map.is_tombstoned(merged, 11));
        assert!(!map.is_tombstoned(old_a, 0));
        assert!(!map.is_tombstoned(old_b, 3));
        assert!(map.is_tombstoned(other, 4));
        assert_eq!(map.tombstone_count(), 2);
        let z = map.get("z").unwrap();
        assert_eq!((z.segment_ulid, z.doc_id), (Some(merged), Some(12)));
    }

    #[test]
    fn requeued_tombstones_survive_a_drain() {
        let map = LiveVersionMap::new("requeue", ShardId::new(0));
        let seg = SegmentUlid::from_bytes([0x61; 16]);
        map.record_tombstone(seg, 1, SeqNo::new(3).unwrap());
        let drained = map.drain_tombstones();
        assert_eq!(drained.len(), 1);
        assert_eq!(map.tombstone_count(), 0);
        map.requeue_tombstones(drained);
        assert!(map.is_tombstoned(seg, 1));
        assert_eq!(map.tombstone_count(), 1);
    }

    #[test]
    fn drain_through_leaves_later_generations_in_the_log() {
        let map = LiveVersionMap::new("drain-through", ShardId::new(0));
        let seg = SegmentUlid::from_bytes([0x62; 16]);
        map.record_tombstone_at(seg, 1, SeqNo::new(3).unwrap(), 5);
        map.record_tombstone_at(seg, 2, SeqNo::new(4).unwrap(), 9);
        map.record_tombstone_at(seg, 3, SeqNo::new(5).unwrap(), 0);
        let drained = map.drain_tombstones_through(5);
        let mut drained_docs: Vec<u32> = drained.iter().map(|t| t.doc_id).collect();
        drained_docs.sort_unstable();
        assert_eq!(drained_docs, vec![1, 3]);
        assert!(!map.is_tombstoned(seg, 1));
        assert!(!map.is_tombstoned(seg, 3));
        assert!(
            map.is_tombstoned(seg, 2),
            "the tombstone after the cut keeps hiding the old version"
        );
        assert_eq!(map.tombstone_count(), 1);
        assert_eq!(map.pending_tombstone_floor(), 4);
        let rest = map.drain_tombstones_through(9);
        assert_eq!(rest.len(), 1);
        assert_eq!(map.tombstone_count(), 0);
        assert!(!map.is_tombstoned(seg, 2));
    }

    #[test]
    fn coalesced_tombstone_applies_at_the_smallest_generation() {
        let map = LiveVersionMap::new("coalesce", ShardId::new(0));
        let seg = SegmentUlid::from_bytes([0x63; 16]);
        map.record_tombstone_at(seg, 1, SeqNo::new(8).unwrap(), 20);
        map.record_tombstone_at(seg, 1, SeqNo::new(6).unwrap(), 10);
        map.record_tombstone_at(seg, 1, SeqNo::new(9).unwrap(), 30);
        assert_eq!(map.tombstone_count(), 1);
        let kept = map.drain_tombstones_through(9);
        assert!(kept.is_empty(), "generation 10 is after the cut");
        let drained = map.drain_tombstones_through(10);
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].nrt_generation, 10);
        assert_eq!(
            drained[0].seq_no,
            SeqNo::new(6).unwrap(),
            "a commit never claims more than the earliest operation"
        );
    }

    #[test]
    fn overwriting_a_buffered_version_hands_its_generation_to_the_flushed_copy() {
        let map = LiveVersionMap::new("superseded", ShardId::new(0));
        let seg_a = SegmentUlid::from_bytes([0x71; 16]);
        let seg_b = SegmentUlid::from_bytes([0x72; 16]);
        let v1 = index_and_complete(&map, "x");
        let v2 = index_and_complete(&map, "x");
        assert_eq!(map.superseded_len(), 1, "v1 had no location when v2 came");
        assert_eq!(map.tombstone_count(), 0);
        let cut = map.bump_nrt_generation();
        let v3 = index_and_complete(&map, "x");
        assert_eq!(map.superseded_len(), 2);

        // v1 and v2 are flushed after the cut, but their obsolescence predates it for v1 only.
        assert!(!map.attach_flushed_location("x", v1.seq_no, seg_a, 0));
        assert!(!map.attach_flushed_location("x", v2.seq_no, seg_b, 0));
        assert_eq!(map.superseded_len(), 0, "attach takes the records out");
        let drained = map.drain_tombstones_through(cut);
        assert_eq!(drained.len(), 1);
        assert_eq!((drained[0].segment_ulid, drained[0].doc_id), (seg_a, 0));
        assert_eq!(drained[0].seq_no, v2.seq_no);
        assert!(map.is_tombstoned(seg_b, 0), "v2 stays visible until v3 is");
        let later = map.drain_tombstones_through(map.nrt_generation());
        assert_eq!(later.len(), 1);
        assert_eq!(later[0].seq_no, v3.seq_no);
    }

    #[test]
    fn deleting_a_buffered_version_is_remembered_and_appends_are_not() {
        let map = LiveVersionMap::new("superseded-delete", ShardId::new(0));
        let seg = SegmentUlid::from_bytes([0x73; 16]);
        let v1 = index_and_complete(&map, "x");
        index_and_complete(&map, "y");
        assert_eq!(map.superseded_len(), 0, "appends of new ids store nothing");
        let deleted = map.delete("x", PrimaryTerm::INITIAL, ConcurrencyCheck::None);
        let deleted = deleted.unwrap();
        assert_eq!(map.superseded_len(), 1);
        let cut = map.bump_nrt_generation();
        assert!(!map.attach_flushed_location("x", v1.seq_no, seg, 0));
        let drained = map.drain_tombstones_through(cut);
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].seq_no, deleted.seq_no);
    }

    #[test]
    fn purge_forgets_records_up_to_the_cut_only() {
        let map = LiveVersionMap::new("purge", ShardId::new(0));
        index_and_complete(&map, "x");
        index_and_complete(&map, "x");
        let cut = map.bump_nrt_generation();
        index_and_complete(&map, "x");
        assert_eq!(map.superseded_len(), 2);
        assert_eq!(map.purge_superseded_through(cut), 1);
        assert_eq!(map.superseded_len(), 1);
        assert_eq!(map.purge_superseded_through(map.nrt_generation()), 1);
        assert_eq!(map.superseded_len(), 0);
    }

    #[test]
    fn attach_without_a_record_falls_back_to_the_current_entry() {
        let map = LiveVersionMap::new("attach-fallback", ShardId::new(0));
        let seg = SegmentUlid::from_bytes([0x74; 16]);
        // A version nobody superseded through the map (for example one that was dropped).
        let stray = SeqNo::new(40).unwrap();
        assert!(!map.attach_flushed_location("gone", stray, seg, 4));
        let drained = map.drain_tombstones_through(0);
        assert_eq!(
            drained.len(),
            1,
            "an id missing from the map applies at once"
        );
        assert_eq!(drained[0].seq_no, stray);

        let v1 = index_and_complete(&map, "kept");
        let cut = map.bump_nrt_generation();
        assert!(!map.attach_flushed_location("kept", SeqNo::new(41).unwrap(), seg, 5));
        assert!(map.drain_tombstones_through(cut).is_empty());
        let later = map.drain_tombstones_through(map.nrt_generation());
        assert_eq!(later.len(), 1);
        assert_eq!(later[0].seq_no, v1.seq_no);
    }

    #[test]
    fn out_of_order_checkpoint_advances_contiguously() {
        let map = LiveVersionMap::new("cp-test", ShardId::new(1));
        let s0 = SeqNo::new(0).expect("seq 0");
        let s1 = SeqNo::new(1).expect("seq 1");
        let s2 = SeqNo::new(2).expect("seq 2");

        assert_eq!(map.mark_seq_no_completed(s2), SeqNo::NO_OPS_PERFORMED);
        assert_eq!(map.mark_seq_no_completed(s1), SeqNo::NO_OPS_PERFORMED);
        assert_eq!(map.mark_seq_no_completed(s0), s2);
        assert_eq!(map.local_checkpoint(), s2);
    }

    #[test]
    fn retire_segment_docs_drops_only_matching_entries() {
        let (map, published) = bounded_map();
        let seg_a = SegmentUlid::from_bytes([0x11; 16]);
        let seg_b = SegmentUlid::from_bytes([0x22; 16]);
        let c1 = index_and_complete(&map, "keep-old-seq");
        let c2 = index_and_complete(&map, "retire-me");
        let c3 = index_and_complete(&map, "other-seg");
        let c4 = index_and_complete(&map, "deleted-me");
        assert!(map.attach_flushed_location("keep-old-seq", c1.seq_no, seg_a, 0));
        assert!(map.attach_flushed_location("retire-me", c2.seq_no, seg_a, 1));
        assert!(map.attach_flushed_location("other-seg", c3.seq_no, seg_b, 0));
        assert!(map.attach_flushed_location("deleted-me", c4.seq_no, seg_a, 2));
        // Overwrite `keep-old-seq` and delete `deleted-me` before retiring `seg_a`.
        let c1_new = index_and_complete(&map, "keep-old-seq");
        map.delete("deleted-me", PrimaryTerm::INITIAL, ConcurrencyCheck::None)
            .expect("delete");
        published.put("retire-me", c2.seq_no.as_i64(), c2.version, seg_a, 1);
        let docs = vec![
            ("keep-old-seq".to_owned(), c1.seq_no, 0),
            ("retire-me".to_owned(), c2.seq_no, 1),
            ("deleted-me".to_owned(), c4.seq_no, 2),
        ];
        let hashes: Vec<u64> = docs.iter().map(|(id, _, _)| hash_doc_id(id)).collect();
        assert_eq!(map.retire_segment_docs(seg_a, &docs, &hashes), 1);
        assert!(map.get("retire-me").is_none());
        assert_eq!(
            map.get("keep-old-seq").expect("overwritten").seq_no,
            c1_new.seq_no
        );
        assert_eq!(
            map.get("other-seg").expect("other segment").segment_ulid,
            Some(seg_b)
        );
        assert!(map.get("deleted-me").expect("tombstone").deleted);
    }

    #[test]
    fn with_locked_counts_excludes_retire_until_released() {
        let (map, published) = bounded_map();
        let map = std::sync::Arc::new(map);
        let seg = SegmentUlid::from_bytes([0x33; 16]);
        let c = index_and_complete(&map, "x");
        assert!(map.attach_flushed_location("x", c.seq_no, seg, 0));
        published.put("x", c.seq_no.as_i64(), c.version, seg, 0);
        let docs = vec![("x".to_owned(), c.seq_no, 0)];
        let hashes = vec![hash_doc_id("x")];
        let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let retired = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let map_bg = std::sync::Arc::clone(&map);
        let started_bg = std::sync::Arc::clone(&started);
        let retired_bg = std::sync::Arc::clone(&retired);
        let (seen_before, handle) = map.with_locked_counts(|counts| {
            let stripe = &map.shards[map.stripe_for_hash(hash_doc_id("x"))].0;
            assert!(
                stripe.try_write().is_err(),
                "with_locked_counts must hold the stripe read lock"
            );
            let handle = std::thread::spawn(move || {
                started_bg.store(true, Ordering::Release);
                let n = map_bg.retire_segment_docs(seg, &docs, &hashes);
                retired_bg.store(true, Ordering::Release);
                n
            });
            let mut spins = 0u32;
            while !started.load(Ordering::Acquire) && spins < 100_000 {
                std::thread::yield_now();
                spins += 1;
            }
            assert!(started.load(Ordering::Acquire), "worker never started");
            std::thread::yield_now();
            // `retire_segment_docs` cannot acquire the stripe write lock while we hold read locks.
            let live = counts.live_len_excluding(|_| false);
            assert!(!retired.load(Ordering::Acquire));
            (live, handle)
        });
        assert_eq!(seen_before, 1);
        assert_eq!(handle.join().expect("join"), 1);
    }

    #[test]
    fn retire_segment_docs_handles_multiple_bounded_batches() {
        let (map, published) = bounded_map();
        let seg = SegmentUlid::from_bytes([0x44; 16]);
        let count = FLUSH_DOC_BATCH * 2 + 17;
        let mut docs = Vec::with_capacity(count);
        let mut hashes = Vec::with_capacity(count);
        for i in 0..count {
            let id = format!("b-{i}");
            let c = index_and_complete(&map, &id);
            assert!(map.attach_flushed_location(&id, c.seq_no, seg, i as u32));
            published.put(&id, c.seq_no.as_i64(), c.version, seg, i as u32);
            hashes.push(hash_doc_id(&id));
            docs.push((id, c.seq_no, i as u32));
        }
        // Overwrite one document in the second batch so retire must leave it intact.
        let keep_id = format!("b-{}", FLUSH_DOC_BATCH + 3);
        let _keep = index_and_complete(&map, &keep_id);
        assert_eq!(map.retire_segment_docs(seg, &docs, &hashes), count - 1);
        assert_eq!(map.len(), 1);
        assert!(map.get(&keep_id).is_some());
    }
}
