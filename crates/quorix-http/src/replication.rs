//! Replication interface of the engine: the operations that leave a primary, the hook that sends
//! them to the other copies, the checkpoints, and the operations a shard keeps for them.

use std::any::Any;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use hyper::body::Bytes;
use quorix_common::{IndexUuid, QuorixError, QuorixResult, ReplicationFault, ShardKey};

use crate::operation_permits::OperationPermits;

/// What an operation does to its document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpKind {
    /// Index or create a document.
    Index {
        /// Canonical `_source`, shared with the request it came from.
        source: Bytes,
        /// Routing key of the request.
        routing: Option<String>,
    },
    /// Delete a document.
    Delete,
    /// A sequence number without an operation (a write that failed after it took the number, or
    /// a hole that a new primary closes).
    NoOp,
}

/// One operation of a primary, as the other copies apply it. `version` is `0` only for records
/// that an older release wrote to its log without a version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplicatedOp {
    /// Sequence number assigned by the primary.
    pub seq_no: u64,
    /// Primary term of the primary that assigned it.
    pub primary_term: u64,
    /// Document version after the operation.
    pub version: u64,
    /// Document `_id` (empty for a no-op).
    pub id: String,
    /// What the operation does.
    pub kind: OpKind,
}

impl ReplicatedOp {
    /// A no-op for `seq_no`.
    #[must_use]
    pub fn no_op(seq_no: u64, primary_term: u64) -> Self {
        Self {
            seq_no,
            primary_term,
            version: 0,
            id: String::new(),
            kind: OpKind::NoOp,
        }
    }

    /// Approximate memory held by the operation.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let source = match &self.kind {
            OpKind::Index { source, routing } => {
                source.len() + routing.as_ref().map_or(0, String::len)
            }
            OpKind::Delete | OpKind::NoOp => 0,
        };
        64 + self.id.len() + source
    }
}

/// The operations of one request (or one bulk) for one shard unit, in sequence order.
#[derive(Debug, Clone)]
pub struct OpBatch {
    /// Index name.
    pub index: String,
    /// Shard identity (index UUID and unit number).
    pub key: ShardKey,
    /// Highest primary term of the operations.
    pub primary_term: u64,
    /// The operations.
    pub ops: Vec<ReplicatedOp>,
    /// Refresh the copies before they answer.
    pub refresh: bool,
    /// `timeout` of the request that wrote the operations, `None` when it had none.
    pub timeout: Option<std::time::Duration>,
}

/// A copy that did not confirm an operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyFailure {
    /// Node that holds the copy.
    pub node: String,
    /// Why it failed.
    pub error: QuorixError,
    /// Always `false`: a primary does not fail itself here.
    pub primary: bool,
}

/// How many copies took part in a write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardAck {
    /// Copies the write was meant for.
    pub total: u32,
    /// Copies that confirmed it (the primary included).
    pub successful: u32,
    /// Copies that failed.
    pub failed: Vec<CopyFailure>,
}

impl ShardAck {
    /// The answer of a node that has no other copy.
    #[must_use]
    pub const fn single() -> Self {
        Self {
            total: 1,
            successful: 1,
            failed: Vec::new(),
        }
    }
}

impl Default for ShardAck {
    fn default() -> Self {
        Self::single()
    }
}

/// Permission to write as primary, held until the operations were replicated.
pub struct WritePermit {
    /// Primary term of the active primary.
    pub term: u64,
    /// Whatever the hook needs to keep (an in-flight counter, for example); dropped when the
    /// replication of the write is over.
    pub guard: Box<dyn Any + Send>,
}

impl fmt::Debug for WritePermit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WritePermit")
            .field("term", &self.term)
            .finish_non_exhaustive()
    }
}

/// Connects the write path of a primary to the other copies of the index.
pub trait ReplicationHook: Send + Sync {
    /// Called before a write starts, outside all locks. An error means that this node is not (or
    /// not yet) the active primary, or that too few copies are active.
    fn begin_write(
        &self,
        uuid: &IndexUuid,
        index: &str,
        wait_for_active_shards: Option<&str>,
    ) -> QuorixResult<WritePermit>;

    /// [`Self::begin_write`] for a request that has its own `timeout`: the wait for the primary
    /// and for the active copies ends then. A hook without waits ignores it.
    fn begin_write_within(
        &self,
        uuid: &IndexUuid,
        index: &str,
        wait_for_active_shards: Option<&str>,
        _timeout: Option<std::time::Duration>,
    ) -> QuorixResult<WritePermit> {
        self.begin_write(uuid, index, wait_for_active_shards)
    }

    /// [`Self::begin_write_within`] for a specific physical shard unit.
    fn begin_write_shard(
        &self,
        key: ShardKey,
        index: &str,
        wait_for_active_shards: Option<&str>,
        timeout: Option<std::time::Duration>,
    ) -> QuorixResult<WritePermit> {
        self.begin_write_within(&key.uuid, index, wait_for_active_shards, timeout)
    }

    /// Sends the operations to the other copies and waits for them. Called outside all engine
    /// locks, after the local write is durable and before the answer.
    fn replicate(&self, batch: OpBatch) -> QuorixResult<ShardAck>;

    /// Replicates multiple shard batches and returns each shard's outcome.
    ///
    /// Implementations should replicate different shards concurrently while dropping each shard's
    /// permit as soon as that shard finishes.
    fn replicate_batches(
        &self,
        batches: Vec<(OpBatch, Option<WritePermit>)>,
    ) -> std::collections::BTreeMap<ShardKey, QuorixResult<ShardAck>> {
        let mut acks = std::collections::BTreeMap::new();
        for (batch, permit) in batches {
            let key = batch.key;
            let res = self.replicate(batch);
            drop(permit);
            acks.insert(key, res);
        }
        acks
    }

    /// Reports a tragic WAL append failure on the primary copy of `key` so the cluster can fail
    /// this copy and promote a healthy in-sync replica when one exists.
    fn fail_primary_shard(&self, _key: ShardKey, _index: &str, _error: &QuorixError) {}
}

/// What a copy reports after it applied operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplicaCheckpoints {
    /// Highest sequence number below which every operation was applied.
    pub local_checkpoint: i64,
    /// Highest sequence number the copy has seen.
    pub max_seq_no: i64,
}

/// Checkpoints and term of one copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoints {
    /// Local checkpoint: contiguous, holes count.
    pub local: i64,
    /// Global checkpoint (`-1` until one was set).
    pub global: i64,
    /// Highest sequence number seen.
    pub max_seq_no: i64,
    /// Primary term known to the copy.
    pub primary_term: u64,
}

/// Value of the global checkpoint while none was ever set.
pub(crate) const GLOBAL_CHECKPOINT_UNTRACKED: i64 = i64::MIN;

/// Most memory that the retained operations of one shard may hold. Older operations are
/// dropped beyond it and the copies that need them recover from files instead.
pub(crate) const RETAINED_OPS_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Node-wide cap for operations retained after a recovery without a global checkpoint.
/// Shards that do not fit forget through their highest recovered sequence number and recover
/// from files instead.
pub(crate) const UNTRACKED_RETAINED_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Tracks node-wide memory held by operations recovered without a global checkpoint.
#[derive(Debug)]
pub(crate) struct UntrackedBudget {
    used: AtomicUsize,
    max: AtomicUsize,
}

impl UntrackedBudget {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            used: AtomicUsize::new(0),
            max: AtomicUsize::new(max_bytes),
        }
    }

    pub(crate) fn try_reserve(&self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let max = self.max.load(Ordering::Acquire);
        let mut current = self.used.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(bytes) else {
                return false;
            };
            if next > max {
                return false;
            }
            match self.used.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(observed) => current = observed,
            }
        }
    }

    pub(crate) fn release(&self, bytes: usize) {
        if bytes > 0 {
            self.used.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    #[cfg(test)]
    pub(crate) fn used_bytes(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn set_max_for_test(&self, max_bytes: usize) {
        self.max.store(max_bytes, Ordering::Release);
    }
}

/// Operations above the global checkpoint, shared with the files that are kept for a restart.
#[derive(Debug)]
pub(crate) struct RetainedOps {
    ops: BTreeMap<u64, ReplicatedOp>,
    bytes: usize,
    /// Operations up to this sequence number are not (or no longer) held.
    gone_through: i64,
    /// `true` once `finish_unit_recovery` initialized retention from the WAL so
    /// `set_replication_hook` does not discard those recovered operations.
    recovered: bool,
    /// Node-wide budget holding bytes reserved by recovery without a global checkpoint.
    untracked_budget: Option<Arc<UntrackedBudget>>,
    /// Bytes currently charged to `untracked_budget` for ops with `seq_no <= untracked_through`.
    untracked_bytes: usize,
    /// Highest sequence number covered by `untracked_bytes`.
    untracked_through: i64,
}

impl RetainedOps {
    const fn new() -> Self {
        Self {
            ops: BTreeMap::new(),
            bytes: 0,
            gone_through: -1,
            recovered: false,
            untracked_budget: None,
            untracked_bytes: 0,
            untracked_through: -1,
        }
    }

    pub(crate) fn mark_recovered(&mut self) {
        self.recovered = true;
    }

    pub(crate) fn is_recovered(&self) -> bool {
        self.recovered
    }

    fn release_untracked(&mut self, bytes: usize) {
        let take = bytes.min(self.untracked_bytes);
        if take > 0 {
            self.untracked_bytes -= take;
            if let Some(budget) = &self.untracked_budget {
                budget.release(take);
            }
        }
    }

    /// Reserves node-wide budget for operations recovered without a global checkpoint.
    /// Returns `false` if the shard alone exceeds [`RETAINED_OPS_MAX_BYTES`] or the node budget.
    pub(crate) fn reserve_untracked(
        &mut self,
        budget: &Arc<UntrackedBudget>,
        ops: &[&ReplicatedOp],
        through: i64,
    ) -> bool {
        let mut total = 0usize;
        for op in ops {
            total = total.saturating_add(op.heap_bytes());
        }
        if total > RETAINED_OPS_MAX_BYTES || !budget.try_reserve(total) {
            return false;
        }
        self.release_untracked(self.untracked_bytes);
        self.untracked_budget = Some(Arc::clone(budget));
        self.untracked_bytes = total;
        self.untracked_through = through;
        true
    }

    /// Drops ops charged to the node-wide untracked budget and marks them forgotten.
    pub(crate) fn clear_untracked(&mut self) {
        if self.untracked_bytes > 0 {
            self.forget_through(self.untracked_through);
        }
    }

    /// Declares that operations up to `seq_no` are not held.
    pub(crate) fn forget_through(&mut self, seq_no: i64) {
        self.gone_through = self.gone_through.max(seq_no);
        self.drop_through(seq_no);
    }

    /// Holds `op`; a newer record of the same sequence number replaces the older one.
    pub(crate) fn insert(&mut self, op: ReplicatedOp) {
        let seq = i64::try_from(op.seq_no).unwrap_or(i64::MAX);
        if seq <= self.gone_through {
            return;
        }
        self.bytes += op.heap_bytes();
        if let Some(old) = self.ops.insert(op.seq_no, op) {
            let old_bytes = old.heap_bytes();
            self.bytes = self.bytes.saturating_sub(old_bytes);
            if seq <= self.untracked_through {
                self.release_untracked(old_bytes);
            }
        }
        while self.bytes > RETAINED_OPS_MAX_BYTES {
            let Some((seq_no, old)) = self.ops.pop_first() else {
                break;
            };
            let old_bytes = old.heap_bytes();
            let old_seq = i64::try_from(seq_no).unwrap_or(i64::MAX);
            self.bytes = self.bytes.saturating_sub(old_bytes);
            if old_seq <= self.untracked_through {
                self.release_untracked(old_bytes);
            }
            self.gone_through = self.gone_through.max(old_seq);
        }
    }

    /// Drops the operations up to and including `seq_no`.
    pub(crate) fn drop_through(&mut self, seq_no: i64) {
        let Ok(next) = u64::try_from(seq_no.saturating_add(1)) else {
            return;
        };
        let kept = self.ops.split_off(&next);
        let dropped = std::mem::replace(&mut self.ops, kept);
        let mut released_untracked = 0usize;
        for op in dropped.values() {
            let op_bytes = op.heap_bytes();
            self.bytes = self.bytes.saturating_sub(op_bytes);
            if i64::try_from(op.seq_no).is_ok_and(|s| s <= self.untracked_through) {
                released_untracked = released_untracked.saturating_add(op_bytes);
            }
        }
        self.release_untracked(released_untracked);
    }

    /// Removes the operations with sequence numbers in `seqs` (used when a bulk WAL append fails
    /// so unpersisted ops are not served to peers).
    pub(crate) fn remove_seqs(&mut self, seqs: &impl Fn(u64) -> bool) {
        let to_remove: Vec<u64> = self.ops.keys().copied().filter(|seq| seqs(*seq)).collect();
        let mut released_untracked = 0usize;
        for seq in to_remove {
            if let Some(op) = self.ops.remove(&seq) {
                let op_bytes = op.heap_bytes();
                self.bytes = self.bytes.saturating_sub(op_bytes);
                if i64::try_from(seq).is_ok_and(|s| s <= self.untracked_through) {
                    released_untracked = released_untracked.saturating_add(op_bytes);
                }
            }
        }
        self.release_untracked(released_untracked);
    }

    /// The operations with a sequence number above `seq_no`, in sequence order.
    pub(crate) fn above(&self, seq_no: i64) -> QuorixResult<Vec<ReplicatedOp>> {
        self.check_retained(seq_no)?;
        let from = u64::try_from(seq_no.saturating_add(1)).unwrap_or(0);
        Ok(self.ops.range(from..).map(|(_, op)| op.clone()).collect())
    }

    /// The first operations above `seq_no`, in sequence order, of at most `max_bytes` (one
    /// operation at least), and whether more follow. Only the page is copied.
    pub(crate) fn above_page(
        &self,
        seq_no: i64,
        max_bytes: usize,
    ) -> QuorixResult<(Vec<ReplicatedOp>, bool)> {
        self.check_retained(seq_no)?;
        let from = u64::try_from(seq_no.saturating_add(1)).unwrap_or(0);
        let mut page = Vec::new();
        let mut bytes = 0usize;
        for (_, op) in self.ops.range(from..) {
            let size = op.heap_bytes();
            if !page.is_empty() && bytes.saturating_add(size) > max_bytes {
                return Ok((page, true));
            }
            bytes = bytes.saturating_add(size);
            page.push(op.clone());
        }
        Ok((page, false))
    }

    fn check_retained(&self, seq_no: i64) -> QuorixResult<()> {
        if seq_no < self.gone_through {
            return Err(QuorixError::Replication {
                fault: ReplicationFault::OpsNotRetained,
                reason: format!(
                    "operations up to [{}] are no longer retained, [{}] was asked for",
                    self.gone_through,
                    seq_no.saturating_add(1)
                ),
            });
        }
        Ok(())
    }
}

impl Drop for RetainedOps {
    fn drop(&mut self) {
        self.release_untracked(self.untracked_bytes);
    }
}

/// Term, global checkpoint and retained operations of one shard.
#[derive(Debug)]
pub(crate) struct ShardReplication {
    primary_term: AtomicU64,
    /// Term before the most recent raise (`0` until the term has been raised once).
    prev_term: AtomicU64,
    /// Highest sequence number seen at the moment of the most recent term raise (`-1` until raised).
    prev_term_max_seq: AtomicI64,
    global_checkpoint: AtomicI64,
    pub(crate) retained: Mutex<RetainedOps>,
    /// No-ops of failed writes that the next replication takes along.
    noops: Mutex<Vec<ReplicatedOp>>,
    /// Applies of replicated operations hold it shared; a raise of the term takes it alone.
    pub(crate) permits: OperationPermits,
}

impl ShardReplication {
    pub(crate) const fn new() -> Self {
        Self {
            primary_term: AtomicU64::new(1),
            prev_term: AtomicU64::new(0),
            prev_term_max_seq: AtomicI64::new(-1),
            global_checkpoint: AtomicI64::new(GLOBAL_CHECKPOINT_UNTRACKED),
            retained: Mutex::new(RetainedOps::new()),
            noops: Mutex::new(Vec::new()),
            permits: OperationPermits::new(),
        }
    }

    pub(crate) fn lock_noops(&self) -> std::sync::MutexGuard<'_, Vec<ReplicatedOp>> {
        self.noops.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// The primary term of the shard.
    #[inline]
    pub(crate) fn term(&self) -> u64 {
        self.primary_term.load(Ordering::Acquire)
    }

    /// Raises the term without recording a previous-term sequence-number boundary (used when
    /// initializing a shard from recovery or cluster state). Returns `true` when it changed.
    pub(crate) fn raise_term(&self, term: u64) -> bool {
        self.primary_term.fetch_max(term, Ordering::AcqRel) < term
    }

    /// Raises the term from `old_term` to `term`, recording `max_seq` as the sequence-number
    /// boundary of the previous term. Caller must hold the exclusive operation permit so no
    /// apply races with the update.
    pub(crate) fn raise_term_from(&self, old_term: u64, term: u64, max_seq: i64) -> bool {
        if self.primary_term.fetch_max(term, Ordering::AcqRel) < term {
            self.prev_term_max_seq.store(max_seq, Ordering::Release);
            self.prev_term.store(old_term, Ordering::Release);
            true
        } else {
            false
        }
    }

    /// The `(prev_term, prev_term_max_seq)` snapshot captured at the most recent term raise.
    #[inline]
    pub(crate) fn prev_term_boundary(&self) -> (u64, i64) {
        let prev_term = self.prev_term.load(Ordering::Acquire);
        let prev_max = self.prev_term_max_seq.load(Ordering::Acquire);
        (prev_term, prev_max)
    }

    /// The global checkpoint, `None` while none was set.
    pub(crate) fn global(&self) -> Option<i64> {
        match self.global_checkpoint.load(Ordering::Acquire) {
            GLOBAL_CHECKPOINT_UNTRACKED => None,
            value => Some(value),
        }
    }

    /// Raises the global checkpoint to `value`; returns the new value when it rose.
    pub(crate) fn raise_global(&self, value: i64) -> Option<i64> {
        let previous = self.global_checkpoint.fetch_max(value, Ordering::AcqRel);
        (previous < value).then_some(value)
    }

    pub(crate) fn lock_retained(&self) -> std::sync::MutexGuard<'_, RetainedOps> {
        self.retained.lock().unwrap_or_else(|p| p.into_inner())
    }
}

#[cfg(test)]
mod retained_page_tests {
    use super::*;

    fn held(seqs: std::ops::Range<u64>) -> RetainedOps {
        let mut held = RetainedOps::new();
        for seq in seqs {
            held.insert(ReplicatedOp::no_op(seq, 1));
        }
        held
    }

    #[test]
    fn a_page_is_cut_at_the_limit_and_says_that_more_follow() {
        let held = held(0..10);
        let each = ReplicatedOp::no_op(0, 1).heap_bytes();
        let (page, more) = held.above_page(-1, each * 4).expect("page");
        let seqs: Vec<u64> = page.iter().map(|op| op.seq_no).collect();
        assert_eq!(seqs, vec![0, 1, 2, 3]);
        assert!(more);
        let (rest, more) = held.above_page(3, each * 100).expect("rest");
        assert_eq!(rest.len(), 6);
        assert!(!more);
    }

    #[test]
    fn a_page_holds_one_operation_even_when_it_is_over_the_limit() {
        let held = held(0..3);
        let (page, more) = held.above_page(-1, 1).expect("page");
        assert_eq!(page.len(), 1);
        assert!(more);
    }

    #[test]
    fn nothing_above_gives_an_empty_page_and_dropped_operations_are_refused() {
        let mut held = held(0..3);
        let (page, more) = held.above_page(5, 100).expect("page");
        assert!(page.is_empty());
        assert!(!more);
        held.forget_through(1);
        assert!(held.above_page(0, 100).is_err());
        assert!(held.above_page(1, 100).is_ok());
    }
}
