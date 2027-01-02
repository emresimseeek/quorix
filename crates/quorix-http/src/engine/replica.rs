//! The replication side of the engine: collecting the operations of a primary, replicating them,
//! applying them on a copy, checkpoints, the operations that are kept for the other copies, and
//! the restart that replays the WAL.

use super::*;
use crate::operation_permits::EXCLUSIVE_WAIT;
use crate::replication::{Checkpoints, ReplicaCheckpoints};
use quorix_common::ReplicationFault;
use quorix_index::LiveVersionMap;

/// Documents of a replicated batch that one pool task applies.
const REPLICA_CHUNK_OPS: usize = 256;

/// Most holes that [`SingleNodeEngine::fill_gaps`] closes in one call.
const MAX_FILLED_HOLES: usize = 1 << 20;

pub(super) fn mapping_missing_error(index: &str) -> QuorixError {
    QuorixError::Replication {
        fault: ReplicationFault::MappingMissing,
        reason: format!("the mapping of [{index}] on this copy lacks a field of the operation"),
    }
}

pub(super) fn no_local_copy_error(uuid: &IndexUuid) -> QuorixError {
    QuorixError::NoLocalCopy {
        index: uuid.to_hyphenated_string(),
    }
}

pub(super) fn no_local_key_error(key: ShardKey) -> QuorixError {
    if key.shard == 0 {
        no_local_copy_error(&key.uuid)
    } else {
        QuorixError::NoLocalCopy {
            index: format!("{}[{}]", key.uuid.to_hyphenated_string(), key.shard),
        }
    }
}

fn seq_of(seq_no: u64) -> QuorixResult<SeqNo> {
    SeqNo::new(seq_no)
}

/// One operation of a replicated batch together with its prepared document.
struct ReplicaItem {
    op: ReplicatedOp,
    prepared: Option<PreparedDocument<'static>>,
    companion_terms: Vec<(FieldId, String, String)>,
}

/// What applying one operation did.
pub(super) struct Applied {
    pub(super) seq_no: u64,
    pub(super) id: String,
    pub(super) is_delete: bool,
    pub(super) stale: bool,
    pub(super) flushed: bool,
    /// `_source` of an index operation, for the real-time get until the next refresh.
    pub(super) source: Option<Bytes>,
    pub(super) routing: Option<String>,
}

impl SingleNodeEngine {
    // ----- hook, term, checkpoints ---------------------------------------------------------

    /// Installs the hook that replicates the operations of this node's primaries. May be called
    /// once. Retained operations of indices that existed before start with their current
    /// maximum sequence number.
    pub fn set_replication_hook(&self, hook: Arc<dyn ReplicationHook>) -> QuorixResult<()> {
        self.replication_hook
            .set(hook)
            .map_err(|_| QuorixError::IllegalState {
                reason: "a replication hook is installed already".to_owned(),
            })?;
        let shards: Vec<Arc<IndexShard>> = self
            .indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
            .cloned()
            .collect();
        for shard in shards {
            if shard.repl.global().is_none() {
                let mut retained = shard.repl.lock_retained();
                if !retained.is_recovered() {
                    let max = shard.pool.live_version_map().max_seq_no().as_i64();
                    retained.forget_through(max);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn shard_by_key(&self, key: ShardKey) -> QuorixResult<Arc<IndexShard>> {
        self.indices
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .flatten()
            .find(|shard| shard.key == key)
            .cloned()
            .ok_or_else(|| no_local_key_error(key))
    }

    /// Raises the primary term of the index; a lower term is ignored. The term is persisted
    /// with the next commit. Returns the term the index has afterwards.
    pub fn set_primary_term(&self, uuid: &IndexUuid, term: u64) -> QuorixResult<u64> {
        self.set_primary_term_of(ShardKey::whole(*uuid), term)
    }

    /// Raises the primary term of one shard unit; a lower term is ignored.
    pub fn set_primary_term_of(&self, key: ShardKey, term: u64) -> QuorixResult<u64> {
        let shard = self.shard_by_key(key)?;
        self.raise_shard_term(&shard, term)?;
        Ok(shard.repl.term())
    }

    /// Raises the term of the shard. A raise waits for the applies of replicated operations
    /// that run (they hold the operation permit shared) and keeps new ones out meanwhile, so no
    /// batch of an older term is applied after this returned.
    fn raise_shard_term(&self, shard: &IndexShard, term: u64) -> QuorixResult<()> {
        if shard.repl.term() >= term {
            return Ok(());
        }
        let Some(_alone) = shard.repl.permits.acquire_exclusive(EXCLUSIVE_WAIT) else {
            return Err(QuorixError::Timeout {
                reason: format!(
                    "the primary term of [{}] could not be raised: operations are still being applied",
                    shard.name
                ),
            });
        };
        let old_term = shard.repl.term();
        if old_term < term {
            let max_seq = shard.pool.live_version_map().max_seq_no().as_i64();
            if shard.repl.raise_term_from(old_term, term, max_seq) {
                self.persist_checkpoints(shard);
            }
        }
        Ok(())
    }

    /// Raises the next allocated sequence number of `key` to at least `min_next_seq_no` without
    /// advancing `max_seq_no` or `local_checkpoint`.
    pub fn raise_next_seq_no_of(&self, key: ShardKey, min_next_seq_no: u64) -> QuorixResult<()> {
        let shard = self.shard_by_key(key)?;
        shard
            .pool
            .live_version_map()
            .raise_next_seq_no(min_next_seq_no);
        Ok(())
    }

    /// Caps `local` at the persisted WAL floor when `index.translog.durability: async` has
    /// unpersisted operations buffered in memory.
    fn persisted_local_of(&self, shard: &IndexShard, local: i64) -> i64 {
        if let Some(p) = &self.persistence
            && let Some(floor) = p.async_wal_floor(shard.key)
        {
            return local.min(floor.saturating_sub(1));
        }
        local
    }

    fn persist_checkpoints(&self, shard: &IndexShard) {
        if let Some(p) = &self.persistence {
            // The values are written with the next commit; a failure here only delays that.
            let _ = p.on_checkpoints(
                &shard.name,
                shard.key,
                shard.repl.term(),
                shard.repl.global(),
            );
        }
    }

    /// Local checkpoint, global checkpoint, highest sequence number and primary term of the
    /// copy of `uuid`.
    pub fn checkpoints(&self, uuid: &IndexUuid) -> QuorixResult<Checkpoints> {
        self.checkpoints_of(ShardKey::whole(*uuid))
    }

    /// Local checkpoint, global checkpoint, highest sequence number and primary term of `key`.
    pub fn checkpoints_of(&self, key: ShardKey) -> QuorixResult<Checkpoints> {
        let shard = self.shard_by_key(key)?;
        let vmap = shard.pool.live_version_map();
        Ok(Checkpoints {
            local: self.persisted_local_of(&shard, vmap.local_checkpoint().as_i64()),
            global: shard.repl.global().unwrap_or(-1),
            max_seq_no: vmap.max_seq_no().as_i64(),
            primary_term: shard.repl.term(),
        })
    }

    /// Raises the global checkpoint, never above the local one. The operations up to it are
    /// no longer kept. The value is persisted with the next commit.
    pub fn set_global_checkpoint(&self, uuid: &IndexUuid, global: i64) -> QuorixResult<()> {
        self.set_global_checkpoint_of(ShardKey::whole(*uuid), global)
    }

    /// Raises the global checkpoint of `key`, never above its persisted local checkpoint.
    pub fn set_global_checkpoint_of(&self, key: ShardKey, global: i64) -> QuorixResult<()> {
        let shard = self.shard_by_key(key)?;
        let local = self.persisted_local_of(
            &shard,
            shard.pool.live_version_map().local_checkpoint().as_i64(),
        );
        let global = global.min(local);
        if let Some(raised) = shard.repl.raise_global(global) {
            shard.repl.lock_retained().forget_through(raised);
            self.persist_checkpoints(&shard);
        }
        Ok(())
    }

    /// The operations above `seq_no` that this copy keeps (all of them above the global
    /// checkpoint), in sequence order. Fails when `seq_no` is below what is still kept.
    pub fn ops_above(&self, uuid: &IndexUuid, seq_no: i64) -> QuorixResult<Vec<ReplicatedOp>> {
        self.ops_above_of(ShardKey::whole(*uuid), seq_no)
    }

    /// The operations above `seq_no` retained for `key`.
    pub fn ops_above_of(&self, key: ShardKey, seq_no: i64) -> QuorixResult<Vec<ReplicatedOp>> {
        let shard = self.shard_by_key(key)?;
        if shard.is_wal_failed() {
            return Err(shard.wal_failed_error(""));
        }
        let retained = shard.repl.lock_retained();
        retained.above(seq_no)
    }

    /// A page of [`Self::ops_above`]: at most `max_bytes` of operations (one at least), and
    /// whether more follow. Only the page is copied.
    pub fn ops_page_above(
        &self,
        uuid: &IndexUuid,
        seq_no: i64,
        max_bytes: usize,
    ) -> QuorixResult<(Vec<ReplicatedOp>, bool)> {
        self.ops_page_above_of(ShardKey::whole(*uuid), seq_no, max_bytes)
    }

    /// A page of [`Self::ops_above_of`] for `key`.
    pub fn ops_page_above_of(
        &self,
        key: ShardKey,
        seq_no: i64,
        max_bytes: usize,
    ) -> QuorixResult<(Vec<ReplicatedOp>, bool)> {
        let shard = self.shard_by_key(key)?;
        if shard.is_wal_failed() {
            return Err(shard.wal_failed_error(""));
        }
        let retained = shard.repl.lock_retained();
        retained.above_page(seq_no, max_bytes)
    }

    /// A new primary closes every hole up to its highest sequence number with a no-op of
    /// `term`, writes them to its log, and returns them for the other copies.
    pub fn fill_gaps(&self, uuid: &IndexUuid, term: u64) -> QuorixResult<Vec<ReplicatedOp>> {
        self.fill_gaps_of(ShardKey::whole(*uuid), term)
    }

    /// Closes every hole in `key` up to its highest sequence number with a no-op of `term`.
    pub fn fill_gaps_of(&self, key: ShardKey, term: u64) -> QuorixResult<Vec<ReplicatedOp>> {
        self.fill_gaps_through_of(key, term, -1)
    }

    /// Closes every hole in `key` up to `max(max_seq_no, target_max)` with no-ops of `term`
    /// written through the WAL in bounded batches, holding the exclusive operation permit for
    /// the whole call and refusing if the shard has already seen a higher primary term.
    pub fn fill_gaps_through_of(
        &self,
        key: ShardKey,
        term: u64,
        target_max: i64,
    ) -> QuorixResult<Vec<ReplicatedOp>> {
        const GAP_FILL_BATCH_SIZE: usize = 4096;
        let shard = self.shard_by_key(key)?;
        let Some(_alone) = shard.repl.permits.acquire_exclusive(EXCLUSIVE_WAIT) else {
            return Err(QuorixError::Timeout {
                reason: format!(
                    "could not acquire exclusive permit to fill gaps on [{}][{}]",
                    shard.name, shard.key.shard
                ),
            });
        };
        let known = shard.repl.term();
        if known > term {
            return Err(QuorixError::Replication {
                fault: ReplicationFault::StalePrimaryTerm { known, got: term },
                reason: format!(
                    "gap fill of term [{term}] refused on [{}][{}] because shard knows term [{known}]",
                    shard.name, shard.key.shard
                ),
            });
        }
        if known < term {
            let max_seq = shard.pool.live_version_map().max_seq_no().as_i64();
            if shard.repl.raise_term_from(known, term, max_seq) {
                self.persist_checkpoints(&shard);
            }
        }
        let term = shard.repl.term();
        let vmap = shard.pool.live_version_map();
        if target_max >= 0
            && let Ok(seq) = SeqNo::from_raw(target_max)
        {
            vmap.note_seq_no(seq);
        }
        // Limit by actual hole count (not span), writing large sets of holes in WAL batches.
        let mut all_ops = Vec::new();
        loop {
            let holes = vmap.missing_seq_nos(GAP_FILL_BATCH_SIZE);
            if holes.is_empty() {
                break;
            }
            if all_ops.len().saturating_add(holes.len()) > MAX_FILLED_HOLES {
                return Err(QuorixError::IllegalState {
                    reason: format!(
                        "more than [{MAX_FILLED_HOLES}] missing operations on [{}][{}]; recover from files instead",
                        shard.name, shard.key.shard
                    ),
                });
            }
            let ops: Vec<ReplicatedOp> = holes
                .iter()
                .map(|seq| ReplicatedOp::no_op(u64::try_from(seq.as_i64()).unwrap_or(0), term))
                .collect();
            self.append_wal_ops(&shard, term, &ops)?;
            for hole in holes {
                vmap.note_seq_no(hole);
                vmap.mark_seq_no_completed(hole);
            }
            let mut retained = shard.repl.lock_retained();
            for op in &ops {
                retained.insert(op.clone());
            }
            all_ops.extend(ops);
        }
        Ok(all_ops)
    }

    /// A write of a single document that the log did not take, on a node without a cluster: the
    /// shard is closed and opened again, as after a failed `_bulk`. In a cluster the
    /// replication of the write sees to it.
    pub(crate) fn close_log_of_failed_write(&self, shard: &IndexShard, err: &QuorixError) {
        // The record is appended before the document is buffered, so after an error that left
        // the log usable nothing has to be thrown away. A log that closed itself answers `503`.
        if self.replication_hook.get().is_some()
            || !matches!(err, QuorixError::ServiceUnavailable { .. })
        {
            return;
        }
        if shard.mark_wal_failed(err) {
            eprintln!(
                "level=error component=replication event=primary_wal_failed index={} shard={} error={err}",
                shard.name, shard.key.shard
            );
        }
        self.spawn_reopen_wal_failed(shard.key);
    }

    /// Spawns a single background reopen attempt loop for `key` after a tragic primary WAL append
    /// error. Retries with growing pauses (100 ms to 5 s); at most one loop runs per shard.
    pub fn spawn_reopen_wal_failed(&self, key: ShardKey) {
        let Some(engine) = self.self_weak.get().and_then(std::sync::Weak::upgrade) else {
            return;
        };
        {
            let mut active = self.reopening_wal.lock().unwrap_or_else(|p| p.into_inner());
            if !active.insert(key) {
                return;
            }
        }
        let spawned = std::thread::Builder::new()
            .name(format!("quorix-wal-reopen-{}", key.shard))
            .spawn(move || {
                let mut pause = Duration::from_millis(100);
                let max_pause = Duration::from_secs(5);
                loop {
                    match engine.reopen_one_wal_failed_shard(key) {
                        Ok(true) => {
                            if engine.finish_reopen_or_continue(key) {
                                break;
                            }
                            pause = Duration::from_millis(100);
                        }
                        Ok(false) => {
                            engine
                                .reopening_wal
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .remove(&key);
                            break;
                        }
                        Err(err) => {
                            if let Ok(shard) = engine.shard_by_key(key) {
                                shard.note_wal_failure(&err);
                            }
                            eprintln!(
                                "level=error component=replication event=wal_reopen_failed shard={} error={err}; retrying in {pause:?}",
                                key.shard
                            );
                            std::thread::sleep(pause);
                            pause = (pause * 2).min(max_pause);
                        }
                    }
                }
            });
        if let Err(err) = spawned {
            self.reopening_wal
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&key);
            eprintln!(
                "level=error component=replication event=wal_reopen_spawn_failed shard={} error={err}",
                key.shard
            );
        }
    }

    /// Removes `key` from `reopening_wal` under its lock only if the shard is no longer failed;
    /// returns `true` when the worker may exit, or `false` when a new WAL error arrived mid-reopen
    /// and the worker must run again.
    pub(super) fn finish_reopen_or_continue(&self, key: ShardKey) -> bool {
        let mut active = self.reopening_wal.lock().unwrap_or_else(|p| p.into_inner());
        let still_failed = self.shard_by_key(key).is_ok_and(|s| s.is_wal_failed());
        if still_failed {
            false
        } else {
            active.remove(&key);
            true
        }
    }

    /// Recovers `rec` completely outside `self.indices` (segments, WAL replay, hole completion,
    /// refresh) and swaps it into the live table in one atomic step. When `expected_old` is
    /// `Some`, the swap proceeds only if that exact instance is still registered.
    pub(super) fn replace_recovered_shard<F>(
        &self,
        rec: RecoveredIndexData,
        open_qseg: F,
        complete_holes: bool,
        expected_old: Option<&Arc<IndexShard>>,
    ) -> QuorixResult<bool>
    where
        F: Fn(&std::path::Path) -> QuorixResult<Arc<quorix_index::qseg::QsegReader>>,
    {
        let key = ShardKey::new(rec.uuid, rec.shard);
        let new_shard = self.build_restored_unit_from_storage(
            &rec.name,
            key,
            rec.segment_paths,
            rec.live_docs,
            open_qseg,
        )?;
        self.finish_shard_recovery(
            &new_shard,
            rec.committed_max_seq_no,
            rec.primary_term,
            rec.global_checkpoint,
            rec.wal_records,
            complete_holes,
        )?;
        let replaced = {
            let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
            let units = indices.entry(rec.name).or_default();
            if let Some(old) = expected_old {
                let matches = units
                    .iter()
                    .find(|existing| existing.key.shard == key.shard)
                    .is_some_and(|existing| Arc::ptr_eq(existing, old));
                if !matches {
                    None
                } else {
                    let prev = units
                        .iter()
                        .find(|existing| existing.key.shard == key.shard)
                        .cloned();
                    units.retain(|existing| existing.key.shard != key.shard);
                    units.push(new_shard);
                    units.sort_by_key(|s| s.key.shard);
                    prev
                }
            } else {
                let prev = units
                    .iter()
                    .find(|existing| existing.key.shard == key.shard)
                    .cloned();
                units.retain(|existing| existing.key.shard != key.shard);
                units.push(new_shard);
                units.sort_by_key(|s| s.key.shard);
                prev
            }
        };
        if let Some(old) = replaced {
            old.detach();
            Ok(true)
        } else {
            Ok(expected_old.is_none())
        }
    }

    pub(super) fn reopen_one_wal_failed_shard(&self, key: ShardKey) -> QuorixResult<bool> {
        let Ok(shard) = self.shard_by_key(key) else {
            return Ok(true);
        };
        if !shard.is_wal_failed() {
            return Ok(true);
        }
        let Some(persistence) = self.persistence.as_ref() else {
            return Ok(false);
        };
        // Detach, wait for in-flight refresh/merge commits and state holders, and drain all
        // in-flight WAL appends on the old instance before opening a fresh WAL handle.
        super::retire_shard(&shard);
        let Some(recovered) = persistence.reopen_shard_data(&shard.name, key) else {
            return Ok(false);
        };
        let rec = recovered?;
        let rec_name = rec.name.clone();
        let ulids: HashMap<std::path::PathBuf, quorix_common::SegmentUlid> = rec
            .segment_paths
            .iter()
            .map(|(ulid, path, _, _)| (path.clone(), *ulid))
            .collect();
        let open = |path: &std::path::Path| {
            let ulid = ulids.get(path).copied().ok_or_else(|| {
                internal(format!(
                    "segment file [{}] is not in the commit",
                    path.display()
                ))
            })?;
            persistence
                .open_segment_mmap(&rec_name, key, ulid)?
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: format!("segment file [{}] is missing", path.display()),
                    caused_by: None,
                })
        };
        let complete_holes = self.replication_hook.get().is_none();
        self.replace_recovered_shard(rec, open, complete_holes, Some(&shard))?;
        Ok(true)
    }

    // ----- primary side --------------------------------------------------------------------

    /// Asks the hook for permission to write to `shard` as primary, once per request and index.
    /// The permit stays in `batch` until the operations were replicated.
    pub(super) fn begin_primary_write(
        &self,
        batch: &mut WriteBatch,
        shard: &IndexShard,
        opts: &WriteOptions,
    ) -> QuorixResult<()> {
        self.begin_primary_write_with_clock(batch, shard, opts, &Instant::now)
    }

    pub(super) fn begin_primary_write_with_clock(
        &self,
        batch: &mut WriteBatch,
        shard: &IndexShard,
        opts: &WriteOptions,
        now: &impl Fn() -> Instant,
    ) -> QuorixResult<()> {
        let detached_err = |name: &str| QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            reason: format!(
                "this node is no longer holding [{name}] as opened (layout changed); retry"
            ),
        };
        if shard.is_wal_failed() {
            return Err(shard.wal_failed_error(" and is being replaced"));
        }
        if shard.is_detached() {
            return Err(detached_err(&shard.name));
        }
        let Some(hook) = self.replication_hook.get() else {
            return self.check_local_active_copies(batch, shard, opts);
        };
        if batch.permits.contains_key(&shard.key) {
            batch.last_key = Some(shard.key);
            return Ok(());
        }
        let req_timeout = opts.timeout.or(batch.timeout);
        let deadline = *batch.deadline.get_or_insert_with(|| {
            now() + req_timeout.unwrap_or(crate::active_shards::DEFAULT_WRITE_TIMEOUT)
        });
        let remaining = || {
            let left = deadline.saturating_duration_since(now());
            match opts.timeout {
                Some(item_limit) => left.min(item_limit),
                None => left,
            }
        };
        let permit = if batch.permits.is_empty() {
            let wait_for_active_shards = opts
                .wait_for_active_shards
                .as_deref()
                .or(batch.wait_for_active_shards.as_deref());
            hook.begin_write_shard(
                shard.key,
                &shard.name,
                wait_for_active_shards,
                Some(remaining()),
            )?
        } else {
            let try_now = {
                let wait_for_active_shards = opts
                    .wait_for_active_shards
                    .as_deref()
                    .or(batch.wait_for_active_shards.as_deref());
                hook.begin_write_shard(
                    shard.key,
                    &shard.name,
                    wait_for_active_shards,
                    Some(Duration::ZERO),
                )
            };
            match try_now {
                Ok(permit) => permit,
                Err(err) if matches!(err, QuorixError::UnavailableShards { .. }) => {
                    if remaining().is_zero() {
                        return Err(err);
                    }
                    // Finish and release the permits already held before waiting for this shard
                    // so concurrent promotion, recovery, move, or conversion drains cannot
                    // deadlock across shards.
                    self.flush_partial_batch(batch)?;
                    let wait_for_active_shards = opts
                        .wait_for_active_shards
                        .as_deref()
                        .or(batch.wait_for_active_shards.as_deref());
                    hook.begin_write_shard(
                        shard.key,
                        &shard.name,
                        wait_for_active_shards,
                        Some(remaining()),
                    )?
                }
                Err(err) => return Err(err),
            }
        };
        batch.timeout = req_timeout;
        // A layout conversion may detach unit 0 while this writer waited for its permit;
        // drop the permit before writing so nothing lands in a detached shard instance.
        if shard.is_wal_failed() {
            return Err(shard.wal_failed_error(" and is being replaced"));
        }
        if shard.is_detached() {
            return Err(detached_err(&shard.name));
        }
        // A copy that was asked by a newer primary has a higher term: this node is deposed and
        // nothing was executed yet.
        if shard.repl.term() > permit.term {
            return Err(QuorixError::Replication {
                fault: ReplicationFault::NotPrimary,
                reason: format!(
                    "this node is not the primary of [{}]: it serves term [{}] and the shard knows term [{}]",
                    shard.name,
                    permit.term,
                    shard.repl.term()
                ),
            });
        }
        self.raise_shard_term(shard, permit.term)?;
        batch.permits.insert(shard.key, permit);
        batch.last_key = Some(shard.key);
        Ok(())
    }

    /// Attempts to acquire a primary write permit for `shard` without waiting. Used by parallel
    /// multi-shard bulk waves so waiting on one shard never holds permits for sibling shards.
    pub(super) fn try_begin_primary_write_now(
        &self,
        batch: &mut WriteBatch,
        shard: &IndexShard,
    ) -> QuorixResult<()> {
        let detached_err = |name: &str| QuorixError::Replication {
            fault: ReplicationFault::NotPrimary,
            reason: format!(
                "this node is no longer holding [{name}] as opened (layout changed); retry"
            ),
        };
        if shard.is_wal_failed() {
            return Err(shard.wal_failed_error(" and is being replaced"));
        }
        if shard.is_detached() {
            return Err(detached_err(&shard.name));
        }
        let Some(hook) = self.replication_hook.get() else {
            return self.check_local_active_copies(batch, shard, &WriteOptions::default());
        };
        if batch.permits.contains_key(&shard.key) {
            batch.last_key = Some(shard.key);
            return Ok(());
        }
        let wait_for_active_shards = batch.wait_for_active_shards.as_deref();
        let permit = hook.begin_write_shard(
            shard.key,
            &shard.name,
            wait_for_active_shards,
            Some(Duration::ZERO),
        )?;
        if shard.is_wal_failed() {
            return Err(shard.wal_failed_error(" and is being replaced"));
        }
        if shard.is_detached() {
            return Err(detached_err(&shard.name));
        }
        if shard.repl.term() > permit.term {
            return Err(QuorixError::Replication {
                fault: ReplicationFault::NotPrimary,
                reason: format!(
                    "this node is not the primary of [{}]: it serves term [{}] and the shard knows term [{}]",
                    shard.name,
                    permit.term,
                    shard.repl.term()
                ),
            });
        }
        self.raise_shard_term(shard, permit.term)?;
        batch.permits.insert(shard.key, permit);
        batch.last_key = Some(shard.key);
        Ok(())
    }

    /// Flushes and replicates everything currently held in `batch`, releasing its permits while
    /// keeping `touched`, `deadline`, `flushes`, and request-wide settings intact.
    pub(super) fn flush_partial_batch(&self, batch: &mut WriteBatch) -> QuorixResult<()> {
        let part = WriteBatch {
            wal: std::mem::take(&mut batch.wal),
            wal_instances: std::mem::take(&mut batch.wal_instances),
            ops: std::mem::take(&mut batch.ops),
            permits: std::mem::take(&mut batch.permits),
            refresh: batch.refresh,
            timeout: batch.timeout,
            ..Default::default()
        };
        let flushed = self.flush_wal_batch(part)?;
        batch.flushes.push(flushed);
        Ok(())
    }

    /// `wait_for_active_shards` on a node that has no other copy: only the primary is active, so
    /// a value above one waits for the timeout of the request and then fails, as OpenSearch does
    /// when the copies stay unassigned. The answer is kept per index for the rest of the batch.
    fn check_local_active_copies(
        &self,
        batch: &mut WriteBatch,
        shard: &IndexShard,
        opts: &WriteOptions,
    ) -> QuorixResult<()> {
        if let Some(done) = batch.active_checks.get(&shard.name) {
            return done.clone();
        }
        let (replicas, setting) = {
            let meta = shard.metadata_snapshot.load();
            let extra = &meta.settings.extra;
            (
                u64::from(meta.settings.number_of_replicas),
                extra
                    .get("index.write.wait_for_active_shards")
                    .or_else(|| extra.get("write.wait_for_active_shards"))
                    .cloned(),
            )
        };
        let request = opts
            .wait_for_active_shards
            .as_deref()
            .or(batch.wait_for_active_shards.as_deref());
        let timeout = opts
            .timeout
            .or(batch.timeout)
            .unwrap_or(crate::active_shards::DEFAULT_WRITE_TIMEOUT);
        let result = crate::active_shards::wait_for_local_copies(
            &shard.name,
            request,
            setting.as_deref(),
            replicas,
            timeout,
        );
        batch
            .active_checks
            .insert(shard.name.clone(), result.clone());
        result
    }

    /// Notes an index or create operation of the primary: its WAL record when the `_bulk`
    /// group commit appends it later, and the operation for the other copies.
    pub(super) fn record_index_op(
        &self,
        batch: &mut WriteBatch,
        shard: &IndexShard,
        outcome: &WriteOutcome,
        source: &[u8],
        routing: Option<&str>,
        defer_wal: bool,
    ) {
        if self.wants_op_record(defer_wal) {
            let source = Bytes::copy_from_slice(source);
            self.record_index_op_bytes(batch, shard, outcome, &source, routing, defer_wal);
        }
    }

    /// [`Self::record_index_op`] for a source that is shared already.
    pub(super) fn record_index_op_bytes(
        &self,
        batch: &mut WriteBatch,
        shard: &IndexShard,
        outcome: &WriteOutcome,
        source: &Bytes,
        routing: Option<&str>,
        defer_wal: bool,
    ) {
        if !self.wants_op_record(defer_wal)
            || !matches!(outcome.result, WriteResult::Created | WriteResult::Updated)
        {
            return;
        }
        if defer_wal && self.persistence.is_some() && self.replication_hook.get().is_none() {
            batch.last_key = Some(shard.key);
            batch.last_wal_key = Some(shard.key);
            batch
                .wal_instances
                .entry(shard.key)
                .or_insert(shard.instance_id);
            let term = outcome.primary_term.max(1);
            let entry = batch
                .wal
                .entry(shard.key)
                .or_insert_with(|| (shard.name.clone(), term, Vec::new()));
            entry.1 = entry.1.max(term);
            entry.2.push(WalBatchEntry {
                seq_no: u64::try_from(outcome.seq_no).unwrap_or(0),
                primary_term: outcome.primary_term,
                version: outcome.version,
                kind: WalOpKind::Index,
                routing: routing.map(str::to_owned),
                doc_id: outcome.id.clone(),
                canonical_source: source.clone(),
            });
            return;
        }
        let op = ReplicatedOp {
            seq_no: u64::try_from(outcome.seq_no).unwrap_or(0),
            primary_term: outcome.primary_term,
            version: outcome.version,
            id: outcome.id.clone(),
            kind: OpKind::Index {
                source: source.clone(),
                routing: routing.map(str::to_owned),
            },
        };
        self.record_op(batch, shard, op, defer_wal);
    }

    /// Notes a delete that took a sequence number.
    pub(super) fn record_delete_op(
        &self,
        batch: &mut WriteBatch,
        shard: &IndexShard,
        outcome: &WriteOutcome,
        defer_wal: bool,
    ) {
        if !self.wants_op_record(defer_wal) {
            return;
        }
        let op = ReplicatedOp {
            seq_no: u64::try_from(outcome.seq_no).unwrap_or(0),
            primary_term: outcome.primary_term,
            version: outcome.version,
            id: outcome.id.clone(),
            kind: OpKind::Delete,
        };
        self.record_op(batch, shard, op, defer_wal);
    }

    fn wants_op_record(&self, defer_wal: bool) -> bool {
        (defer_wal && self.persistence.is_some()) || self.replication_hook.get().is_some()
    }

    fn record_op(
        &self,
        batch: &mut WriteBatch,
        shard: &IndexShard,
        op: ReplicatedOp,
        defer_wal: bool,
    ) {
        if defer_wal && self.persistence.is_some() {
            batch.last_key = Some(shard.key);
            batch.last_wal_key = Some(shard.key);
            batch
                .wal_instances
                .entry(shard.key)
                .or_insert(shard.instance_id);
            let entry = batch
                .wal
                .entry(shard.key)
                .or_insert_with(|| (shard.name.clone(), op.primary_term.max(1), Vec::new()));
            entry.1 = entry.1.max(op.primary_term.max(1));
            entry.2.push(wal_entry(&op));
        }
        if self.replication_hook.get().is_some() {
            batch.last_key = Some(shard.key);
            shard.repl.lock_retained().insert(op.clone());
            batch
                .ops
                .entry(shard.key)
                .or_insert_with(|| (shard.name.clone(), Vec::new()))
                .1
                .push(op);
        }
    }

    /// Takes the sequence numbers that failed writes consumed: they go to the WAL as no-ops
    /// and, on a replicated index, are queued for the other copies. Callers that do not hold
    /// `shard.state` should use [`Self::record_burned_seq_nos_locked`] under `shard.wal_gate.read()`
    /// and drain async WAL errors after releasing the guard.
    pub(super) fn record_burned_seq_nos(&self, shard: &IndexShard) {
        self.record_burned_seq_nos_locked(shard);
        if let Some(p) = &self.persistence {
            self.drain_async_wal_errors(p.as_ref());
        }
    }

    pub(super) fn record_burned_seq_nos_locked(&self, shard: &IndexShard) {
        let skip_wal = shard.is_detached() || shard.is_wal_failed();
        let epoch = shard.persistence_epoch();
        for seq in shard.pool.take_burned_seq_nos() {
            let op =
                ReplicatedOp::no_op(u64::try_from(seq.as_i64()).unwrap_or(0), shard.repl.term());
            if !skip_wal && let Some(p) = &self.persistence {
                // The record of the failed write may be in the log already; the no-op that
                // follows it wins at replay. Passing the shard's handle epoch refuses any write
                // after the shard was replaced or deleted.
                let _ = p.on_wal_record(&shard.name, shard.key, epoch, &wal_entry(&op).as_op());
            }
            if self.replication_hook.get().is_some() {
                shard.repl.lock_retained().insert(op.clone());
                shard.repl.lock_noops().push(op);
                self.pending_noops.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    /// Sends the collected operations of a request to the other copies, one batch per index, and
    /// releases the permits. The result of an index is its [`ShardAck`] or the error of the
    /// replication. A node without a hook returns an empty map.
    pub(crate) fn replicate_batch(&self, batch: WriteBatch) -> BatchAcks {
        self.replicate_batch_excluding(batch, &BTreeMap::new(), &BTreeMap::new())
    }

    pub(crate) fn replicate_batch_excluding(
        &self,
        batch: WriteBatch,
        wal_errors: &BTreeMap<ShardKey, QuorixError>,
        failed_instances: &BTreeMap<ShardKey, u64>,
    ) -> BatchAcks {
        let mut failed_shards = Vec::new();
        for (key, failed_instance_id) in failed_instances {
            let Some(err) = wal_errors.get(key) else {
                continue;
            };
            if let Ok(shard) = self.shard_by_key(*key)
                && shard.instance_id == *failed_instance_id
            {
                if shard.mark_wal_failed(err) {
                    eprintln!(
                        "level=error component=replication event=primary_wal_failed index={} shard={} error={err}",
                        shard.name, shard.key.shard
                    );
                }
                failed_shards.push((shard, err.clone()));
            }
        }
        let Some(hook) = self.replication_hook.get() else {
            // Standalone / single-copy node: reopen each failed shard from its durable state so
            // writes resume once the underlying disk issue clears without exposing unconfirmed ops.
            let mut acks = BatchAcks::new();
            for key in batch.ops.keys() {
                if !wal_errors.contains_key(key)
                    && let Ok(shard) = self.shard_by_key(*key)
                    && shard.is_wal_failed()
                {
                    acks.insert(*key, Err(shard.wal_failed_error(" and is reopening")));
                }
            }
            for (shard, _) in &failed_shards {
                self.spawn_reopen_wal_failed(shard.key);
            }
            return acks;
        };
        let WriteBatch {
            mut ops,
            mut permits,
            refresh,
            timeout,
            ..
        } = batch;
        for key in wal_errors.keys() {
            ops.remove(key);
            permits.remove(key);
        }
        // Any unit whose own WAL append succeeded but hit an already-failed shard must NOT be
        // silently dropped and acknowledged; record an explicit error ack for every such unit.
        let mut skipped_wal_failed: Vec<(ShardKey, QuorixError)> = Vec::new();
        let failed_err = |shard: &IndexShard| QuorixError::ServiceUnavailable {
            reason: format!(
                "shard [{}][{}] failed after a WAL append error and is being replaced",
                shard.name, shard.key.shard
            ),
        };
        let mut seen_failed = std::collections::BTreeSet::new();
        ops.retain(|key, _| {
            if let Ok(shard) = self.shard_by_key(*key)
                && shard.is_wal_failed()
            {
                if seen_failed.insert(*key) {
                    skipped_wal_failed.push((*key, failed_err(&shard)));
                }
                return false;
            }
            true
        });
        permits.retain(|key, _| {
            if let Ok(shard) = self.shard_by_key(*key)
                && shard.is_wal_failed()
            {
                if seen_failed.insert(*key) {
                    skipped_wal_failed.push((*key, failed_err(&shard)));
                }
                return false;
            }
            true
        });
        for (shard, err) in &failed_shards {
            hook.fail_primary_shard(shard.key, &shard.name, err);
        }
        if self.pending_noops.load(Ordering::Acquire) > 0 {
            let shards: Vec<Arc<IndexShard>> = self
                .indices
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .values()
                .flatten()
                .cloned()
                .collect();
            for shard in shards {
                if wal_errors.contains_key(&shard.key) || shard.is_wal_failed() {
                    continue;
                }
                if shard.repl.lock_noops().is_empty() {
                    continue;
                }
                let took_permit = if let std::collections::btree_map::Entry::Vacant(entry) =
                    permits.entry(shard.key)
                {
                    match hook.begin_write_shard(shard.key, &shard.name, None, Some(Duration::ZERO))
                    {
                        Ok(permit) => {
                            entry.insert(permit);
                            true
                        }
                        Err(QuorixError::Replication {
                            fault: ReplicationFault::NotPrimary,
                            ..
                        }) => {
                            let dropped = std::mem::take(&mut *shard.repl.lock_noops());
                            if !dropped.is_empty() {
                                self.pending_noops
                                    .fetch_sub(dropped.len(), Ordering::AcqRel);
                            }
                            continue;
                        }
                        // Leave no-ops queued while this shard is promoting, blocked, or suspended;
                        // a later batch will flush them under a live write guard.
                        Err(_) => continue,
                    }
                } else {
                    false
                };
                let noops = std::mem::take(&mut *shard.repl.lock_noops());
                if noops.is_empty() {
                    if took_permit {
                        permits.remove(&shard.key);
                    }
                    continue;
                }
                self.pending_noops.fetch_sub(noops.len(), Ordering::AcqRel);
                ops.entry(shard.key)
                    .or_insert_with(|| (shard.name.clone(), Vec::new()))
                    .1
                    .extend(noops);
            }
        }
        // A write that made no operation (a delete of a missing document, a conflict) answered
        // from this node's own view. The copies still get to refuse it: one that knows a newer
        // primary term shows that this node is deposed. Units whose WAL append failed were
        // removed above so unpersisted ops are never replicated.
        let mut fences = std::collections::BTreeSet::<ShardKey>::new();
        for &key in permits.keys() {
            if !ops.get(&key).is_some_and(|(_, list)| !list.is_empty())
                && let Ok(shard) = self.shard_by_key(key)
            {
                ops.insert(key, (shard.name.clone(), Vec::new()));
                fences.insert(key);
            }
        }
        let mut pending_batches: Vec<(OpBatch, Option<WritePermit>)> =
            Vec::with_capacity(ops.len());
        for (key, (index, mut list)) in ops {
            if list.is_empty() && !fences.contains(&key) {
                continue;
            }
            list.sort_by_key(|op| op.seq_no);
            let primary_term = list.iter().map(|op| op.primary_term).max().unwrap_or(1);
            pending_batches.push((
                OpBatch {
                    index,
                    key,
                    primary_term,
                    ops: list,
                    refresh,
                    timeout,
                },
                permits.remove(&key),
            ));
        }
        let mut acks = if pending_batches.len() <= 1 {
            let mut acks = BatchAcks::new();
            for (batch, permit) in pending_batches {
                let key = batch.key;
                let res = hook.replicate(batch);
                drop(permit);
                acks.insert(key, res);
            }
            acks
        } else {
            hook.replicate_batches(pending_batches)
        };
        for (key, err) in skipped_wal_failed {
            acks.insert(key, Err(err));
        }
        drop(permits);
        acks
    }

    /// Completes a write that is not part of a `_bulk`: replicates its operations and gives the
    /// outcome the answer of the copies, or the error of the replication.
    pub(super) fn finish_single_write(
        &self,
        mut batch: WriteBatch,
        result: QuorixResult<WriteOutcome>,
        refresh: bool,
    ) -> QuorixResult<WriteOutcome> {
        batch.refresh |= refresh;
        let written_key = batch.last_key;
        let acks = self.replicate_batch(batch);
        let mut outcome = result?;
        let ack = written_key
            .and_then(|key| acks.get(&key))
            .or_else(|| acks.values().next());
        match ack {
            Some(Ok(ack)) => outcome.shards = ack.clone(),
            Some(Err(err)) => return Err(err.clone()),
            None => {}
        }
        Ok(outcome)
    }

    // ----- copy side ------------------------------------------------------------------------

    /// Appends `ops` to the WAL of `shard` in one batch that is durable when it returns.
    fn append_wal_ops(
        &self,
        shard: &IndexShard,
        term: u64,
        ops: &[ReplicatedOp],
    ) -> QuorixResult<()> {
        let Some(p) = &self.persistence else {
            return Ok(());
        };
        if ops.is_empty() {
            return Ok(());
        }
        let records: Vec<WalBatchEntry> = ops.iter().map(wal_entry).collect();
        let epoch = shard.persistence_epoch();
        if shard.translog_async.load(Ordering::Relaxed) {
            p.on_wal_records_batch_async(&shard.name, shard.key, epoch, term, records)
        } else {
            p.on_wal_records_batch(&shard.name, shard.key, epoch, term, records)
        }
    }

    /// Applies operations of the primary to the copy of `uuid`.
    ///
    /// A term below the one the copy knows is refused; a higher one is taken over. The batch is
    /// appended to the WAL (durable according to `index.translog.durability`) and then applied
    /// with exactly the sequence number, term and version it carries. An operation that is not
    /// above the sequence number stored for its id changes nothing but completes its number, so
    /// the same batch twice, or batches in another order, give the same result. A field that the
    /// mapping of the copy lacks fails the call before anything is written; the caller waits for
    /// the cluster state and repeats.
    ///
    /// A copy that is being recovered only keeps the operations (see
    /// [`crate::RecoveryTarget::buffer_ops`]) and answers with checkpoints of `-1`.
    pub fn apply_replicated_ops(
        &self,
        uuid: &IndexUuid,
        primary_term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
    ) -> QuorixResult<ReplicaCheckpoints> {
        self.apply_replicated_ops_of(ShardKey::whole(*uuid), primary_term, ops, refresh)
    }

    /// Applies operations of the primary to the shard unit `key`.
    pub fn apply_replicated_ops_of(
        &self,
        key: ShardKey,
        primary_term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
    ) -> QuorixResult<ReplicaCheckpoints> {
        self.apply_replicated_ops_with_mode(key, primary_term, ops, refresh, false)
    }

    /// Applies operations of the primary to the shard unit `key`; `resync` marks promotion resend
    /// and gap-fill traffic so the reused-sequence-number guard exempts it.
    pub fn apply_replicated_ops_with_mode(
        &self,
        key: ShardKey,
        primary_term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
        resync: bool,
    ) -> QuorixResult<ReplicaCheckpoints> {
        match self.buffer_if_recovering(key, primary_term, ops) {
            Ok(answer) => answer,
            Err(ops) => self.apply_replicated_now_of(key, primary_term, ops, refresh, resync),
        }
    }

    pub(super) fn apply_replicated_now_of(
        &self,
        key: ShardKey,
        primary_term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
        resync: bool,
    ) -> QuorixResult<ReplicaCheckpoints> {
        let shard = self.shard_by_key(key)?;
        let term = ops
            .iter()
            .map(|op| op.primary_term)
            .max()
            .unwrap_or(0)
            .max(primary_term);
        // A newer term is taken over before the permit is taken: the raise waits for the applies
        // that run, and the check below then sees every later raise.
        self.raise_shard_term(&shard, term)?;
        // The check of the term and the apply are one step under the shared permit.
        let _permit = shard.repl.permits.acquire_shared();
        let known = shard.repl.term();
        if primary_term < known {
            return Err(QuorixError::Replication {
                fault: ReplicationFault::StalePrimaryTerm {
                    known,
                    got: primary_term,
                },
                reason: format!(
                    "operations of primary term [{primary_term}] reached a copy that knows term [{known}]"
                ),
            });
        }
        // O(1) guard against sequence-number reuse across primary terms: a normal write from a
        // newer term at or below the highest sequence number seen in the previous term cannot be
        // an already-applied copy of the same operation and must fail this copy so it recovers.
        if !resync {
            let (prev_term, prev_term_max_seq) = shard.repl.prev_term_boundary();
            if prev_term > 0 && prev_term_max_seq >= 0 {
                for op in &ops {
                    if matches!(op.kind, OpKind::NoOp) {
                        continue;
                    }
                    if op.primary_term > prev_term
                        && i64::try_from(op.seq_no).is_ok_and(|seq| seq <= prev_term_max_seq)
                    {
                        eprintln!(
                            "level=error component=replication event=reused_seq_no index={} shard={} seq_no={} old_term={prev_term} new_term={} prev_term_max_seq={prev_term_max_seq}",
                            shard.name, shard.key.shard, op.seq_no, op.primary_term
                        );
                        return Err(QuorixError::IllegalState {
                            reason: format!(
                                "sequence number [{}] on [{}][{}] was reused in term [{}] (previous term [{}] reached [{}])",
                                op.seq_no,
                                shard.name,
                                shard.key.shard,
                                op.primary_term,
                                prev_term,
                                prev_term_max_seq
                            ),
                        });
                    }
                }
            }
        }
        let vmap = shard.pool.live_version_map();

        // What is complete here is not applied again; the rest runs in sequence order.
        let done_through = vmap.local_checkpoint().as_i64();
        let mut ops: Vec<ReplicatedOp> = ops
            .into_iter()
            .filter(|op| i64::try_from(op.seq_no).is_ok_and(|seq| seq > done_through))
            .collect();
        ops.sort_by_key(|op| op.seq_no);
        ops.dedup_by_key(|op| op.seq_no);

        if !ops.is_empty() {
            let (items, sequential) = self.prepare_replica_items(&shard, ops)?;
            let wal_ops: Vec<ReplicatedOp> = items.iter().map(|item| item.op.clone()).collect();
            let _wal_guard = shard.wal_gate.read().unwrap_or_else(|e| e.into_inner());
            if shard.is_detached() || shard.is_wal_failed() {
                return Err(QuorixError::ServiceUnavailable {
                    reason: format!(
                        "shard [{}][{}] was detached or failed before replicated WAL append",
                        shard.name, shard.key.shard
                    ),
                });
            }
            if let Err(err) = self.append_wal_ops(&shard, term, &wal_ops) {
                drop(_wal_guard);
                if let Some(p) = &self.persistence {
                    self.drain_async_wal_errors(p.as_ref());
                }
                return Err(err);
            }
            // The operations are in the log now, so a restart applies them even when this call
            // fails halfway; a copy that is promoted later must hand them out in either case.
            if self.replication_hook.get().is_some() {
                let mut retained = shard.repl.lock_retained();
                for op in wal_ops {
                    retained.insert(op);
                }
            }
            if sequential {
                self.apply_items_in_order(&shard, items)?;
            } else {
                self.apply_replica_items(&shard, items)?;
            }
            drop(_wal_guard);
            if let Some(p) = &self.persistence {
                self.drain_async_wal_errors(p.as_ref());
            }
        }
        if refresh {
            let needs_compaction = {
                let refresh_guard = shard.lock_refresh();
                let mut state = Self::lock(&shard);
                Self::refresh_locked(
                    &shard,
                    &refresh_guard,
                    &mut state,
                    self.persistence.as_deref(),
                )?;
                Self::background_merge_wanted(&state)
            };
            if needs_compaction {
                self.maybe_spawn_background_compaction(&shard);
            }
        }
        Ok(ReplicaCheckpoints {
            local_checkpoint: self.persisted_local_of(&shard, vmap.local_checkpoint().as_i64()),
            max_seq_no: vmap.max_seq_no().as_i64(),
        })
    }

    /// Prepares the documents of `ops` against the mapping of the copy. Nothing is written. The
    /// flag tells that the index needs [`Self::apply_items_in_order`].
    fn prepare_replica_items(
        &self,
        shard: &Arc<IndexShard>,
        ops: Vec<ReplicatedOp>,
    ) -> QuorixResult<(Vec<ReplicaItem>, bool)> {
        if ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Index {
                    routing: Some(_),
                    ..
                }
            )
        }) {
            // The routing of a document is kept in a hidden field, as on the primary.
            shard
                .registry
                .write()
                .unwrap_or_else(|p| p.into_inner())
                .get_or_assign(crate::join_field::ROUTING_FIELD);
        }
        let (mapping, settings, registry) = {
            let mut state = Self::lock(shard);
            let cluster = self.store.current_state();
            if cluster
                .index_by_uuid(&shard.uuid)
                .is_some_and(|current| !Arc::ptr_eq(&state.metadata, current))
            {
                self.sync_metadata(shard, &mut state)?;
            }
            let registry = shard
                .registry
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            (
                shard.unscoped_mapping.load_full(),
                state.metadata.settings.clone(),
                registry,
            )
        };
        let sequential = mapping_has_join_or_nested_fields(&mapping);
        let completion_analyzers =
            mapping_has_completion_fields(&mapping).then(|| self.analyzers_for_index(&shard.name));
        let engine = MappingEngine::new().with_validate_percolator(false);
        let mut scratch = MappingScratch::new();
        let mut items = Vec::with_capacity(ops.len());
        for op in ops {
            let (prepared, companion_terms) = match &op.kind {
                OpKind::Index { source, .. } if !sequential => {
                    let prepared = engine
                        .prepare_document_with_scratch_and_settings(
                            &shard.name,
                            &mapping,
                            &settings,
                            0,
                            source,
                            &mut scratch,
                        )
                        .map_err(normalize_mapping_limit_error)?;
                    if prepared.discovered_delta.is_some()
                        || resolve_dwpt_fields_snapshot(&registry, &prepared).is_none()
                    {
                        return Err(mapping_missing_error(&shard.name));
                    }
                    let mut companion_terms = Vec::new();
                    if let Some(analyzers) = completion_analyzers.as_deref() {
                        for (name, val) in
                            build_completion_companion_terms(&prepared, &mapping, analyzers)?
                        {
                            let fid = registry
                                .get(&name)
                                .ok_or_else(|| mapping_missing_error(&shard.name))?;
                            companion_terms.push((fid, name, val));
                        }
                    }
                    (Some(prepared.into_owned()), companion_terms)
                }
                _ => (None, Vec::new()),
            };
            items.push(ReplicaItem {
                op,
                prepared,
                companion_terms,
            });
        }
        Ok((items, sequential))
    }

    /// Applies the operations of an index with nested or join fields one by one under the shard
    /// lock: such documents need the sequential write path.
    fn apply_items_in_order(
        &self,
        shard: &Arc<IndexShard>,
        items: Vec<ReplicaItem>,
    ) -> QuorixResult<()> {
        let vmap = shard.pool.live_version_map();
        for item in items {
            let op = item.op;
            let seq_no = seq_of(op.seq_no)?;
            let term = op.primary_term.max(1);
            let stamp = ReplicatedStamp {
                seq_no,
                version: (op.version > 0).then_some(op.version),
            };
            match &op.kind {
                OpKind::Index { source, routing } => {
                    let mut guard = Self::lock(shard);
                    self.write_locked_inner(
                        shard,
                        &mut guard,
                        Some(&op.id),
                        source,
                        routing.as_deref(),
                        false,
                        ConcurrencyCheck::None,
                        WriteMode::Replicated {
                            stamp,
                            term,
                            replica: true,
                        },
                    )?;
                }
                OpKind::Delete => {
                    let applied = shard.pool.apply_replicated_delete(
                        &op.id,
                        PrimaryTerm::new(term),
                        stamp,
                        0,
                        None,
                    )?;
                    if applied.is_some() {
                        let mut state = Self::lock(shard);
                        forget_pending(&mut state, &vmap, &op.id, op.seq_no);
                        shard.has_unrefreshed_writes.store(true, Ordering::Release);
                        shard.delete_total.fetch_add(1, Ordering::Relaxed);
                    }
                }
                OpKind::NoOp => {
                    vmap.note_seq_no(seq_no);
                    vmap.mark_seq_no_completed(seq_no);
                }
            }
        }
        Ok(())
    }

    /// Applies prepared operations: big batches on the write pool, the rest here, then one
    /// short lock for the real-time `_source` bookkeeping.
    fn apply_replica_items(
        &self,
        shard: &Arc<IndexShard>,
        mut items: Vec<ReplicaItem>,
    ) -> QuorixResult<()> {
        let registry = Arc::new(
            shard
                .registry
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
        );
        let mut chunks: Vec<Vec<ReplicaItem>> = Vec::new();
        while items.len() > REPLICA_CHUNK_OPS {
            let rest = items.split_off(REPLICA_CHUNK_OPS);
            chunks.push(std::mem::replace(&mut items, rest));
        }
        chunks.push(items);

        enum Part {
            Pooled(quorix_common::TaskHandle<QuorixResult<Vec<Applied>>>),
            Ready(QuorixResult<Vec<Applied>>),
        }
        let pool = self.pools.pool(PoolKind::Write);
        let last = chunks.len() - 1;
        let mut parts = Vec::with_capacity(chunks.len());
        let mut own = Vec::new();
        for (position, chunk) in chunks.into_iter().enumerate() {
            if position == last {
                own.push(chunk);
                continue;
            }
            let worker_shard = Arc::clone(shard);
            let worker_registry = Arc::clone(&registry);
            let handed = std::sync::Arc::new(Mutex::new(Some(chunk)));
            let task = Arc::clone(&handed);
            match pool.try_execute(move || {
                let chunk = task
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .take()
                    .unwrap_or_default();
                apply_replica_chunk(&worker_shard, &worker_registry, chunk)
            }) {
                Ok(handle) => parts.push(Part::Pooled(handle)),
                Err(_) => {
                    // The pool is full: this thread takes the chunk.
                    let chunk = handed
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .take()
                        .unwrap_or_default();
                    own.push(chunk);
                }
            }
        }
        for chunk in own {
            parts.push(Part::Ready(apply_replica_chunk(shard, &registry, chunk)));
        }
        let mut applied: Vec<Applied> = Vec::new();
        let mut failure: Option<QuorixError> = None;
        for part in parts {
            let result = match part {
                Part::Ready(result) => result,
                Part::Pooled(handle) => handle
                    .wait()
                    .unwrap_or_else(|_| Err(internal("replica apply worker panicked"))),
            };
            match result {
                Ok(done) => applied.extend(done),
                Err(err) => failure = Some(failure.unwrap_or(err)),
            }
        }
        self.settle_applied(shard, &applied);
        failure.map_or(Ok(()), Err)
    }

    /// Updates the real-time `_source` of documents that the applied operations changed.
    pub(super) fn settle_applied(&self, shard: &Arc<IndexShard>, applied: &[Applied]) {
        let flushed = applied.iter().any(|a| a.flushed);
        let vmap = shard.pool.live_version_map();
        let mut sorted: Vec<&Applied> = applied.iter().filter(|a| !a.stale).collect();
        sorted.sort_by_key(|a| a.seq_no);
        if !flushed && sorted.is_empty() {
            return;
        }
        let needs_compaction = {
            let mut state = Self::lock(shard);
            let mut indexed = 0u64;
            let mut deleted = 0u64;
            for done in sorted {
                if done.is_delete {
                    deleted += 1;
                    forget_pending(&mut state, &vmap, &done.id, done.seq_no);
                } else {
                    indexed += 1;
                    let current = i64::try_from(done.seq_no)
                        .ok()
                        .and_then(|s| SeqNo::from_raw(s).ok())
                        .is_some_and(|s| vmap.is_unflushed_at(&done.id, s));
                    if current && let Some(source) = &done.source {
                        state.pending.insert(
                            done.id.clone(),
                            PendingDoc {
                                seq_no: i64::try_from(done.seq_no).unwrap_or(i64::MAX),
                                source: Bytes::copy_from_slice(source),
                                routing: done.routing.clone(),
                            },
                        );
                    }
                }
            }
            if indexed + deleted > 0 {
                shard.has_unrefreshed_writes.store(true, Ordering::Release);
                shard.index_total.fetch_add(indexed, Ordering::Relaxed);
                shard.delete_total.fetch_add(deleted, Ordering::Relaxed);
            }
            flushed && Self::background_merge_wanted(&state)
        };
        if needs_compaction {
            self.maybe_spawn_background_compaction(shard);
        }
    }
}

impl SingleNodeEngine {
    // ----- restart --------------------------------------------------------------------------

    /// Finishes the recovery of an index whose segments were restored: takes over the primary
    /// term and global checkpoint of the last commit, replays the operations of the WAL above
    /// the commit, and keeps the operations above the global checkpoint for the other copies.
    ///
    /// `ops` are the records of the WAL files that were kept, in the order of the log. Of
    /// several records with one sequence number the last wins (a no-op after the record of a
    /// write that failed). A record whose version is `0` comes from an older release: its
    /// version is recomputed. With `complete_holes` the holes that remain (numbers taken and
    /// never logged before a crash) count as completed; only a node that has no other copy may
    /// ask for it, because on a copy a hole is an operation that has not arrived yet.
    pub fn finish_recovery(
        &self,
        index: &str,
        committed_max_seq_no: i64,
        primary_term: u64,
        global_checkpoint: Option<i64>,
        ops: Vec<ReplicatedOp>,
        complete_holes: bool,
    ) -> QuorixResult<()> {
        self.finish_unit_recovery(
            index,
            0,
            committed_max_seq_no,
            primary_term,
            global_checkpoint,
            ops,
            complete_holes,
        )
    }

    /// Finishes the recovery of one physical shard unit whose segments were restored.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_unit_recovery(
        &self,
        index: &str,
        unit: u32,
        committed_max_seq_no: i64,
        primary_term: u64,
        global_checkpoint: Option<i64>,
        ops: Vec<ReplicatedOp>,
        complete_holes: bool,
    ) -> QuorixResult<()> {
        let shard = self.shard_unit(index, unit)?;
        self.finish_shard_recovery(
            &shard,
            committed_max_seq_no,
            primary_term,
            global_checkpoint,
            ops,
            complete_holes,
        )
    }

    pub(super) fn finish_shard_recovery(
        &self,
        shard: &Arc<IndexShard>,
        committed_max_seq_no: i64,
        primary_term: u64,
        global_checkpoint: Option<i64>,
        ops: Vec<ReplicatedOp>,
        complete_holes: bool,
    ) -> QuorixResult<()> {
        let vmap = shard.pool.live_version_map();
        shard.repl.raise_term(primary_term.max(1));
        let mut by_seq: BTreeMap<u64, ReplicatedOp> = BTreeMap::new();
        for op in ops {
            shard.repl.raise_term(op.primary_term);
            by_seq.insert(op.seq_no, op);
        }
        vmap.advance_seq_no(
            u64::try_from(committed_max_seq_no.saturating_add(1).max(0)).unwrap_or(0),
        );
        {
            let mut retained = shard.repl.lock_retained();
            let top = by_seq
                .keys()
                .next_back()
                .map_or(committed_max_seq_no, |seq| {
                    i64::try_from(*seq)
                        .unwrap_or(i64::MAX)
                        .max(committed_max_seq_no)
                });
            match global_checkpoint {
                Some(global) => {
                    shard.repl.raise_global(global);
                    // A commit may hold an operation whose record never reached the log: the node
                    // died between the two, or the log is written with a delay. It cannot be
                    // handed out again, so a copy that lacks it has to recover from files.
                    let not_logged = (global.saturating_add(1)..=committed_max_seq_no)
                        .rev()
                        .find(|seq| u64::try_from(*seq).is_ok_and(|s| !by_seq.contains_key(&s)));
                    retained.forget_through(not_logged.unwrap_or(global));
                    for op in by_seq.values() {
                        if i64::try_from(op.seq_no).is_ok_and(|seq| seq > global) {
                            retained.insert(op.clone());
                        }
                    }
                }
                None if !self.cluster().is_clustered() => {
                    // Nobody asks a standalone node for operations, so keep nothing from recovery.
                    retained.forget_through(top);
                }
                None => {
                    // Treat an unset global checkpoint like -1 for retention (without raising the
                    // global checkpoint itself), bounded by the node-wide untracked budget so
                    // promotion can compare real operations and terms instead of dropping an equal
                    // replica. Shards that do not fit forget through `top` and recover from files.
                    let not_logged = (0..=committed_max_seq_no)
                        .rev()
                        .find(|seq| u64::try_from(*seq).is_ok_and(|s| !by_seq.contains_key(&s)));
                    let floor = not_logged.unwrap_or(-1);
                    let keep: Vec<&ReplicatedOp> = by_seq
                        .values()
                        .filter(|op| i64::try_from(op.seq_no).is_ok_and(|seq| seq > floor))
                        .collect();
                    if retained.reserve_untracked(&self.untracked_retained_budget, &keep, top) {
                        retained.forget_through(floor);
                        for op in keep {
                            retained.insert(op.clone());
                        }
                    } else {
                        retained.forget_through(top);
                    }
                }
            }
            retained.mark_recovered();
        }
        // A shard that recovers may already be refreshed and merged, and the replay queues
        // deletes of segments. Held to the end: a merge that published meanwhile would retire a
        // segment whose deletes are still queued, and the documents would be back.
        let refresh_guard = shard.lock_refresh();
        let mut pending_dels: BTreeMap<SegmentUlid, (Vec<u32>, i64, i64)> = BTreeMap::new();
        for op in by_seq.into_values() {
            if i64::try_from(op.seq_no).is_ok_and(|seq| seq > committed_max_seq_no) {
                self.replay_op(shard, &refresh_guard, &op, &mut pending_dels)?;
            }
        }
        #[cfg(test)]
        {
            let pause = shard
                .replay_pause
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .take();
            if let Some(pause) = pause {
                pause();
            }
        }
        if !pending_dels.is_empty() {
            let mut guard = Self::lock(shard);
            Self::apply_recovered_segment_deletes(shard, &refresh_guard, &mut guard, pending_dels)?;
        }
        if complete_holes {
            vmap.complete_holes();
        }
        // Publish replayed deletes, updates, and new documents once at the end of recovery so
        // the first search after startup sees every acknowledged operation, matching OpenSearch.
        if shard.has_unrefreshed_writes.load(Ordering::Acquire)
            || vmap.tombstone_count() > 0
            || shard.pool.has_unflushed_documents()
        {
            let mut guard = Self::lock(shard);
            Self::refresh_locked(
                shard,
                &refresh_guard,
                &mut guard,
                self.persistence.as_deref(),
            )?;
        }
        Ok(())
    }

    /// Replays one operation of the WAL into a restored shard without logging it again.
    fn replay_op(
        &self,
        shard: &Arc<IndexShard>,
        refresh_guard: &RefreshGuard<'_>,
        op: &ReplicatedOp,
        pending_dels: &mut BTreeMap<SegmentUlid, (Vec<u32>, i64, i64)>,
    ) -> QuorixResult<()> {
        let vmap = shard.pool.live_version_map();
        let seq_no = seq_of(op.seq_no)?;
        if matches!(op.kind, OpKind::NoOp) {
            vmap.note_seq_no(seq_no);
            vmap.mark_seq_no_completed(seq_no);
            return Ok(());
        }
        let term = op.primary_term.max(1);
        let stamp = ReplicatedStamp {
            seq_no,
            version: (op.version > 0).then_some(op.version),
        };
        let mut guard = Self::lock(shard);
        let entries = Self::live_recovered_segment_entries(&guard, &op.id);
        let best_idx = entries
            .iter()
            .enumerate()
            .max_by_key(|(_, (_, _, version, seq))| (*seq, *version))
            .map(|(idx, _)| idx);
        let seg_entry = best_idx.map(|idx| entries[idx]);
        // A commit can include a newer segment without an older segment's withheld `.del` file;
        // tombstone every older live copy even when the replayed op is already in the newest one.
        if let Some(best_idx) = best_idx
            && entries.len() > 1
        {
            let del_seq = entries[best_idx].3.max(seq_no.as_i64());
            for (idx, &(ulid, doc_id, _, _)) in entries.iter().enumerate() {
                if idx == best_idx {
                    continue;
                }
                let slot = pending_dels
                    .entry(ulid)
                    .or_insert_with(|| (Vec::new(), i64::MAX, i64::MIN));
                slot.0.push(doc_id);
                slot.1 = slot.1.min(del_seq);
                slot.2 = slot.2.max(del_seq);
            }
        }
        let in_segment = seg_entry.is_some_and(|(_, _, _, seg_seq)| seg_seq >= seq_no.as_i64());
        match &op.kind {
            OpKind::NoOp => unreachable!(),
            _ if in_segment => {
                vmap.note_seq_no(seq_no);
                vmap.mark_seq_no_completed(seq_no);
            }
            OpKind::Delete => {
                let previous_version = vmap
                    .get_or_published(&op.id)
                    .map_or(0, |entry| entry.version)
                    .max(seg_entry.map_or(0, |(_, _, version, _)| version));
                let segment_location = seg_entry.map(|(ulid, doc_id, _, _)| (ulid, doc_id));
                let applied = shard.pool.apply_replicated_delete(
                    &op.id,
                    PrimaryTerm::new(term),
                    stamp,
                    previous_version,
                    segment_location,
                )?;
                if applied.is_some() {
                    guard.pending.remove(&op.id);
                    shard.has_unrefreshed_writes.store(true, Ordering::Release);
                    shard.delete_total.fetch_add(1, Ordering::Relaxed);
                }
            }
            OpKind::Index { source, routing } => {
                // Flush queued older-copy tombstones before indexing the replacement so readers
                // never expose both copies.
                if !pending_dels.is_empty() {
                    Self::apply_recovered_segment_deletes(
                        shard,
                        refresh_guard,
                        &mut guard,
                        std::mem::take(pending_dels),
                    )?;
                }
                self.write_locked_inner(
                    shard,
                    &mut guard,
                    Some(&op.id),
                    source,
                    routing.as_deref(),
                    false,
                    ConcurrencyCheck::None,
                    WriteMode::Replicated {
                        stamp,
                        term,
                        replica: false,
                    },
                )?;
            }
        }
        Ok(())
    }
}

/// The WAL record of an operation.
pub(super) fn wal_entry(op: &ReplicatedOp) -> WalBatchEntry {
    let (kind, routing, source) = match &op.kind {
        OpKind::Index { source, routing } => (WalOpKind::Index, routing.clone(), source.clone()),
        OpKind::Delete => (WalOpKind::Delete, None, Bytes::new()),
        OpKind::NoOp => (WalOpKind::NoOp, None, Bytes::new()),
    };
    WalBatchEntry {
        seq_no: op.seq_no,
        primary_term: op.primary_term,
        version: op.version,
        kind,
        routing,
        doc_id: op.id.clone(),
        canonical_source: source,
    }
}

/// Drops the real-time `_source` of a document that the operation `seq_no` deleted. Batches run at
/// the same time and settle in any order: a newer write of the document keeps its source.
fn forget_pending(state: &mut ShardState, vmap: &LiveVersionMap, id: &str, seq_no: u64) {
    if !vmap.has_newer_live_write(id, seq_no) {
        state.pending.remove(id);
    }
}

/// Applies one chunk of a replicated batch on a pool thread or the calling thread.
fn apply_replica_chunk(
    shard: &IndexShard,
    registry: &FieldIdRegistry,
    items: Vec<ReplicaItem>,
) -> QuorixResult<Vec<Applied>> {
    let _write = shard.pool.begin_write();
    let vmap = shard.pool.live_version_map();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let ReplicaItem {
            op,
            prepared,
            companion_terms,
        } = item;
        let seq_no = seq_of(op.seq_no)?;
        let term = PrimaryTerm::new(op.primary_term.max(1));
        let stamp = ReplicatedStamp {
            seq_no,
            version: (op.version > 0).then_some(op.version),
        };
        match &op.kind {
            OpKind::Index { source, routing } => {
                let prepared = prepared.ok_or_else(|| mapping_missing_error(&shard.name))?;
                let mut fields = resolve_dwpt_fields_snapshot(registry, &prepared)
                    .ok_or_else(|| mapping_missing_error(&shard.name))?;
                for (fid, name, val) in &companion_terms {
                    fields.push((*fid, name.as_str(), DwptFieldValue::Keyword(val.as_str())));
                }
                if let Some(routing) = routing.as_deref() {
                    let fid = registry
                        .get(crate::join_field::ROUTING_FIELD)
                        .ok_or_else(|| mapping_missing_error(&shard.name))?;
                    fields.push((
                        fid,
                        crate::join_field::ROUTING_FIELD,
                        DwptFieldValue::Keyword(routing),
                    ));
                }
                let doc = DwptDocument {
                    id: DocumentId::user_provided(&op.id)?,
                    op_type: DocOpType::Index,
                    concurrency: ConcurrencyCheck::None,
                    primary_term: term,
                    fields: &fields,
                    raw_source: source,
                };
                let res = shard.pool.apply_replicated_document(&doc, stamp)?;
                out.push(Applied {
                    seq_no: op.seq_no,
                    id: op.id.clone(),
                    is_delete: false,
                    stale: res.stale,
                    flushed: res.auto_flushed_bytes > 0,
                    source: Some(source.clone()),
                    routing: routing.clone(),
                });
            }
            OpKind::Delete => {
                let res = shard
                    .pool
                    .apply_replicated_delete(&op.id, term, stamp, 0, None)?;
                out.push(Applied {
                    seq_no: op.seq_no,
                    id: op.id,
                    is_delete: true,
                    stale: res.is_none(),
                    flushed: false,
                    source: None,
                    routing: None,
                });
            }
            OpKind::NoOp => {
                vmap.note_seq_no(seq_no);
                vmap.mark_seq_no_completed(seq_no);
                out.push(Applied {
                    seq_no: op.seq_no,
                    id: String::new(),
                    is_delete: false,
                    stale: true,
                    flushed: false,
                    source: None,
                    routing: None,
                });
            }
        }
    }
    Ok(out)
}
