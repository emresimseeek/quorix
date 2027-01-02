//! The engine side of the recovery of a whole index copy: serving the files of a commit, and
//! replacing a copy by received files while the operations that arrive meanwhile are kept.

use super::*;
use crate::recovery::{
    MAX_RECOVERY_BUFFER_BYTES, RecoverySource, RecoveryTarget, buffer_full_error,
};
use crate::replication::ReplicaCheckpoints;
use quorix_common::ReplicationFault;

/// How far a [`RecoveryTarget`] got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RecoveryStage {
    /// Files are being received.
    Receiving,
    /// The new directory is complete; the live one is not replaced yet.
    Sealed,
    /// The new copy is open; buffered operations are applied.
    Open,
    /// Finished.
    Done,
}

struct BufferedBatch {
    term: u64,
    ops: Vec<ReplicatedOp>,
}

/// A copy in recovery: the operations that reached it, and the copy it replaces.
pub(super) struct RecoveryEntry {
    /// The copy that is replaced, kept out of the engine (so it is not searched) until the
    /// recovery ends. Brought back when the recovery is abandoned before its files are used.
    stale: Option<Arc<IndexShard>>,
    batches: Vec<BufferedBatch>,
    bytes: usize,
    overflow: bool,
}

fn unsupported(what: &str) -> QuorixError {
    QuorixError::IllegalState {
        reason: format!("{what} needs the node to keep its indices on disk"),
    }
}

impl SingleNodeEngine {
    // ----- source ---------------------------------------------------------------------------

    /// Refreshes and commits the copy of `uuid` and pins the files of that commit against merge
    /// and deletion until the returned value is dropped.
    pub fn open_recovery_source(&self, uuid: &IndexUuid) -> QuorixResult<RecoverySource> {
        self.open_recovery_source_of(ShardKey::whole(*uuid))
    }

    /// Refreshes and commits shard unit `key` and pins its files against merge and deletion.
    pub fn open_recovery_source_of(&self, key: ShardKey) -> QuorixResult<RecoverySource> {
        let shard = self.shard_by_key(key)?;
        let persistence = self
            .persistence
            .as_ref()
            .ok_or_else(|| unsupported("serving a recovery"))?;
        // The commit is written even when no segment changed: a delete of a missing document
        // takes a sequence number too, and the commit has to say that it is covered.
        // A closed index refuses a flush from outside, but its copies must be recoverable.
        {
            let refresh_guard = shard.lock_refresh();
            let mut state = Self::lock(&shard);
            state.commit_pending = true;
            Self::refresh_locked_with(
                &shard,
                &refresh_guard,
                &mut state,
                self.persistence.as_deref(),
                true,
            )?;
        }
        shard.flush_total.fetch_add(1, Ordering::Relaxed);
        let pin = persistence.pin_commit(&shard.name, shard.key)?;
        let vmap = shard.pool.live_version_map();
        Ok(RecoverySource::new(
            pin,
            vmap.max_seq_no().as_i64(),
            vmap.local_checkpoint().as_i64(),
            shard.repl.term(),
        ))
    }

    /// Whether the copy of `uuid` (unit 0) is being recovered here: operations for it are only kept.
    #[must_use]
    pub fn is_recovering(&self, uuid: &IndexUuid) -> bool {
        self.is_recovering_shard(ShardKey::whole(*uuid))
    }

    /// Whether shard unit `key` is being recovered here.
    #[must_use]
    pub fn is_recovering_shard(&self, key: ShardKey) -> bool {
        self.recoveries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains_key(&key)
    }

    /// The circuit breakers of the node, for callers that hold memory on behalf of requests
    /// that come from other nodes.
    #[must_use]
    pub fn shared_breakers(&self) -> quorix_common::CircuitBreakerRegistry {
        self.breaker_registry()
    }

    // ----- target ---------------------------------------------------------------------------

    /// Starts the recovery of the copy of `metadata`. The copy that exists now (if any) is no
    /// longer searched or written; its files that are still valid need not be transferred.
    pub fn recovery_target(
        self: &Arc<Self>,
        metadata: &IndexMetadata,
    ) -> QuorixResult<RecoveryTarget> {
        self.recovery_target_of(metadata, 0)
    }

    /// Starts the recovery of shard unit `shard` of `metadata`. Only that unit is removed while
    /// files are received; sibling units on this node remain live.
    pub fn recovery_target_of(
        self: &Arc<Self>,
        metadata: &IndexMetadata,
        shard: u32,
    ) -> QuorixResult<RecoveryTarget> {
        let persistence = self
            .persistence
            .as_ref()
            .ok_or_else(|| unsupported("recovering a copy"))?;
        let key = ShardKey::new(metadata.uuid, shard);
        let mut recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
        if recoveries.contains_key(&key) {
            return Err(QuorixError::IllegalState {
                reason: format!(
                    "shard [{shard}] of index [{}] is being recovered already",
                    metadata.name
                ),
            });
        }
        let history_id = metadata.unit_allocation(shard).map_or(0, |a| a.history_id);
        let store = persistence.begin_recovery_with_history(&metadata.name, key, history_id)?;
        let stale = {
            let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
            let mut removed = None;
            if let Some(units) = indices.get_mut(&metadata.name)
                && let Some(pos) = units.iter().position(|s| s.key == key)
            {
                removed = Some(units.remove(pos));
                if units.is_empty() {
                    indices.remove(&metadata.name);
                }
            }
            removed
        };
        // Reserve the recovery slot before dropping the node-wide mutex so concurrent
        // `buffer_if_recovering` RPCs on other shards never wait on `quiesce(stale)`.
        recoveries.insert(
            key,
            RecoveryEntry {
                stale: None,
                batches: Vec::new(),
                bytes: 0,
                overflow: false,
            },
        );
        drop(recoveries);
        if let Some(stale) = &stale {
            quiesce(stale);
        }
        if let Some(stale) = stale {
            let mut recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = recoveries.get_mut(&key) {
                entry.stale = Some(stale);
            }
        }
        Ok(RecoveryTarget::new(
            Arc::clone(self),
            metadata.name.clone(),
            key,
            store,
        ))
    }

    /// Keeps operations of a copy in recovery. `Err(ops)` hands them back when `key` is not
    /// in recovery.
    pub(super) fn buffer_if_recovering(
        &self,
        key: ShardKey,
        term: u64,
        ops: Vec<ReplicatedOp>,
    ) -> Result<QuorixResult<ReplicaCheckpoints>, Vec<ReplicatedOp>> {
        let mut recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
        let Some(entry) = recoveries.get_mut(&key) else {
            return Err(ops);
        };
        Ok(entry.push(term, ops, || self.recovery_index_name(&key.uuid)))
    }

    pub(crate) fn buffer_recovery_ops(
        &self,
        key: ShardKey,
        term: u64,
        ops: Vec<ReplicatedOp>,
    ) -> QuorixResult<()> {
        match self.buffer_if_recovering(key, term, ops) {
            Ok(answer) => answer.map(|_| ()),
            Err(_) => Err(QuorixError::IllegalState {
                reason: "no recovery of this shard is running".to_owned(),
            }),
        }
    }

    fn recovery_index_name(&self, uuid: &IndexUuid) -> String {
        self.store
            .current_state()
            .index_by_uuid(uuid)
            .map_or_else(|| uuid.to_hyphenated_string(), |meta| meta.name.clone())
    }

    /// Fails when the buffer of the recovery overflowed.
    pub(crate) fn check_recovery_buffer(&self, key: ShardKey) -> QuorixResult<()> {
        let recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
        match recoveries.get(&key) {
            Some(entry) if entry.overflow => {
                Err(buffer_full_error(&self.recovery_index_name(&key.uuid)))
            }
            Some(_) => Ok(()),
            None => Err(QuorixError::IllegalState {
                reason: "no recovery of this shard is running".to_owned(),
            }),
        }
    }

    /// Makes the received directory the live one, opens the shard unit from it and replaces it
    /// in the engine. Safe to repeat.
    pub(crate) fn install_recovered_copy(&self, name: &str, key: ShardKey) -> QuorixResult<()> {
        let persistence = self
            .persistence
            .as_ref()
            .ok_or_else(|| unsupported("recovering a copy"))?;
        // The replaced copy goes for good: its files are about to disappear.
        let stale = {
            let mut recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
            recoveries
                .get_mut(&key)
                .and_then(|entry| entry.stale.take())
        };
        if let Some(stale) = stale {
            quiesce(&stale);
        }
        let rec = persistence.install_recovered(name, key)?;
        let ulids: HashMap<PathBuf, SegmentUlid> = rec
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
                .open_segment_mmap(name, key, ulid)?
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: format!("segment file [{}] is missing", path.display()),
                    caused_by: None,
                })
        };
        self.replace_recovered_shard(rec, open, false, None)?;
        Ok(())
    }

    /// Applies the buffered operations until none is left, and then ends the recovery: the next
    /// batch goes to the shard directly. A batch of an older primary term than the copy knows
    /// is dropped; its operations were either part of the files or are sent again.
    ///
    /// The copy is refreshed at the end whether a write asked for it or not: searches may reach
    /// it from now on, and the primary may have shown these operations already.
    pub(crate) fn drain_recovery_buffer(&self, name: &str, key: ShardKey) -> QuorixResult<()> {
        loop {
            let batches = {
                let mut recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
                let Some(entry) = recoveries.get_mut(&key) else {
                    break;
                };
                if entry.overflow {
                    return Err(buffer_full_error(name));
                }
                if entry.batches.is_empty() {
                    recoveries.remove(&key);
                    break;
                }
                entry.bytes = 0;
                std::mem::take(&mut entry.batches)
            };
            let mut pending = batches.into_iter();
            while let Some(batch) = pending.next() {
                let BufferedBatch { term, ops } = batch;
                match self.apply_replicated_now_of(key, term, ops.clone(), false, false) {
                    Ok(_) => {}
                    Err(QuorixError::Replication {
                        fault: ReplicationFault::StalePrimaryTerm { .. },
                        ..
                    }) => {}
                    Err(err) => {
                        // Kept for the next try, in front of what arrived meanwhile.
                        let mut rest = vec![BufferedBatch { term, ops }];
                        rest.extend(pending);
                        let mut recoveries =
                            self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
                        if let Some(entry) = recoveries.get_mut(&key) {
                            entry.bytes += rest
                                .iter()
                                .flat_map(|b| b.ops.iter())
                                .map(ReplicatedOp::heap_bytes)
                                .sum::<usize>();
                            rest.append(&mut entry.batches);
                            entry.batches = rest;
                        }
                        return Err(err);
                    }
                }
            }
        }
        // Not `refresh_index`: that refuses a closed index, whose copies are recovered too.
        let shard = self.shard_by_key(key)?;
        let refresh_guard = shard.lock_refresh();
        let mut state = Self::lock(&shard);
        Self::refresh_locked(
            &shard,
            &refresh_guard,
            &mut state,
            self.persistence.as_deref(),
        )
    }

    /// Ends a recovery that did not finish. With `restore_stale` the copy that was replaced
    /// comes back to the engine.
    pub(crate) fn abandon_recovery(&self, key: ShardKey, restore_stale: bool) {
        let entry = self
            .recoveries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&key);
        let Some(RecoveryEntry {
            stale: Some(stale), ..
        }) = entry
        else {
            return;
        };
        if restore_stale {
            stale.detached.store(false, Ordering::Release);
            stale.merges_stopped.store(false, Ordering::Release);
            let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
            let units = indices.entry(stale.name.clone()).or_default();
            if units.iter().all(|s| s.key.shard != stale.key.shard) {
                units.push(stale);
                units.sort_by_key(|s| s.key.shard);
            }
        }
    }
}

/// Detaches a copy that leaves the engine, stops its merges, and waits for in-flight commits,
/// state holders, and WAL appends to finish.
pub(super) fn quiesce(shard: &Arc<IndexShard>) {
    super::retire_shard(shard);
}

impl RecoveryEntry {
    #[cfg(test)]
    pub(super) fn for_test(stale: Arc<IndexShard>) -> Self {
        Self {
            stale: Some(stale),
            batches: Vec::new(),
            bytes: 0,
            overflow: false,
        }
    }

    fn push(
        &mut self,
        term: u64,
        ops: Vec<ReplicatedOp>,
        name: impl FnOnce() -> String,
    ) -> QuorixResult<ReplicaCheckpoints> {
        if self.overflow {
            return Err(buffer_full_error(&name()));
        }
        let added: usize = ops.iter().map(ReplicatedOp::heap_bytes).sum();
        if self.bytes.saturating_add(added) > MAX_RECOVERY_BUFFER_BYTES {
            self.overflow = true;
            self.batches = Vec::new();
            self.bytes = 0;
            return Err(buffer_full_error(&name()));
        }
        self.bytes += added;
        self.batches.push(BufferedBatch { term, ops });
        Ok(ReplicaCheckpoints {
            local_checkpoint: -1,
            max_seq_no: -1,
        })
    }
}
