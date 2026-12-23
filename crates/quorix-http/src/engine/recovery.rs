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
    refresh: bool,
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
        let shard = self.shard_by_uuid(uuid)?;
        let persistence = self
            .persistence
            .as_ref()
            .ok_or_else(|| unsupported("serving a recovery"))?;
        // The commit is written even when no segment changed: a delete of a missing document
        // takes a sequence number too, and the commit has to say that it is covered.
        // A closed index refuses a flush from outside, but its copies must be recoverable.
        {
            let mut state = Self::lock(&shard);
            state.commit_pending = true;
            Self::refresh_locked_with(&shard, &mut state, self.persistence.as_deref(), true)?;
        }
        shard.flush_total.fetch_add(1, Ordering::Relaxed);
        let pin = persistence.pin_commit(&shard.name, shard.uuid)?;
        let vmap = shard.pool.live_version_map();
        Ok(RecoverySource::new(
            pin,
            vmap.max_seq_no().as_i64(),
            vmap.local_checkpoint().as_i64(),
            shard.repl.term(),
        ))
    }

    /// Whether the copy of `uuid` is being recovered here: operations for it are only kept.
    #[must_use]
    pub fn is_recovering(&self, uuid: &IndexUuid) -> bool {
        self.recoveries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains_key(uuid)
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
        let persistence = self
            .persistence
            .as_ref()
            .ok_or_else(|| unsupported("recovering a copy"))?;
        let mut recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
        if recoveries.contains_key(&metadata.uuid) {
            return Err(QuorixError::IllegalState {
                reason: format!("index [{}] is being recovered already", metadata.name),
            });
        }
        let store = persistence.begin_recovery(&metadata.name, metadata.uuid)?;
        let stale = {
            let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
            match indices.get(&metadata.name) {
                Some(shard) if shard.uuid == metadata.uuid => indices.remove(&metadata.name),
                _ => None,
            }
        };
        if let Some(stale) = &stale {
            quiesce(stale);
        }
        recoveries.insert(
            metadata.uuid,
            RecoveryEntry {
                stale,
                batches: Vec::new(),
                bytes: 0,
                overflow: false,
            },
        );
        drop(recoveries);
        Ok(RecoveryTarget::new(
            Arc::clone(self),
            metadata.name.clone(),
            metadata.uuid,
            store,
        ))
    }

    /// Keeps operations of a copy in recovery. `Err(ops)` hands them back when `uuid` is not
    /// in recovery.
    pub(super) fn buffer_if_recovering(
        &self,
        uuid: &IndexUuid,
        term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
    ) -> Result<QuorixResult<ReplicaCheckpoints>, Vec<ReplicatedOp>> {
        let mut recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
        let Some(entry) = recoveries.get_mut(uuid) else {
            return Err(ops);
        };
        Ok(entry.push(term, ops, refresh, || self.recovery_index_name(uuid)))
    }

    pub(crate) fn buffer_recovery_ops(
        &self,
        uuid: &IndexUuid,
        term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
    ) -> QuorixResult<()> {
        match self.buffer_if_recovering(uuid, term, ops, refresh) {
            Ok(answer) => answer.map(|_| ()),
            Err(_) => Err(QuorixError::IllegalState {
                reason: "no recovery of this index is running".to_owned(),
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
    pub(crate) fn check_recovery_buffer(&self, uuid: &IndexUuid) -> QuorixResult<()> {
        let recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
        match recoveries.get(uuid) {
            Some(entry) if entry.overflow => {
                Err(buffer_full_error(&self.recovery_index_name(uuid)))
            }
            Some(_) => Ok(()),
            None => Err(QuorixError::IllegalState {
                reason: "no recovery of this index is running".to_owned(),
            }),
        }
    }

    /// Makes the received directory the live one, opens the index from it and replaces the
    /// shard of the engine. Safe to repeat.
    pub(crate) fn install_recovered_copy(&self, name: &str, uuid: &IndexUuid) -> QuorixResult<()> {
        let persistence = self
            .persistence
            .as_ref()
            .ok_or_else(|| unsupported("recovering a copy"))?;
        // The replaced copy goes for good: its files are about to disappear.
        let stale = {
            let mut recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
            recoveries
                .get_mut(uuid)
                .and_then(|entry| entry.stale.take())
        };
        if let Some(stale) = stale {
            quiesce(&stale);
        }
        let rec = persistence.install_recovered(name, *uuid)?;
        let ulids: HashMap<PathBuf, SegmentUlid> = rec
            .segment_paths
            .iter()
            .map(|(ulid, path, _, _)| (path.clone(), *ulid))
            .collect();
        let uuid_copy = *uuid;
        let open = |path: &std::path::Path| {
            let ulid = ulids.get(path).copied().ok_or_else(|| {
                internal(format!(
                    "segment file [{}] is not in the commit",
                    path.display()
                ))
            })?;
            persistence
                .open_segment_mmap(name, uuid_copy, ulid)?
                .ok_or_else(|| QuorixError::StorageCorruption {
                    reason: format!("segment file [{}] is missing", path.display()),
                    caused_by: None,
                })
        };
        self.restore_index_from_storage(
            &rec.name,
            rec.uuid,
            rec.segment_paths,
            rec.live_docs,
            open,
        )?;
        self.finish_recovery(
            &rec.name,
            rec.committed_max_seq_no,
            rec.primary_term,
            rec.global_checkpoint,
            rec.wal_records,
            false,
        )
    }

    /// Applies the buffered operations until none is left, and then ends the recovery: the next
    /// batch goes to the shard directly. A batch of an older primary term than the copy knows
    /// is dropped; its operations were either part of the files or are sent again.
    pub(crate) fn drain_recovery_buffer(
        &self,
        name: &str,
        uuid: &IndexUuid,
        refresh: &mut bool,
    ) -> QuorixResult<()> {
        loop {
            let batches = {
                let mut recoveries = self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
                let Some(entry) = recoveries.get_mut(uuid) else {
                    break;
                };
                if entry.overflow {
                    return Err(buffer_full_error(name));
                }
                if entry.batches.is_empty() {
                    recoveries.remove(uuid);
                    break;
                }
                entry.bytes = 0;
                std::mem::take(&mut entry.batches)
            };
            let mut pending = batches.into_iter();
            while let Some(batch) = pending.next() {
                let BufferedBatch {
                    term,
                    ops,
                    refresh: asked,
                } = batch;
                *refresh |= asked;
                match self.apply_replicated_now(uuid, term, ops.clone(), false) {
                    Ok(_) => {}
                    Err(QuorixError::Replication {
                        fault: ReplicationFault::StalePrimaryTerm { .. },
                        ..
                    }) => {}
                    Err(err) => {
                        // Kept for the next try, in front of what arrived meanwhile.
                        let mut rest = vec![BufferedBatch {
                            term,
                            ops,
                            refresh: asked,
                        }];
                        rest.extend(pending);
                        let mut recoveries =
                            self.recoveries.lock().unwrap_or_else(|p| p.into_inner());
                        if let Some(entry) = recoveries.get_mut(uuid) {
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
        if *refresh {
            self.refresh_index(name)?;
            *refresh = false;
        }
        Ok(())
    }

    /// Ends a recovery that did not finish. With `restore_stale` the copy that was replaced
    /// comes back to the engine.
    pub(crate) fn abandon_recovery(&self, uuid: &IndexUuid, restore_stale: bool) {
        let entry = self
            .recoveries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(uuid);
        let Some(RecoveryEntry {
            stale: Some(stale), ..
        }) = entry
        else {
            return;
        };
        if restore_stale {
            stale.merges_stopped.store(false, Ordering::Release);
            let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
            indices.entry(stale.name.clone()).or_insert(stale);
        }
    }
}

/// Stops the merges of a copy that leaves the engine and waits for the one that runs.
fn quiesce(shard: &Arc<IndexShard>) {
    shard.stop_merges();
    drop(SingleNodeEngine::lock(shard));
}

impl RecoveryEntry {
    fn push(
        &mut self,
        term: u64,
        ops: Vec<ReplicatedOp>,
        refresh: bool,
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
        self.batches.push(BufferedBatch { term, ops, refresh });
        Ok(ReplicaCheckpoints {
            local_checkpoint: -1,
            max_seq_no: -1,
        })
    }
}
