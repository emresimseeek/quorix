//! Shards of a node without a cluster that could not be opened. Each stays closed, with its files
//! as they are, until a later try opens it or its index is deleted.

use super::*;

/// The longest pause between two rounds of tries.
const MAX_PAUSE: Duration = Duration::from_secs(60);

#[derive(Debug, Clone)]
pub(crate) struct ClosedShard {
    name: String,
    /// The last error.
    pub reason: String,
    /// How often opening it failed.
    pub tries: u32,
    /// The error cannot pass by itself: only a request tries again.
    lasting: bool,
}

impl SingleNodeEngine {
    /// Leaves the shard `key` of index `name` closed for `reason`: whatever was opened of it is
    /// dropped without being flushed, and its primary counts as unassigned.
    pub fn fail_shard(&self, name: &str, key: ShardKey, reason: String) {
        {
            let mut indices = self.indices.write().unwrap_or_else(|p| p.into_inner());
            if let Some(units) = indices.get_mut(name) {
                units.retain(|shard| shard.key != key);
                if units.is_empty() {
                    indices.remove(name);
                }
            }
        }
        let closed = ClosedShard {
            name: name.to_owned(),
            reason,
            tries: 1,
            lasting: false,
        };
        self.closed_shards
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert((key.uuid, key.shard), closed);
        self.allocation.forget();
    }

    pub(crate) fn is_closed_shard(&self, key: ShardKey) -> bool {
        self.closed_shards
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .contains_key(&(key.uuid, key.shard))
    }

    /// The closed shards of the index `uuid`.
    pub(crate) fn failed_shards_of(&self, uuid: IndexUuid) -> Vec<(u32, ClosedShard)> {
        self.closed_shards
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .range((uuid, 0)..=(uuid, u32::MAX))
            .map(|((_, unit), closed)| (*unit, closed.clone()))
            .collect()
    }

    /// Removes the directories of closed shards whose index is gone from the cluster state.
    /// Nothing is open of them, so the deletion of the index does not reach them otherwise.
    /// Waits for a try that is running, so that none writes into a removed directory.
    pub(crate) fn discard_deleted_failed_shards(
        &self,
        state: &quorix_common::ClusterState,
    ) -> QuorixResult<()> {
        if self
            .closed_shards
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .keys()
            .all(|(uuid, _)| state.index_by_uuid(uuid).is_some())
        {
            return Ok(());
        }
        let _no_try = self
            .closed_attempt
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut closed = self
            .closed_shards
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let gone: Vec<(IndexUuid, u32)> = closed
            .keys()
            .filter(|(uuid, _)| state.index_by_uuid(uuid).is_none())
            .copied()
            .collect();
        for (uuid, unit) in gone {
            if let Some(shard) = closed.get(&(uuid, unit))
                && let Some(p) = &self.persistence
            {
                p.discard_stale_disk_copy(&shard.name, ShardKey::new(uuid, unit))?;
            }
            closed.remove(&(uuid, unit));
        }
        Ok(())
    }

    /// Tries the closed shards again in the background, with growing pauses from 1 s to 60 s,
    /// until only those are left whose error cannot pass by itself. One thread for the node.
    pub fn spawn_closed_shard_retry(self: &Arc<Self>) {
        let engine = Arc::downgrade(self);
        let spawned = std::thread::Builder::new()
            .name("quorix-shard-retry".to_owned())
            .spawn(move || {
                let mut pause = Duration::from_secs(1);
                loop {
                    std::thread::sleep(pause);
                    pause = (pause * 2).min(MAX_PAUSE);
                    // The engine is gone when the node has stopped.
                    let Some(engine) = engine.upgrade() else {
                        break;
                    };
                    if !engine.open_closed_shards(false) {
                        break;
                    }
                }
            });
        if let Err(err) = spawned {
            eprintln!("level=error component=recovery event=shard_retry_spawn_failed error={err}");
        }
    }

    /// One try for every closed shard, as a request asks for it, off the request threads.
    pub(crate) async fn retry_closed_shards(&self) -> QuorixResult<()> {
        let Some(engine) = self.self_weak.get().and_then(std::sync::Weak::upgrade) else {
            return Ok(());
        };
        tokio::task::spawn_blocking(move || engine.open_closed_shards(true))
            .await
            .map(|_| ())
            .map_err(|err| QuorixError::Internal {
                reason: format!("the try to open closed shards failed: {err}"),
                caused_by: None,
            })
    }

    /// Tries to open closed shards once, with `all` also those whose error cannot pass by
    /// itself. Returns whether a shard is left that is worth another try without a request.
    pub(crate) fn open_closed_shards(&self, all: bool) -> bool {
        let wanted: Vec<(IndexUuid, u32)> = self
            .closed_shards
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|(_, shard)| all || !shard.lasting)
            .map(|(key, _)| *key)
            .collect();
        for (uuid, unit) in wanted {
            self.open_closed_shard(ShardKey::new(uuid, unit));
        }
        self.closed_shards
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .values()
            .any(|shard| !shard.lasting)
    }

    /// One try. The shard takes requests only once it is whole: it is built aside and swapped in.
    fn open_closed_shard(&self, key: ShardKey) {
        let _one = self
            .closed_attempt
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let slot = (key.uuid, key.shard);
        let Some(name) = self
            .closed_shards
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&slot)
            .map(|shard| shard.name.clone())
        else {
            return;
        };
        let state = self.store.current_state();
        let Some(meta) = state.index_by_uuid(&key.uuid) else {
            return;
        };
        match self.open_from_files(meta, key) {
            Ok(()) => {
                self.closed_shards
                    .write()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(&slot);
                self.allocation.forget();
                eprintln!(
                    "level=info component=recovery event=closed_shard_opened index={name} shard={}",
                    key.shard
                );
            }
            Err(err) => {
                let mut closed = self
                    .closed_shards
                    .write()
                    .unwrap_or_else(|p| p.into_inner());
                if let Some(shard) = closed.get_mut(&slot) {
                    shard.tries = shard.tries.saturating_add(1);
                    shard.lasting = matches!(err, QuorixError::StorageCorruption { .. });
                    shard.reason = err.to_string();
                    eprintln!(
                        "level=error component=recovery event=shard_retry_failed index={name} shard={} tries={} lasting={} error={err}",
                        key.shard, shard.tries, shard.lasting
                    );
                }
            }
        }
    }

    fn open_from_files(&self, meta: &IndexMetadata, key: ShardKey) -> QuorixResult<()> {
        let unsupported = || QuorixError::IllegalState {
            reason: "this node cannot open a shard again".to_owned(),
        };
        let persistence = self.persistence.as_ref().ok_or_else(unsupported)?;
        let me = self.cluster().local_node_id();
        let rec = persistence
            .recover_closed_shard(meta, key, &me)
            .ok_or_else(unsupported)??;
        let name = rec.name.clone();
        let ulids: HashMap<std::path::PathBuf, SegmentUlid> = rec
            .segment_paths
            .iter()
            .map(|(ulid, path, _, _)| (path.clone(), *ulid))
            .collect();
        let open = |path: &std::path::Path| {
            let missing = || QuorixError::StorageCorruption {
                reason: format!("segment file [{}] is missing", path.display()),
                caused_by: None,
            };
            let ulid = ulids.get(path).copied().ok_or_else(missing)?;
            persistence
                .open_segment_mmap(&name, key, ulid)?
                .ok_or_else(missing)
        };
        self.replace_recovered_shard(rec, open, true, None)?;
        let term = meta
            .unit_allocation(key.shard)
            .map_or(1, |alloc| alloc.primary_term);
        if term > 1 {
            self.set_primary_term_of(key, term)?;
        }
        Ok(())
    }

    /// A write to a closed shard is refused as one to a shard without a primary.
    pub(super) fn refused_write(&self, name: &str, err: QuorixError) -> QuorixError {
        if !matches!(err, QuorixError::NoLocalCopy { .. }) {
            return err;
        }
        let state = self.store.current_state();
        let target = state
            .alias(name)
            .filter(|bindings| bindings.len() == 1)
            .and_then(|bindings| bindings.keys().next())
            .map_or(name, String::as_str);
        let Some(meta) = state.index_by_name(target) else {
            return err;
        };
        let Some((shard, _)) = self.failed_shards_of(meta.uuid).into_iter().next() else {
            return err;
        };
        QuorixError::UnavailableShards {
            index: meta.name.clone(),
            index_uuid: None,
            shard: Some(quorix_common::ShardId::new(shard)),
            reason: format!(
                "[{}][{shard}] primary shard is not active Timeout: [1m]",
                meta.name
            ),
        }
    }
}
