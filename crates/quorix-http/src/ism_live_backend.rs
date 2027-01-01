//! Live [`IsmClusterBackend`] bridging the ISM plugin to the real [`SingleNodeEngine`].

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use quorix_common::{AliasAction, IndexSettingsUpdate, QuorixClock, SecurityContext, SystemClock};
use quorix_index::RolloverConditions;
use quorix_plugins::scheduler::InMemoryJobLockStore;
use quorix_plugins::{
    IndexMetrics, IsmClusterBackend, PluginRegistry, PluginRouter, RolloverCasConflict,
    RolloverOutcome as IsmRolloverOutcome, ShrinkRequest,
};

use crate::engine::SingleNodeEngine;
use crate::indices_ops::{has_index_block, is_index_closed};
use crate::job_user::check_index;

const SETTINGS_UPDATE: &str = "indices:admin/settings/update";

/// Adjustable clock used by the live ISM engine so tests can deterministically advance time.
#[derive(Debug)]
pub struct SingleNodeIsmClock {
    base: SystemClock,
    offset_ms: AtomicU64,
}

impl SingleNodeIsmClock {
    /// Creates a real-time clock with zero simulated offset.
    #[must_use]
    pub fn new() -> Self {
        Self {
            base: SystemClock::new(),
            offset_ms: AtomicU64::new(0),
        }
    }

    /// Advances the simulated clock by `delta_ms` milliseconds.
    pub fn advance_ms(&self, delta_ms: u64) {
        let _ = self
            .offset_ms
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |current| {
                Some(current.saturating_add(delta_ms))
            });
    }
}

impl Default for SingleNodeIsmClock {
    fn default() -> Self {
        Self::new()
    }
}

impl QuorixClock for SingleNodeIsmClock {
    fn now_unix_ms(&self) -> u64 {
        self.base
            .now_unix_ms()
            .saturating_add(self.offset_ms.load(Ordering::SeqCst))
    }

    fn now_unix_nanos(&self) -> u128 {
        u128::from(self.now_unix_ms()).saturating_mul(1_000_000)
    }

    fn monotonic_nanos(&self) -> u64 {
        self.base.monotonic_nanos().saturating_add(
            self.offset_ms
                .load(Ordering::SeqCst)
                .saturating_mul(1_000_000),
        )
    }
}

/// [`IsmClusterBackend`] operating directly on a live [`SingleNodeEngine`].
pub struct SingleNodeIsmBackend {
    engine: OnceLock<Weak<SingleNodeEngine>>,
    clock: Arc<dyn QuorixClock>,
    generations: Mutex<BTreeMap<String, u64>>,
    rollover_lock: Mutex<()>,
    jobs: OnceLock<crate::ism_jobs::LiveJobs>,
}

impl std::fmt::Debug for SingleNodeIsmBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SingleNodeIsmBackend")
            .field("bound", &self.engine.get().is_some())
            .finish_non_exhaustive()
    }
}

impl SingleNodeIsmBackend {
    /// Creates an unbound backend; call [`Self::bind`] once the engine `Arc` exists.
    #[must_use]
    pub fn new(clock: Arc<dyn QuorixClock>) -> Self {
        Self {
            engine: OnceLock::new(),
            clock,
            generations: Mutex::new(BTreeMap::new()),
            rollover_lock: Mutex::new(()),
            jobs: OnceLock::new(),
        }
    }

    /// Hands the backend the engines of the background jobs it needs.
    pub(crate) fn set_jobs(&self, jobs: crate::ism_jobs::LiveJobs) {
        let _ = self.jobs.set(jobs);
    }

    /// The engines of the background jobs, once the node has wired them.
    pub(crate) fn jobs(&self) -> Option<&crate::ism_jobs::LiveJobs> {
        self.jobs.get()
    }

    /// The snapshot management engine of this node, once wired.
    pub fn sm_engine(&self) -> Option<Arc<quorix_plugins::SmEngine>> {
        self.jobs.get().map(|j| Arc::clone(&j.sm))
    }

    /// Binds this backend to the live engine without creating a strong reference cycle.
    pub fn bind(&self, engine: &Arc<SingleNodeEngine>) {
        let _ = self.engine.set(Arc::downgrade(engine));
    }

    fn engine(&self) -> Option<Arc<SingleNodeEngine>> {
        self.engine.get().and_then(Weak::upgrade)
    }

    fn generation_for(&self, alias_or_index: &str, target: &str) -> u64 {
        let generations = self
            .generations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        generations
            .get(alias_or_index)
            .or_else(|| generations.get(target))
            .copied()
            .unwrap_or(1)
    }

    /// Returns the live engine's ISM clock.
    #[must_use]
    pub fn clock(&self) -> Arc<dyn QuorixClock> {
        Arc::clone(&self.clock)
    }

    /// Sets the replica count on the live index.
    ///
    /// # Errors
    ///
    /// Returns a backend error string when the index is missing or the update fails.
    pub fn set_replica_count(&self, index: &str, number_of_replicas: u32) -> Result<(), String> {
        <Self as IsmClusterBackend>::set_replicas(self, index, number_of_replicas)
    }
}

fn setting_of(meta: &quorix_common::IndexMetadata, keys: &[&str]) -> Option<String> {
    keys.iter()
        .find_map(|key| meta.settings.extra.get(*key))
        .filter(|value| !value.is_empty())
        .cloned()
}

fn resolve_physical_index(engine: &SingleNodeEngine, name: &str) -> Option<String> {
    let state = engine.metadata_store().current_state();
    if state.alias(name).is_some() {
        return state.write_index_for_alias(name).map(str::to_owned);
    }
    if engine.exists_index(name) {
        Some(name.to_owned())
    } else {
        None
    }
}

fn resolve_metrics_target(
    engine: &SingleNodeEngine,
    name: &str,
) -> Option<(String, Option<String>)> {
    let state = engine.metadata_store().current_state();
    if state.alias(name).is_some() {
        let write_index = state.write_index_for_alias(name)?.to_owned();
        if engine.exists_index(&write_index) {
            return Some((write_index, Some(name.to_owned())));
        }
        return None;
    }
    if engine.exists_index(name) {
        Some((name.to_owned(), None))
    } else {
        None
    }
}

fn next_available_rollover_name(engine: &SingleNodeEngine, old_index: &str) -> String {
    let bytes = old_index.as_bytes();
    let mut digit_start = bytes.len();
    while digit_start > 0 && bytes[digit_start - 1].is_ascii_digit() {
        digit_start -= 1;
    }
    if digit_start < bytes.len() {
        let prefix = &old_index[..digit_start];
        let digits = &old_index[digit_start..];
        let width = digits.len();
        let mut next = digits.parse::<u64>().unwrap_or(0).saturating_add(1);
        loop {
            let candidate = format!("{prefix}{next:0width$}");
            if !engine.exists_index(&candidate) {
                return candidate;
            }
            next = next.saturating_add(1);
        }
    }
    let mut next = 2u64;
    loop {
        let candidate = format!("{old_index}-{next:06}");
        if !engine.exists_index(&candidate) {
            return candidate;
        }
        next = next.saturating_add(1);
    }
}

impl IsmClusterBackend for SingleNodeIsmBackend {
    fn metrics(&self, index: &str) -> Option<IndexMetrics> {
        let engine = self.engine()?;
        let state = engine.metadata_store().current_state();
        let (target, alias_write_index) = resolve_metrics_target(&engine, index)?;
        let meta = state.index_by_name(&target).cloned()?;
        let created_at_ms = crate::job_access::created_at_ms(&engine, &target)
            .or_else(|| engine.shard(&target).map(|shard| shard.created_at_ms).ok())?;
        let stats = crate::job_access::data_stats(&engine, &target)?;
        let alias_count = state.aliases_for_index(&target).len();
        let write_index_generation = self.generation_for(index, &target);
        let index_age_ms = self.clock.now_unix_ms().saturating_sub(created_at_ms);
        let size_bytes = stats.size_bytes;
        let primary_shard_size_bytes = stats.max_primary_shard_size_bytes;
        let rollover_alias = setting_of(
            &meta,
            &[
                "index.plugins.index_state_management.rollover_alias",
                "index.opendistro.index_state_management.rollover_alias",
                "plugins.index_state_management.rollover_alias",
            ],
        );
        // An index addressed by its own name is the write index of its rollover alias when the
        // alias points at it.
        let alias_write_index = alias_write_index.or_else(|| {
            rollover_alias
                .as_deref()
                .and_then(|alias| state.write_index_for_alias(alias))
                .filter(|write_index| *write_index == target)
                .map(str::to_owned)
        });
        let read_only = has_index_block(&meta, "write")
            || has_index_block(&meta, "read_only")
            || has_index_block(&meta, "read_only_allow_delete");
        Some(IndexMetrics {
            index_age_ms,
            doc_count: stats.docs,
            size_bytes,
            primary_shard_size_bytes,
            write_index_generation,
            read_only,
            replicas: meta.settings.number_of_replicas,
            segments: u32::try_from(stats.segments).unwrap_or(u32::MAX),
            open: !is_index_closed(&meta),
            deleted: false,
            alias_write_index,
            alias_count,
            snapshots: Vec::new(),
            notifications: Vec::new(),
            index_uuid: meta.uuid.to_string(),
            rollover_alias,
            data_stream: state
                .data_stream_owning_backing_index(&target)
                .map(|stream| stream.name.clone()),
            created_at_ms,
            rollover_age_ms: crate::rollover_info::oldest_rollover_ms(&meta)
                .map(|at| self.clock.now_unix_ms().saturating_sub(at)),
        })
    }

    fn rollover_with_cas(
        &self,
        alias_or_index: &str,
        expected_write_index_generation: u64,
    ) -> Result<IsmRolloverOutcome, RolloverCasConflict> {
        let engine = self
            .engine()
            .ok_or_else(|| RolloverCasConflict::BackendError {
                reason: "live ISM backend is not bound to an engine".to_owned(),
            })?;
        check_index(&engine, "indices:admin/rollover", alias_or_index)
            .map_err(|reason| RolloverCasConflict::BackendError { reason })?;
        let _rollover_guard = self
            .rollover_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let state = engine.metadata_store().current_state();
        let is_alias = state.alias(alias_or_index).is_some();
        let is_data_stream = state.data_stream(alias_or_index).is_some();
        let direct_index_exists = engine.exists_index(alias_or_index);

        let (old_index, current_generation): (String, u64) = if is_alias {
            let old_index = state
                .write_index_for_alias(alias_or_index)
                .map(str::to_owned)
                .ok_or_else(|| RolloverCasConflict::BackendError {
                    reason: format!("alias [{alias_or_index}] has no unique write index"),
                })?;
            let generation = self.generation_for(alias_or_index, &old_index);
            (old_index, generation)
        } else if is_data_stream {
            let data_stream =
                state
                    .data_stream(alias_or_index)
                    .ok_or_else(|| RolloverCasConflict::NotFound {
                        name: alias_or_index.to_owned(),
                    })?;
            let old_index = data_stream
                .current_write_index()
                .map(str::to_owned)
                .ok_or_else(|| RolloverCasConflict::BackendError {
                    reason: format!("data stream [{alias_or_index}] has no write index"),
                })?;
            let generation = self.generation_for(alias_or_index, &old_index);
            (old_index, generation)
        } else if direct_index_exists {
            let generation = self.generation_for(alias_or_index, alias_or_index);
            (alias_or_index.to_owned(), generation)
        } else {
            return Err(RolloverCasConflict::NotFound {
                name: alias_or_index.to_owned(),
            });
        };

        if current_generation != expected_write_index_generation {
            return Err(RolloverCasConflict::StaleGeneration {
                expected: expected_write_index_generation,
                actual: current_generation,
            });
        }
        let new_generation = current_generation.saturating_add(1);

        let outcome = if is_alias || is_data_stream {
            let conditions = RolloverConditions::default();
            let engine_outcome = engine
                .rollover(alias_or_index, None, &conditions, b"", false)
                .map_err(|err| RolloverCasConflict::BackendError {
                    reason: err.to_string(),
                })?;
            if !engine_outcome.rolled_over {
                return Err(RolloverCasConflict::BackendError {
                    reason: format!("rollover of [{alias_or_index}] did not execute"),
                });
            }
            IsmRolloverOutcome {
                requested_name: alias_or_index.to_owned(),
                old_index: engine_outcome.old_index,
                new_index: engine_outcome.new_index,
                old_generation: current_generation,
                new_generation,
            }
        } else {
            let new_index = next_available_rollover_name(&engine, &old_index);
            engine.create_index(&new_index, b"").map_err(|err| {
                RolloverCasConflict::BackendError {
                    reason: err.to_string(),
                }
            })?;
            IsmRolloverOutcome {
                requested_name: alias_or_index.to_owned(),
                old_index: old_index.clone(),
                new_index,
                old_generation: current_generation,
                new_generation,
            }
        };

        let mut generations = self
            .generations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        generations.insert(alias_or_index.to_owned(), new_generation);
        generations.insert(outcome.old_index.clone(), new_generation);
        generations.insert(outcome.new_index.clone(), new_generation);
        Ok(outcome)
    }

    fn set_read_only(&self, index: &str, read_only: bool) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, SETTINGS_UPDATE, &target)?;
        let update = if read_only {
            IndexSettingsUpdate::default().set_extra("index.blocks.write", "true")
        } else {
            IndexSettingsUpdate::default().remove_extra("index.blocks.write")
        };
        engine
            .update_settings(&target, update)
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    fn set_replicas(&self, index: &str, number_of_replicas: u32) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, SETTINGS_UPDATE, &target)?;
        engine
            .update_settings(
                &target,
                IndexSettingsUpdate::default().with_number_of_replicas(number_of_replicas),
            )
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    fn force_merge(&self, index: &str, max_num_segments: u32) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, "indices:admin/forcemerge", &target)?;
        crate::job_access::force_merge(&engine, &target, max_num_segments)
    }

    fn check_shrink_ready(&self, _index: &str) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        engine
            .check_resize_placement_ready()
            .map_err(|err| err.to_string())
    }

    fn shrink(&self, index: &str, request: &ShrinkRequest) -> Result<String, String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        let meta = engine
            .metadata_store()
            .current_state()
            .index_by_name(&target)
            .cloned()
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, "indices:admin/resize", &target)?;
        check_index(&engine, SETTINGS_UPDATE, &target)?;
        let template = request
            .target_index_name_template
            .as_deref()
            .unwrap_or("{{ctx.index}}_shrunken");
        let new_name = template.replace("{{ctx.index}}", &target);
        let source_shards = meta.settings.number_of_shards.max(1);
        let wanted = if let Some(n) = request.num_new_shards {
            n
        } else if let Some(pct) = request.percentage_of_source_shards {
            ((f64::from(source_shards) * pct).ceil() as u32).max(1)
        } else if let Some(max_bytes) = request.max_shard_size_bytes.filter(|b| *b > 0) {
            let size = crate::job_access::data_stats(&engine, &target)
                .ok_or_else(|| {
                    format!("cannot shrink [{target}]: primary shard stats unavailable")
                })?
                .size_bytes;
            u32::try_from(size.div_ceil(max_bytes))
                .unwrap_or(source_shards)
                .max(1)
        } else {
            1
        };
        // The new shard count has to divide the source shard count.
        let shards = (1..=wanted.min(source_shards))
            .rev()
            .find(|candidate| source_shards % candidate == 0)
            .unwrap_or(1);
        if engine.exists_index(&new_name) {
            return Ok(new_name);
        }
        check_index(&engine, "indices:admin/create", &new_name)?;
        engine
            .ensure_resize_placement_version()
            .map_err(|err| err.to_string())?;
        engine
            .update_settings(
                &target,
                IndexSettingsUpdate::default().set_extra("index.blocks.write", "true"),
            )
            .map_err(|err| err.to_string())?;
        let body = format!(
            "{{\"settings\":{{\"index.number_of_shards\":{shards},\"index.number_of_replicas\":{}}}}}",
            meta.settings.number_of_replicas
        );
        if crate::job_access::is_local(&engine, &target, crate::job_access::Access::Write) {
            engine
                .shrink_index(&target, &new_name, body.as_bytes())
                .map_err(|err| err.to_string())?;
        } else {
            // The copies sit on other nodes: the node of the primary shrinks the index.
            crate::job_access::shrink_remote(&engine, &target, &new_name, &body)?;
        }
        Ok(new_name)
    }

    fn take_snapshot(&self, index: &str, repository: &str, snapshot: &str) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        crate::job_user::check_cluster(&engine, "cluster:admin/snapshot/create")?;
        crate::ism_jobs::create_snapshot(&engine, repository, snapshot, index, false, None)
    }

    fn send_notification(
        &self,
        _index: &str,
        destination: &str,
        message: &str,
    ) -> Result<(), String> {
        match self.jobs() {
            Some(jobs) => jobs.notify(destination, message),
            None => Ok(()),
        }
    }

    fn apply_allocation(
        &self,
        index: &str,
        allocation: &quorix_plugins::AllocationSettings,
    ) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, SETTINGS_UPDATE, &target)?;
        let mut update = IndexSettingsUpdate::default();
        for (kind, values) in [
            ("require", &allocation.require),
            ("include", &allocation.include),
            ("exclude", &allocation.exclude),
        ] {
            for (key, value) in values {
                update = update.set_extra(format!("index.routing.allocation.{kind}.{key}"), value);
            }
        }
        engine
            .update_settings(&target, update)
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    fn set_index_priority(&self, index: &str, priority: u32) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, SETTINGS_UPDATE, &target)?;
        engine
            .update_settings(
                &target,
                IndexSettingsUpdate::default().set_extra("index.priority", priority.to_string()),
            )
            .map(|_| ())
            .map_err(|err| err.to_string())
    }

    fn apply_alias_ops(&self, index: &str, ops: &[quorix_plugins::AliasOp]) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, "indices:admin/aliases", &target)?;
        let mut actions = Vec::new();
        for op in ops {
            for alias in &op.aliases {
                if op.add {
                    let definition = quorix_common::AliasDefinition {
                        is_write_index: op.is_write_index,
                        ..Default::default()
                    };
                    actions.push(AliasAction::Add {
                        index: target.clone(),
                        alias: alias.clone(),
                        definition,
                    });
                } else {
                    actions.push(AliasAction::Remove {
                        index: target.clone(),
                        alias: alias.clone(),
                    });
                }
            }
        }
        if actions.is_empty() {
            return Ok(());
        }
        engine
            .update_aliases(actions)
            .map_err(|err| err.to_string())
    }

    fn zone_offset_ms(&self, zone: &str, epoch_ms: u64) -> Option<i64> {
        crate::ism_jobs::zone_offset_ms(zone, epoch_ms)
    }

    fn open_index(&self, index: &str) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, "indices:admin/open", &target)?;
        engine.open_index(&target).map_err(|err| err.to_string())
    }

    fn close_index(&self, index: &str) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, "indices:admin/close", &target)?;
        engine.close_index(&target).map_err(|err| err.to_string())
    }

    fn delete_index(&self, index: &str) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        let target = resolve_physical_index(&engine, index)
            .ok_or_else(|| format!("index [{index}] not found"))?;
        check_index(&engine, "indices:admin/delete", &target)?;
        engine.delete_index(&target).map_err(|err| err.to_string())
    }

    fn copy_alias(&self, old_index: &str, new_index: &str) -> Result<(), String> {
        let engine = self
            .engine()
            .ok_or_else(|| "ISM backend not bound".to_owned())?;
        check_index(&engine, "indices:admin/aliases", old_index)?;
        check_index(&engine, "indices:admin/aliases", new_index)?;
        let state = engine.metadata_store().current_state();
        let aliases = state.aliases_for_index(old_index);
        if aliases.is_empty() {
            return Ok(());
        }
        let mut actions = Vec::with_capacity(aliases.len() * 2);
        for (alias, definition) in aliases {
            let already_on_new = state
                .alias(&alias)
                .is_some_and(|bindings| bindings.contains_key(new_index));
            actions.push(AliasAction::Remove {
                index: old_index.to_owned(),
                alias: alias.clone(),
            });
            if !already_on_new {
                actions.push(AliasAction::Add {
                    index: new_index.to_owned(),
                    alias,
                    definition,
                });
            }
        }
        engine
            .update_aliases(actions)
            .map_err(|err| err.to_string())
    }

    fn rollover_age_for_alias_ms(&self, index: &str, alias: &str) -> Option<u64> {
        let engine = self.engine()?;
        let state = engine.metadata_store().current_state();
        let meta = state.index_by_name(index)?;
        crate::rollover_info::rolled_over_from_ms(meta, alias)
            .map(|at| self.clock.now_unix_ms().saturating_sub(at))
    }

    fn creation_time_ms(&self, index: &str) -> Option<u64> {
        let engine = self.engine()?;
        if !engine.exists_index(index) {
            return None;
        }
        Some(
            crate::job_access::created_at_ms(&engine, index)
                .or_else(|| engine.shard(index).map(|shard| shard.created_at_ms).ok())
                .unwrap_or(0),
        )
    }

    fn may_manage(&self, sec: &SecurityContext, index: &str) -> bool {
        let Some(engine) = self.engine() else {
            return false;
        };
        let names = engine.access_names(index);
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        sec.allows_index(quorix_plugins::MANAGED_INDEX_ACTION, &names)
    }

    fn user_may_manage(&self, user: &quorix_plugins::JobUser, index: &str) -> bool {
        self.engine().is_some_and(|engine| {
            crate::job_user::may_index(&engine, user, quorix_plugins::MANAGED_INDEX_ACTION, index)
        })
    }

    fn list_indices(&self) -> Vec<String> {
        let Some(engine) = self.engine() else {
            return Vec::new();
        };
        // No action of a policy touches an index with a shard that could not be opened.
        engine
            .list_indices()
            .into_iter()
            .map(|summary| summary.name)
            .filter(|name| {
                !engine
                    .get_index_metadata(name)
                    .is_ok_and(|meta| !engine.failed_shards_of(meta.uuid).is_empty())
            })
            .collect()
    }
}

/// Builds a [`PluginRegistry`] with the live ISM router and all other compiled-in plugins.
pub(crate) fn compiled_registry_with_ism(
    ism_router: Arc<dyn PluginRouter>,
    backend: &SingleNodeIsmBackend,
    sm: Arc<quorix_plugins::SmEngine>,
    #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))] ltr_engine: Arc<
        quorix_plugins::LtrEngine,
    >,
) -> PluginRegistry {
    let registry = PluginRegistry::new();
    registry.register(ism_router);
    #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
    let notifications = Arc::new(quorix_plugins::NotificationsPluginRouter::default());
    #[cfg(any(feature = "all-plugins", feature = "plugin-rollups"))]
    let rollups = Arc::new(quorix_plugins::RollupsTransformsPluginRouter::in_memory_default());
    backend.set_jobs(crate::ism_jobs::LiveJobs {
        sm,
        #[cfg(any(feature = "all-plugins", feature = "plugin-rollups"))]
        rollups: Arc::clone(&rollups),
        #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
        notifications: Arc::clone(&notifications),
    });

    #[cfg(any(feature = "all-plugins", feature = "plugin-alerting"))]
    registry.register(notifications);

    #[cfg(any(feature = "all-plugins", feature = "plugin-rollups"))]
    registry.register(rollups);

    #[cfg(any(feature = "all-plugins", feature = "plugin-ltr"))]
    registry.register(Arc::new(quorix_plugins::LtrPluginRouter::new(ltr_engine)));

    #[cfg(any(feature = "all-plugins", feature = "plugin-relevance"))]
    registry.register(Arc::new(quorix_plugins::RelevancePluginRouter::default()));

    #[cfg(any(feature = "all-plugins", feature = "plugin-flow"))]
    registry.register(Arc::new(
        quorix_plugins::FlowFrameworkPluginRouter::in_memory_default(),
    ));

    #[cfg(any(feature = "all-plugins", feature = "plugin-geo"))]
    registry.register(Arc::new(quorix_plugins::GeospatialPluginRouter::default()));

    #[cfg(any(feature = "all-plugins", feature = "plugin-obs"))]
    registry.register(Arc::new(
        quorix_plugins::ObservabilityPluginRouter::default(),
    ));

    #[cfg(feature = "plugin-secana")]
    registry.register(Arc::new(
        quorix_plugins::SecurityAnalyticsPluginRouter::default(),
    ));

    #[cfg(any(feature = "all-plugins", feature = "plugin-wasm"))]
    registry.register(Arc::new(quorix_plugins::WasmHostPluginRouter::new()));

    registry
}

/// Creates the live ISM job-lock store shared with the live ISM engine.
pub(crate) fn live_ism_lock_store(clock: Arc<dyn QuorixClock>) -> Arc<InMemoryJobLockStore> {
    Arc::new(InMemoryJobLockStore::new(clock))
}
