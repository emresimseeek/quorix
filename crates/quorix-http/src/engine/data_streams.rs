use super::*;

impl SingleNodeEngine {
    /// Creates a new data stream backed by a matching composable `_index_template` with
    /// `data_stream: Some(...)`.
    pub fn create_data_stream(&self, name: &str) -> QuorixResult<Arc<DataStreamMetadata>> {
        if name.chars().any(char::is_uppercase) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("data_stream [{name}] must be lowercase"),
            });
        }
        validate_index_name(name)?;
        let now_u64 = self.clock.now_unix_ms();
        let now_ms = i64::try_from(now_u64).unwrap_or(i64::MAX);
        let state = self.store.current_state();
        if state.data_stream(name).is_some() {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "data_stream".to_owned(),
                resource_id: name.to_owned(),
                index_uuid: None,
                reason: format!("data_stream [{name}] already exists"),
            });
        }
        let (resolved, ds_spec) = validate_data_stream_template(&state, name)?;
        let timestamp_field = ds_spec
            .timestamp_field
            .clone()
            .unwrap_or_else(|| quorix_common::DEFAULT_DATA_STREAM_TIMESTAMP_FIELD.to_owned());
        let merged_body = merge_create_index_body(&resolved, b"")?;
        let mut mapping = parse_create_index_mapping_from_template(name, &merged_body)?;
        ensure_timestamp_field_mapping(&mut mapping, &timestamp_field);
        let mut settings =
            parse_create_settings_lenient_at(&merged_body, self.default_replicas(), now_u64)?;
        quorix_index::resolve_field_similarities(
            name,
            mapping.fields.values_mut(),
            &settings.extra,
        )?;
        settings
            .extra
            .insert("index.hidden".to_owned(), "true".to_owned());
        let backing_name = format_backing_index_name(name, now_ms, 1);
        let backing_uuid = fresh_uuid();
        let ds_meta = DataStreamMetadata {
            name: name.to_owned(),
            timestamp_field,
            generation: 1,
            backing_indices: vec![backing_name.clone()],
            template: resolved.source_name.unwrap_or_default(),
            hidden: ds_spec.hidden,
            allow_custom_routing: ds_spec.allow_custom_routing,
            created_at_ms: now_ms,
        };
        let delta = if self.should_split_here(settings.number_of_shards) {
            ClusterStateDelta::CreateSplitDataStream {
                data_stream: ds_meta,
                backing_uuid,
                settings,
                mapping,
                primary_terms: Vec::new(),
            }
        } else {
            ClusterStateDelta::CreateDataStream {
                data_stream: ds_meta,
                backing_uuid,
                settings,
                mapping,
                shards: Vec::new(),
                primary_terms: Vec::new(),
            }
        };
        self.store
            .apply_delta_sync(delta)
            .map_err(normalize_mapping_limit_error)?;
        self.apply_cluster_state()?;
        self.store
            .current_state()
            .data_stream(name)
            .cloned()
            .ok_or_else(|| internal("created data stream missing from cluster state"))
    }

    /// Lists data streams matching an optional comma-separated wildcard pattern.
    #[must_use]
    pub fn get_data_streams(&self, pattern: Option<&str>) -> Vec<Arc<DataStreamMetadata>> {
        let state = self.store.current_state();
        let mut out: Vec<Arc<DataStreamMetadata>> = state
            .data_streams
            .values()
            .filter(|ds| matches_ds_pattern(&ds.name, pattern))
            .cloned()
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Deletes a data stream and all of its backing indices atomically.
    pub fn delete_data_stream(&self, name: &str) -> QuorixResult<()> {
        let state = self.store.current_state();
        if state.data_stream(name).is_none() {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "data_stream".to_owned(),
                resource_id: name.to_owned(),
                reason: format!("no such data stream [{name}]"),
            });
        }
        self.store
            .apply_delta_sync(ClusterStateDelta::DeleteDataStream {
                name: name.to_owned(),
            })?;
        self.apply_cluster_state()
    }

    /// Computes stats for all data streams matching `pattern`.
    #[must_use]
    pub fn data_stream_stats(&self, pattern: Option<&str>) -> Vec<DataStreamStats> {
        let streams = self.get_data_streams(pattern);
        let indices = self.indices.read().unwrap_or_else(|p| p.into_inner());
        streams
            .into_iter()
            .map(|ds| {
                let mut store_size_bytes = 0u64;
                let mut max_ts: Option<i64> = None;
                for backing in &ds.backing_indices {
                    if let Some(units) = indices.get(backing) {
                        for shard in units {
                            let st = Self::lock(shard);
                            store_size_bytes =
                                store_size_bytes.saturating_add(st.store_size_bytes());
                            drop(st);
                            if let Some(ts) =
                                Self::max_timestamp_of_shard(shard, &ds.timestamp_field)
                            {
                                max_ts = Some(max_ts.map_or(ts, |cur| cur.max(ts)));
                            }
                        }
                    }
                }
                DataStreamStats {
                    name: ds.name.clone(),
                    backing_indices: ds.backing_indices.len(),
                    store_size_bytes,
                    maximum_timestamp: max_ts.unwrap_or(0),
                }
            })
            .collect()
    }

    /// Atomically executes `POST /{target}/_rollover` (or `/{target}/_rollover/{new_index}`) on
    /// either a data stream or a write alias (`is_write_index: true`).
    pub fn rollover(
        &self,
        target: &str,
        explicit_new_index: Option<&str>,
        conditions: &RolloverConditions,
        body: &[u8],
        dry_run: bool,
    ) -> QuorixResult<RolloverOutcome> {
        self.rollover_with_runtime(
            target,
            explicit_new_index,
            conditions,
            body,
            dry_run,
            tokio::runtime::Handle::try_current().ok(),
        )
    }

    pub(crate) fn rollover_with_runtime(
        &self,
        target: &str,
        explicit_new_index: Option<&str>,
        conditions: &RolloverConditions,
        body: &[u8],
        dry_run: bool,
        runtime: Option<tokio::runtime::Handle>,
    ) -> QuorixResult<RolloverOutcome> {
        const ROLLOVER_STATS_WAIT: Duration = Duration::from_secs(30);
        let now_u64 = self.clock.now_unix_ms();
        let now_ms = i64::try_from(now_u64).unwrap_or(i64::MAX);
        let state = self.store.current_state();

        // Case 1: Data stream rollover (CAS-fenced on `generation`).
        if let Some(ds) = state.data_stream(target).cloned() {
            let old_index = ds
                .current_write_index()
                .ok_or_else(|| internal("data stream has no backing indices"))?
                .to_owned();
            let old_created_at_ms = state
                .index_by_name(&old_index)
                .and_then(|meta| index_created_at_ms(meta))
                .unwrap_or(ds.created_at_ms);
            let expected_generation = ds.generation;
            let new_backing_index =
                format_backing_index_name(&ds.name, now_ms, expected_generation.saturating_add(1));
            let stats = if conditions.needs_shard_stats() {
                self.collect_rollover_stats_with_deadline(
                    &old_index,
                    old_created_at_ms,
                    now_ms,
                    Instant::now() + ROLLOVER_STATS_WAIT,
                    runtime.as_ref(),
                )?
            } else {
                RolloverIndexStats {
                    age_ms: age_since_ms(old_created_at_ms, now_ms),
                    ..RolloverIndexStats::default()
                }
            };
            let eval = evaluate_rollover_conditions(conditions, &stats);
            if !eval.should_rollover || dry_run {
                return Ok(RolloverOutcome {
                    acknowledged: false,
                    shards_acknowledged: false,
                    old_index,
                    new_index: new_backing_index,
                    rolled_over: false,
                    dry_run,
                    conditions: eval.conditions,
                });
            }

            let resolved = resolve_template(&state, &ds.name);
            let has_body = !body.iter().all(u8::is_ascii_whitespace);
            if resolved.is_some() && has_body {
                parse_create_index_mapping(&new_backing_index, body)?;
                parse_create_settings_at(body, self.default_replicas(), now_u64)?;
            }
            let merged_body = match &resolved {
                Some(tpl) => merge_create_index_body(tpl, body)?,
                None => body.to_vec(),
            };
            let (mut mapping, mut settings) = if resolved.is_some() {
                (
                    parse_create_index_mapping_from_template(&new_backing_index, &merged_body)?,
                    parse_create_settings_lenient_at(
                        &merged_body,
                        self.default_replicas(),
                        now_u64,
                    )?,
                )
            } else {
                (
                    parse_create_index_mapping(&new_backing_index, &merged_body)?,
                    parse_create_settings_at(&merged_body, self.default_replicas(), now_u64)?,
                )
            };
            ensure_timestamp_field_mapping(&mut mapping, &ds.timestamp_field);
            quorix_index::resolve_field_similarities(
                &new_backing_index,
                mapping.fields.values_mut(),
                &settings.extra,
            )?;
            settings
                .extra
                .insert("index.hidden".to_owned(), "true".to_owned());
            let new_backing_uuid = fresh_uuid();

            // The generation check inside the state change fences writers of the old backing
            // index; no engine lock is held while the change travels through the cluster.
            let delta = if self.should_split_here(settings.number_of_shards) {
                ClusterStateDelta::RolloverSplitDataStream {
                    name: ds.name.clone(),
                    expected_generation,
                    new_backing_index: new_backing_index.clone(),
                    new_backing_uuid,
                    settings,
                    mapping,
                    primary_terms: Vec::new(),
                }
            } else {
                ClusterStateDelta::RolloverDataStream {
                    name: ds.name.clone(),
                    expected_generation,
                    new_backing_index: new_backing_index.clone(),
                    new_backing_uuid,
                    settings,
                    mapping,
                    shards: Vec::new(),
                    primary_terms: Vec::new(),
                }
            };
            self.store
                .apply_delta_sync(delta)
                .map_err(normalize_mapping_limit_error)?;
            self.apply_cluster_state()?;
            self.record_rollover(&old_index, target, now_ms, &eval.conditions);

            return Ok(RolloverOutcome {
                acknowledged: true,
                shards_acknowledged: true,
                old_index,
                new_index: new_backing_index,
                rolled_over: true,
                dry_run: false,
                conditions: eval.conditions,
            });
        }

        // Case 2: Write alias rollover (`is_write_index: true`).
        if let Some(bindings) = state.alias(target).cloned() {
            let Some(old_index) = state.write_index_for_alias(target).map(str::to_owned) else {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "rollover target [{target}] does not have a single write index defined"
                    ),
                });
            };
            let new_index = match explicit_new_index {
                Some(explicit) => explicit.to_owned(),
                None => format_rollover_alias_index_name(&old_index)?,
            };
            validate_index_name(&new_index)?;
            if let Some(existing) = state.index_by_name(&new_index) {
                return Err(QuorixError::ResourceAlreadyExists {
                    reason: format!("index [{new_index}/{}] already exists", existing.uuid),
                    resource_type: "index_or_alias".to_owned(),
                    resource_id: new_index.clone(),
                    index_uuid: Some(existing.uuid.to_string()),
                });
            }
            let old_created_at_ms = state
                .index_by_name(&old_index)
                .and_then(|meta| index_created_at_ms(meta))
                .unwrap_or(now_ms);
            let stats = if conditions.needs_shard_stats() {
                self.collect_rollover_stats_with_deadline(
                    &old_index,
                    old_created_at_ms,
                    now_ms,
                    Instant::now() + ROLLOVER_STATS_WAIT,
                    runtime.as_ref(),
                )?
            } else {
                RolloverIndexStats {
                    age_ms: age_since_ms(old_created_at_ms, now_ms),
                    ..RolloverIndexStats::default()
                }
            };
            let eval = evaluate_rollover_conditions(conditions, &stats);
            if !eval.should_rollover || dry_run {
                return Ok(RolloverOutcome {
                    acknowledged: false,
                    shards_acknowledged: false,
                    old_index,
                    new_index,
                    rolled_over: false,
                    dry_run,
                    conditions: eval.conditions,
                });
            }

            // Create new target index and atomically swap `is_write_index`.
            self.create_index(&new_index, body)?;
            let old_def = bindings.get(&old_index).cloned().unwrap_or_default();
            let explicit_write = old_def.is_write_index == Some(true);
            let mut new_def = old_def.clone();
            let mut actions = Vec::with_capacity(2);
            if explicit_write {
                let mut kept = old_def;
                kept.is_write_index = Some(false);
                actions.push(AliasAction::Add {
                    index: old_index.clone(),
                    alias: target.to_owned(),
                    definition: kept,
                });
                new_def.is_write_index = Some(true);
            } else {
                // Without an explicit write index the alias moves to the new index.
                actions.push(AliasAction::Remove {
                    index: old_index.clone(),
                    alias: target.to_owned(),
                });
            }
            actions.push(AliasAction::Add {
                index: new_index.clone(),
                alias: target.to_owned(),
                definition: new_def,
            });
            self.update_aliases(actions)?;
            self.record_rollover(&old_index, target, now_ms, &eval.conditions);
            return Ok(RolloverOutcome {
                acknowledged: true,
                shards_acknowledged: true,
                old_index,
                new_index,
                rolled_over: true,
                dry_run: false,
                conditions: eval.conditions,
            });
        }

        if state.index_by_name(target).is_some() {
            return Err(QuorixError::IllegalArgument {
                reason: "rollover target is a [concrete index] but one of [alias,data_stream] was expected"
                    .to_owned(),
            });
        }
        Err(QuorixError::IllegalArgument {
            reason: format!("rollover target [{target}] does not exist"),
        })
    }

    pub(super) fn wait_for_state_version_blocking(
        store: &EngineMetadataStore,
        version: u64,
        timeout: Duration,
        runtime: Option<&tokio::runtime::Handle>,
    ) -> bool {
        let Some(runtime) = runtime else {
            return false;
        };
        let fut = store.wait_for_state_version(version, timeout);
        let res = match tokio::runtime::Handle::try_current() {
            Ok(_) if runtime.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(|| runtime.block_on(fut))
            }
            Ok(_) => return false,
            Err(_) => runtime.block_on(fut),
        };
        res.is_ok()
    }

    /// Keeps the rollover in the metadata of the index that was rolled away from. The rollover
    /// itself is done by then, so a failure here only loses the record.
    pub(super) fn record_rollover(
        &self,
        old_index: &str,
        alias: &str,
        time_ms: i64,
        conditions: &BTreeMap<String, bool>,
    ) {
        let Some(meta) = self.store.current_state().index_by_name(old_index).cloned() else {
            return;
        };
        let (key, value) = crate::rollover_info::entry(alias, time_ms, conditions);
        let update = IndexSettingsUpdate {
            extra: BTreeMap::from([(key, Some(value))]),
            ..IndexSettingsUpdate::default()
        };
        let _ = self.apply_settings_update(old_index, meta, update);
    }

    #[cfg(test)]
    pub(super) fn collect_rollover_stats(
        &self,
        index_name: &str,
        created_at_ms: i64,
        now_ms: i64,
    ) -> QuorixResult<RolloverIndexStats> {
        self.collect_rollover_stats_with_deadline(
            index_name,
            created_at_ms,
            now_ms,
            Instant::now() + Duration::from_secs(30),
            None,
        )
    }

    pub(super) fn collect_rollover_stats_with_deadline(
        &self,
        index_name: &str,
        created_at_ms: i64,
        now_ms: i64,
        deadline: Instant,
        runtime: Option<&tokio::runtime::Handle>,
    ) -> QuorixResult<RolloverIndexStats> {
        let age_ms = u64::try_from(now_ms.saturating_sub(created_at_ms).max(0)).unwrap_or(0);
        loop {
            let state = self.store.current_state();
            let observed_version = state.state_version;
            match self.collect_rollover_stats_once(&state, index_name, age_ms, deadline) {
                Ok(stats) => return Ok(stats),
                Err(err) => {
                    let is_missing_primary = matches!(
                        err,
                        crate::engine_state::PrimaryStatsError::MissingPrimary(_)
                    );
                    let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                        return Err(err.into_error());
                    };
                    if remaining.is_zero() {
                        return Err(err.into_error());
                    }
                    if self.store.current_state().state_version > observed_version {
                        continue;
                    }
                    if is_missing_primary
                        && Self::wait_for_state_version_blocking(
                            &self.store,
                            observed_version.saturating_add(1),
                            remaining,
                            runtime,
                        )
                    {
                        continue;
                    }
                    return Err(err.into_error());
                }
            }
        }
    }

    pub(super) fn collect_rollover_stats_once(
        &self,
        state: &ClusterState,
        index_name: &str,
        age_ms: u64,
        deadline: Instant,
    ) -> Result<RolloverIndexStats, crate::engine_state::PrimaryStatsError> {
        let mut expected_split_units = None;
        if self.cluster().is_clustered()
            && let Some(meta) = state.index_by_name(index_name)
        {
            if let Some((shard, _)) = meta
                .unit_allocations()
                .find(|(_, alloc)| alloc.primary.is_none())
            {
                return Err(crate::engine_state::PrimaryStatsError::MissingPrimary(
                    QuorixError::ServiceUnavailable {
                        reason: format!(
                            "rollover stats for [{index_name}] are incomplete: missing primary shard [{shard}]"
                        ),
                    },
                ));
            }
            let me = self.cluster().local_node_id();
            let all_primaries_local = meta
                .unit_allocations()
                .all(|(_, alloc)| alloc.primary.as_ref() == Some(&me));
            if !all_primaries_local {
                let remaining = deadline
                    .checked_duration_since(Instant::now())
                    .filter(|d| !d.is_zero())
                    .ok_or_else(|| {
                        crate::engine_state::PrimaryStatsError::Other(
                            QuorixError::ServiceUnavailable {
                                reason: format!(
                                    "rollover stats for [{index_name}] timed out before reading primary shard stats"
                                ),
                            },
                        )
                    })?;
                let expected_shards = if meta.is_split() {
                    meta.unit_count()
                } else {
                    meta.settings.number_of_shards
                };
                let (docs, size_bytes, max_primary_shard_size_bytes) = self
                    .hooks
                    .primary_stats()
                    .primary_shard_stats_with_timeout(
                    self,
                    index_name,
                    expected_shards,
                    remaining,
                )?;
                return Ok(RolloverIndexStats {
                    age_ms,
                    docs,
                    size_bytes,
                    max_primary_shard_size_bytes,
                });
            }
            expected_split_units = meta.is_split().then_some(meta.unit_count());
        }
        let index_known_in_state = state.index_by_name(index_name).is_some();
        let units = self.shard_units(index_name).map_err(|err| {
            if self.cluster().is_clustered()
                && index_known_in_state
                && matches!(err, QuorixError::IndexNotFound { .. })
            {
                crate::engine_state::PrimaryStatsError::MissingPrimary(err)
            } else {
                crate::engine_state::PrimaryStatsError::Other(err)
            }
        })?;
        if let Some(expected) = expected_split_units
            && units.len() != expected as usize
        {
            return Err(crate::engine_state::PrimaryStatsError::MissingPrimary(
                QuorixError::ServiceUnavailable {
                    reason: format!(
                        "rollover stats for [{index_name}] are incomplete: expected {expected} local primary shard(s), found {}",
                        units.len()
                    ),
                },
            ));
        }
        let mut docs = 0u64;
        let mut size_bytes = 0u64;
        let mut max_unit_bytes = 0u64;
        let mut num_shards = 1u64;
        let mut multi_unit = false;
        for (idx, shard) in units.iter().enumerate() {
            let st = Self::lock(shard);
            docs = docs.saturating_add(Self::rollover_doc_count(shard, &st));
            size_bytes = size_bytes.saturating_add(st.store_size_bytes());
            max_unit_bytes = max_unit_bytes.max(st.store_size_bytes());
            if idx == 0 {
                num_shards = u64::from(st.metadata.settings.number_of_shards.max(1));
                multi_unit = self.unit_count_for(&st.metadata) > 1;
            }
        }
        let max_primary_shard_size_bytes = if multi_unit {
            max_unit_bytes
        } else {
            size_bytes / num_shards
        };
        Ok(RolloverIndexStats {
            age_ms,
            docs,
            size_bytes,
            max_primary_shard_size_bytes,
        })
    }

    /// Number of documents the index holds for rollover conditions: the live documents of the
    /// published segments, plus flushed-but-unpublished segments (excluding any already published
    /// so promotion never double-counts), plus live version map entries not already located in
    /// those segments, minus tombstones that supersede documents in either segment set.
    /// Delete tombstone entries are not documents and do not count.
    pub(super) fn rollover_doc_count(shard: &IndexShard, state: &ShardState) -> u64 {
        let vmap = shard.pool.live_version_map();
        let privilege = quorix_common::InternalSystemPrivilege::acquire_audited_internal(
            "quorix-http engine stats",
        );
        // Hold read locks on all version-map stripes so no retirement can slip between reading
        // `flushed`/`readers` and counting remaining live entries.
        vmap.with_locked_counts(|counts| {
            let flushed = shard.readers.flushed_snapshot();
            let published = shard.readers.snapshot();
            let mut published_ulids = HashSet::with_capacity(published.len());
            let mut searchable_live = 0u64;
            for reader in published.iter() {
                published_ulids.insert(reader.segment_ulid());
                searchable_live += reader.live_root_doc_count(&privilege);
            }
            let mut flushed_ulids = HashSet::with_capacity(flushed.len());
            let mut flushed_docs = 0u64;
            for reader in flushed.iter() {
                let ulid = reader.segment_ulid();
                if published_ulids.contains(&ulid) {
                    continue;
                }
                flushed_ulids.insert(ulid);
                flushed_docs += reader.live_root_doc_count(&privilege);
            }
            let in_counted = |ulid: SegmentUlid| {
                published_ulids.contains(&ulid) || flushed_ulids.contains(&ulid)
            };
            let unpublished = counts.live_len_excluding(in_counted) as u64;
            let superseded = vmap.tombstone_count_in(in_counted) as u64;
            searchable_live
                .saturating_add(flushed_docs)
                .saturating_add(unpublished)
                .saturating_sub(superseded)
                .max(state.pending.len() as u64)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollover_doc_count_ignores_tombstones_and_superseded_documents() {
        let engine = engine();
        for i in 0..10 {
            engine
                .index_doc(
                    "t",
                    Some(&format!("d-{i}")),
                    br#"{"title":"x"}"#,
                    &WriteOptions::default(),
                )
                .expect("index");
        }
        engine.refresh_index("t").expect("refresh");
        let docs = |engine: &SingleNodeEngine| {
            engine
                .collect_rollover_stats("t", 0, 0)
                .expect("stats")
                .docs
        };
        assert_eq!(docs(&engine), 10);

        // Deleting five published documents leaves five tombstone entries in the version map.
        for i in 0..5 {
            engine
                .delete_doc("t", &format!("d-{i}"), &WriteOptions::default())
                .expect("delete");
        }
        assert_eq!(docs(&engine), 5, "pending deletes are not documents");
        engine.refresh_index("t").expect("refresh");
        assert_eq!(docs(&engine), 5, "tombstone entries are not documents");

        // Overwriting published documents must not count both versions.
        for i in 5..8 {
            engine
                .index_doc(
                    "t",
                    Some(&format!("d-{i}")),
                    br#"{"title":"y"}"#,
                    &WriteOptions::default(),
                )
                .expect("overwrite");
        }
        assert_eq!(docs(&engine), 5);
        engine.refresh_index("t").expect("refresh");
        assert_eq!(docs(&engine), 5);
    }

    #[test]
    fn rollover_stats_retries_on_newer_state_and_skips_stats_without_conditions() {
        use std::collections::VecDeque;
        use std::sync::mpsc;

        use crate::cluster_service::{ClusterService, NodeHttpRequest, NodeHttpResponse};
        use quorix_common::{BoxFuture, ClusterNode, ClusterState, MetadataStore, NodeId};

        struct ControlledStore {
            state: Mutex<Arc<ClusterState>>,
            tx: tokio::sync::watch::Sender<u64>,
        }

        impl ControlledStore {
            fn new(initial: ClusterState) -> Arc<Self> {
                let (tx, _) = tokio::sync::watch::channel(initial.state_version);
                Arc::new(Self {
                    state: Mutex::new(Arc::new(initial)),
                    tx,
                })
            }
        }

        impl MetadataStore for ControlledStore {
            fn current_state(&self) -> Arc<ClusterState> {
                Arc::clone(&self.state.lock().unwrap_or_else(|p| p.into_inner()))
            }

            fn last_leader_contact_ms(&self) -> u64 {
                0
            }

            fn wait_for_security_epoch(
                &self,
                _epoch: u64,
                _timeout: Duration,
            ) -> BoxFuture<'_, QuorixResult<()>> {
                Box::pin(std::future::ready(Ok(())))
            }

            fn apply_delta(
                &self,
                delta: ClusterStateDelta,
            ) -> BoxFuture<'_, QuorixResult<ApplyOutcome>> {
                let res = self.apply_delta_sync(delta);
                Box::pin(std::future::ready(res))
            }

            fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
                self.tx.subscribe()
            }
        }

        impl SyncMetadataStore for ControlledStore {
            fn apply_delta_sync(&self, delta: ClusterStateDelta) -> QuorixResult<ApplyOutcome> {
                let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let applied = guard.apply_delta_pure(delta)?;
                let version = applied.next_state.state_version;
                *guard = Arc::new(applied.next_state);
                let _ = self.tx.send(version);
                Ok(applied.outcome)
            }
        }

        type ReplyFn = Box<dyn FnOnce() -> QuorixResult<NodeHttpResponse> + Send>;

        struct ScriptedCluster {
            me: NodeId,
            calls: AtomicUsize,
            replies: Mutex<VecDeque<ReplyFn>>,
        }

        impl ClusterService for ScriptedCluster {
            fn local_node_id(&self) -> NodeId {
                self.me.clone()
            }

            fn cluster_manager(&self) -> Option<NodeId> {
                Some(self.me.clone())
            }

            fn is_clustered(&self) -> bool {
                true
            }

            fn node_http(
                &self,
                _node: &quorix_common::NodeId,
                _request: NodeHttpRequest,
            ) -> BoxFuture<'_, QuorixResult<NodeHttpResponse>> {
                Box::pin(std::future::ready(Err(QuorixError::ServiceUnavailable {
                    reason: "unexpected node_http".to_owned(),
                })))
            }

            fn job_http(
                &self,
                node: Option<&NodeId>,
                _request: NodeHttpRequest,
            ) -> QuorixResult<NodeHttpResponse> {
                assert!(node.is_none(), "expected routed stats request");
                self.calls.fetch_add(1, Ordering::Relaxed);
                let reply = self
                    .replies
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .pop_front()
                    .expect("scripted reply");
                reply()
            }
        }

        let json_resp = |status: u16, body: &str| {
            Ok(NodeHttpResponse {
                status,
                headers: vec![("content-type".to_owned(), "application/json".to_owned())],
                body: Bytes::from(body.to_owned()),
            })
        };

        let mk_node = |id: &NodeId, raft_id: u64, roles: Vec<&str>| ClusterNode {
            id: id.clone(),
            raft_id,
            name: id.as_str().to_owned(),
            control_addr: "127.0.0.1:1".to_owned(),
            data_addr: "127.0.0.1:2".to_owned(),
            http_addr: "127.0.0.1:3".to_owned(),
            roles: roles.into_iter().map(str::to_owned).collect(),
            version: "1.0.7".to_owned(),
            attributes: BTreeMap::new(),
            present: true,
            placement_version: quorix_common::HISTORY_PLACEMENT_VERSION,
            process_id: id.as_str().to_owned(),
        };

        let node_a: NodeId = "node-a".parse().expect("id");
        let node_b: NodeId = "node-b".parse().expect("id");
        let node_c: NodeId = "node-c".parse().expect("id");
        let raw_store = ControlledStore::new(ClusterState::empty(fresh_uuid(), "rollover-test"));
        let store =
            EngineMetadataStore::from_sync(Arc::clone(&raw_store) as Arc<dyn SyncMetadataStore>);
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk_node(&node_a, 1, vec!["data", "cluster_manager"]),
            })
            .expect("join a");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk_node(&node_b, 2, vec!["data", "cluster_manager"]),
            })
            .expect("join b");
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk_node(&node_c, 3, vec!["cluster_manager"]),
            })
            .expect("join c");
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: 1,
                nodes: vec![node_a.clone(), node_b.clone(), node_c.clone()],
            })
            .expect("placement v1");
        for (id, raft_id, roles) in [
            (&node_a, 1, vec!["data", "cluster_manager"]),
            (&node_b, 2, vec!["data", "cluster_manager"]),
            (&node_c, 3, vec!["cluster_manager"]),
        ] {
            store
                .apply_delta_sync(ClusterStateDelta::NodeJoined {
                    node: mk_node(id, raft_id, roles),
                })
                .expect("rejoin v4");
        }
        store
            .apply_delta_sync(ClusterStateDelta::SetPlacementVersion {
                version: quorix_common::HISTORY_PLACEMENT_VERSION,
                nodes: vec![node_a.clone(), node_b.clone(), node_c.clone()],
            })
            .expect("placement v4");

        let pools = Arc::new(ThreadPoolRegistry::with_default_for_cores(2).expect("pools"));
        let engine = SingleNodeEngine::with_engine_store_and_persistence(
            Arc::clone(&store),
            pools,
            DEFAULT_INDEXING_BUFFER_BYTES,
            None,
        )
        .expect("engine");
        let cluster = Arc::new(ScriptedCluster {
            me: node_c.clone(),
            calls: AtomicUsize::new(0),
            replies: Mutex::new(VecDeque::new()),
        });
        engine.set_cluster(Arc::clone(&cluster) as Arc<dyn ClusterService>);

        engine
            .put_index_template(quorix_common::IndexTemplate {
                name: "logs-tpl".to_owned(),
                index_patterns: vec!["logs*".to_owned()],
                priority: 1,
                composed_of: Vec::new(),
                template: quorix_common::TemplateBody {
                    settings_json: Some(
                        r#"{"number_of_shards":1,"number_of_replicas":0}"#.to_owned(),
                    ),
                    mappings_json: Some(
                        r#"{"properties":{"@timestamp":{"type":"date"}}}"#.to_owned(),
                    ),
                    aliases: BTreeMap::new(),
                },
                version: None,
                meta_json: None,
                allow_auto_create: None,
                data_stream: Some(quorix_common::DataStreamSpec::default()),
            })
            .expect("template");
        engine.create_data_stream("logs").expect("create stream");

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_time()
            .build()
            .expect("runtime");

        // 1. max_age-only and unconditional rollovers skip shard stats completely.
        cluster.replies.lock().unwrap().push_back(Box::new(move || {
            Err(QuorixError::ServiceUnavailable {
                reason: "should not be called".to_owned(),
            })
        }));
        let age_only = RolloverConditions {
            max_age: Some(("1h".to_owned(), 3_600_000)),
            ..RolloverConditions::default()
        };
        let dry = engine
            .rollover_with_runtime(
                "logs",
                None,
                &age_only,
                b"",
                true,
                Some(rt.handle().clone()),
            )
            .expect("max_age dry_run");
        assert!(!dry.rolled_over);
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 0);
        let unconditional = engine
            .rollover_with_runtime(
                "logs",
                None,
                &RolloverConditions::default(),
                b"",
                false,
                Some(rt.handle().clone()),
            )
            .expect("unconditional rollover");
        assert!(unconditional.rolled_over);
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            store
                .current_state()
                .data_stream("logs")
                .unwrap()
                .generation,
            2
        );
        cluster.replies.lock().unwrap().clear();

        // 2. State already moved to a new primary while the first stats call was in flight.
        let ds_now = store.current_state().data_stream("logs").unwrap().clone();
        let gen2_name = ds_now.current_write_index().unwrap().to_owned();
        let gen2_meta = store
            .current_state()
            .index_by_name(&gen2_name)
            .unwrap()
            .clone();
        let gen2_primary = gen2_meta.allocation.primary.clone().expect("primary");
        let gen2_other = if gen2_primary == node_a {
            node_b.clone()
        } else {
            node_a.clone()
        };
        {
            let store = Arc::clone(&store);
            let gen2_uuid = gen2_meta.uuid;
            let gen2_primary = gen2_primary.clone();
            let gen2_other = gen2_other.clone();
            cluster.replies.lock().unwrap().push_back(Box::new(move || {
                store
                    .apply_delta_sync(ClusterStateDelta::NodeLeft {
                        node_id: gen2_primary,
                    })
                    .expect("primary left");
                store
                    .apply_delta_sync(ClusterStateDelta::AllocatePrimary {
                        index_uuid: gen2_uuid,
                        shard: 0,
                        node_id: gen2_other,
                        empty: true,
                        accept_data_loss: true,
                        defer_replicas: false,
                    })
                    .expect("allocate new primary");
                json_resp(
                    200,
                    r#"{"_shards":{"total":0,"successful":0,"failed":0},"indices":{}}"#,
                )
            }));
        }
        let gen2_ok_body = format!(
            r#"{{"_shards":{{"total":1,"successful":1,"failed":0}},"indices":{{"{gen2_name}":{{"shards":{{"0":[{{"routing":{{"primary":true}},"docs":{{"count":2}},"store":{{"size_in_bytes":120}}}}]}}}}}}}}"#
        );
        cluster
            .replies
            .lock()
            .unwrap()
            .push_back(Box::new(move || json_resp(200, &gen2_ok_body)));
        let max_docs_2 = RolloverConditions {
            max_docs: Some(2),
            ..RolloverConditions::default()
        };
        let rolled2 = engine
            .rollover_with_runtime(
                "logs",
                None,
                &max_docs_2,
                b"",
                false,
                Some(rt.handle().clone()),
            )
            .expect("retry after in-flight state move");
        assert!(rolled2.rolled_over);
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 2);
        assert_eq!(
            store
                .current_state()
                .data_stream("logs")
                .unwrap()
                .generation,
            3
        );

        // 3. Peer answered without primary before this node saw the newer state; waits on watch
        //    and ignores the misleading non-primary doc count (999).
        let gen3_name = store
            .current_state()
            .data_stream("logs")
            .unwrap()
            .current_write_index()
            .unwrap()
            .to_owned();
        let (entered_tx, entered_rx) = mpsc::channel();
        let stale_body = format!(
            r#"{{"_shards":{{"total":1,"successful":1,"failed":0}},"indices":{{"{gen3_name}":{{"shards":{{"0":[{{"routing":{{"primary":false}},"docs":{{"count":999}},"store":{{"size_in_bytes":999}}}}]}}}}}}}}"#
        );
        let gen3_low_body = format!(
            r#"{{"_shards":{{"total":1,"successful":1,"failed":0}},"indices":{{"{gen3_name}":{{"shards":{{"0":[{{"routing":{{"primary":true}},"docs":{{"count":1}},"store":{{"size_in_bytes":50}}}}]}}}}}}}}"#
        );
        cluster.replies.lock().unwrap().push_back(Box::new(move || {
            let _ = entered_tx.send(());
            json_resp(200, &stale_body)
        }));
        cluster
            .replies
            .lock()
            .unwrap()
            .push_back(Box::new(move || json_resp(200, &gen3_low_body)));
        let engine_bg = Arc::clone(&engine);
        let handle = rt.handle().clone();
        let cond_bg = max_docs_2.clone();
        let waiter = std::thread::spawn(move || {
            engine_bg.rollover_with_runtime("logs", None, &cond_bg, b"", false, Some(handle))
        });
        entered_rx.recv().expect("first stats call entered");
        let gen2_primary_raft = if gen2_primary == node_a { 1 } else { 2 };
        store
            .apply_delta_sync(ClusterStateDelta::NodeJoined {
                node: mk_node(
                    &gen2_primary,
                    gen2_primary_raft,
                    vec!["data", "cluster_manager"],
                ),
            })
            .expect("advance cluster state");
        let gen3_outcome = waiter.join().expect("join").expect("wait retry outcome");
        assert!(
            !gen3_outcome.rolled_over,
            "must judge max_docs from the real primary (1), not stale non-primary (999)"
        );
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 4);
        assert_eq!(
            store
                .current_state()
                .data_stream("logs")
                .unwrap()
                .generation,
            3
        );

        // 4. Concurrent rollover during stats retry must not roll over twice.
        {
            let store = Arc::clone(&store);
            let gen3_name = gen3_name.clone();
            cluster.replies.lock().unwrap().push_back(Box::new(move || {
                store
                    .apply_delta_sync(ClusterStateDelta::RolloverDataStream {
                        name: "logs".to_owned(),
                        expected_generation: 3,
                        new_backing_index: ".ds-logs-2026.12.25-000004".to_owned(),
                        new_backing_uuid: fresh_uuid(),
                        settings: IndexSettings {
                            number_of_shards: 1,
                            number_of_replicas: 0,
                            ..IndexSettings::default()
                        },
                        mapping: IndexMapping::default(),
                        shards: Vec::new(),
                        primary_terms: Vec::new(),
                    })
                    .expect("concurrent rollover");
                json_resp(
                    200,
                    r#"{"_shards":{"total":0,"successful":0,"failed":0},"indices":{}}"#,
                )
            }));
            let _ = gen3_name;
        }
        let gen3_high_body = format!(
            r#"{{"_shards":{{"total":1,"successful":1,"failed":0}},"indices":{{"{gen3_name}":{{"shards":{{"0":[{{"routing":{{"primary":true}},"docs":{{"count":2}},"store":{{"size_in_bytes":120}}}}]}}}}}}}}"#
        );
        cluster
            .replies
            .lock()
            .unwrap()
            .push_back(Box::new(move || json_resp(200, &gen3_high_body)));
        let conflict = engine.rollover_with_runtime(
            "logs",
            None,
            &max_docs_2,
            b"",
            false,
            Some(rt.handle().clone()),
        );
        assert!(conflict.is_err(), "expected generation conflict");
        assert_eq!(
            store
                .current_state()
                .data_stream("logs")
                .unwrap()
                .generation,
            4
        );
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 6);

        // 5. Hard shard failure fails closed without retrying.
        cluster.replies.lock().unwrap().push_back(Box::new(move || {
            json_resp(
                200,
                r#"{"_shards":{"total":1,"successful":0,"failed":1,"failures":[{"shard":0}]}}"#,
            )
        }));
        let failed = engine.rollover_with_runtime(
            "logs",
            None,
            &max_docs_2,
            b"",
            false,
            Some(rt.handle().clone()),
        );
        assert!(matches!(
            failed,
            Err(QuorixError::ServiceUnavailable { .. })
        ));
        assert_eq!(cluster.calls.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn rollover_max_age_uses_write_index_creation_date_for_aliases_and_data_streams() {
        let engine = SingleNodeEngine::new().expect("engine");
        engine
            .create_index(
                "logs-000001",
                br#"{"settings":{"number_of_shards":1,"number_of_replicas":0},"aliases":{"logs":{"is_write_index":true}}}"#,
            )
            .expect("create alias index");

        // Fresh alias write index does not meet max_age either alone or alongside a doc condition.
        let age_1h = RolloverConditions {
            max_age: Some(("1h".to_owned(), 3_600_000)),
            ..RolloverConditions::default()
        };
        let age_and_docs = RolloverConditions {
            max_age: Some(("1h".to_owned(), 3_600_000)),
            max_docs: Some(1_000),
            ..RolloverConditions::default()
        };
        let fresh_dry_1 = engine
            .rollover("logs", None, &age_1h, b"", true)
            .expect("dry run fresh");
        assert_eq!(fresh_dry_1.conditions.get("[max_age: 1h]"), Some(&false));

        // Advancing the engine clock past max_age satisfies the condition in both stats and
        // non-stats paths.
        engine.ism_clock.advance_ms(3_600_000);
        let dry_old = engine
            .rollover("logs", None, &age_1h, b"", true)
            .expect("dry run old");
        assert_eq!(dry_old.conditions.get("[max_age: 1h]"), Some(&true));

        let rolled = engine
            .rollover("logs", None, &age_and_docs, b"", false)
            .expect("rollover old alias");
        assert!(rolled.rolled_over);
        assert_eq!(rolled.old_index, "logs-000001");
        assert_eq!(rolled.new_index, "logs-000002");
        assert_eq!(rolled.conditions.get("[max_age: 1h]"), Some(&true));
        assert_eq!(rolled.conditions.get("[max_docs: 1000]"), Some(&false));

        // The new write index starts with a fresh creation_date, so max_age is unmet again.
        let fresh_dry = engine
            .rollover("logs", None, &age_1h, b"", true)
            .expect("dry run new");
        assert_eq!(fresh_dry.old_index, "logs-000002");
        assert_eq!(fresh_dry.conditions.get("[max_age: 1h]"), Some(&false));
        let fresh_stats_dry = engine
            .rollover("logs", None, &age_and_docs, b"", true)
            .expect("dry run new with stats");
        assert_eq!(
            fresh_stats_dry.conditions.get("[max_age: 1h]"),
            Some(&false)
        );

        // Advancing the engine clock makes the fresh write index satisfy max_age.
        engine.ism_clock.advance_ms(3_600_000);
        let aged_dry = engine
            .rollover("logs", None, &age_1h, b"", true)
            .expect("dry run aged");
        assert_eq!(aged_dry.conditions.get("[max_age: 1h]"), Some(&true));

        // Data stream rollover measures max_age from the current write backing index, not the
        // data stream's original creation time.
        engine
            .put_index_template(quorix_common::IndexTemplate {
                name: "ds-age-tpl".to_owned(),
                index_patterns: vec!["ds-age*".to_owned()],
                priority: 10,
                composed_of: Vec::new(),
                template: quorix_common::TemplateBody {
                    settings_json: Some(
                        r#"{"number_of_shards":1,"number_of_replicas":0}"#.to_owned(),
                    ),
                    mappings_json: None,
                    aliases: BTreeMap::new(),
                },
                version: None,
                meta_json: None,
                allow_auto_create: None,
                data_stream: Some(quorix_common::DataStreamSpec::default()),
            })
            .expect("template");
        engine
            .create_data_stream("ds-age")
            .expect("create data stream");
        let ds_initial = engine
            .rollover("ds-age", None, &age_1h, b"", true)
            .expect("ds initial");
        assert_eq!(ds_initial.conditions.get("[max_age: 1h]"), Some(&false));
        engine.ism_clock.advance_ms(3_600_000);
        let ds_rolled = engine
            .rollover("ds-age", None, &age_1h, b"", false)
            .expect("ds rollover");
        assert!(ds_rolled.rolled_over);
        let ds_gen2 = engine
            .rollover("ds-age", None, &age_1h, b"", true)
            .expect("ds gen2 dry run");
        assert_eq!(ds_gen2.conditions.get("[max_age: 1h]"), Some(&false));
        let ds_gen2_stats = engine
            .rollover("ds-age", None, &age_and_docs, b"", true)
            .expect("ds gen2 dry run with stats");
        assert_eq!(ds_gen2_stats.conditions.get("[max_age: 1h]"), Some(&false));

        // Cloned index receives a fresh index.creation_date rather than copying the source's.
        engine
            .update_settings(
                "logs-000001",
                IndexSettingsUpdate::default().set_extra("index.blocks.write", "true"),
            )
            .expect("block writes");
        engine
            .clone_index("logs-000001", "logs-clone", b"")
            .expect("clone index");
        let state = engine.store.current_state();
        let src_created = index_created_at_ms(state.index_by_name("logs-000001").unwrap()).unwrap();
        let clone_created =
            index_created_at_ms(state.index_by_name("logs-clone").unwrap()).unwrap();
        assert!(
            clone_created > src_created,
            "clone creation_date {clone_created} must exceed source {src_created}"
        );
    }
}
