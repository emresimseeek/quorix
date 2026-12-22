//! Coarse Copy-on-Write cluster state backing [`crate::QuorixRaftStateMachine`] and
//! [`crate::OpenRaftMetadataStore`].
//!
//! Uses `Arc<hashbrown::HashMap<..., Arc<...>>>` (no `imbl` / `MPL-2.0`) paired with a flat
//! `Arc<[ShardRouting]>` routing table so single-index mutations only clone pointer maps while
//! readers receive lock-free `Arc<ClusterState>` snapshots via `ArcSwap::load_full()`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use hashbrown::HashMap as CoarseMap;
use quorix_common::{
    AliasAction, AliasDefinition, ApplyOutcome, ClusterState, ClusterStateDelta, ComponentTemplate,
    DataStreamMetadata, DocMappingGroup, FieldMapping, IndexMapping, IndexMetadata, IndexSettings,
    IndexSettingsUpdate, IndexTemplate, IndexUuid, IngestPipelineMetadata, LegacyIndexTemplate,
    MappingGroupRejection, MappingRejectionReason, NodeId, PrimaryTerm, PutMappingDelta,
    QuorixError, QuorixResult, ShardId, ShardRouting, ShardState, patterns_overlap, wildcard_match,
};
use serde::{Deserialize, Serialize};

/// Internal `RaftCommand::RawMetadata` op identifier for [`ClusterStateDelta`] entries.
pub const CLUSTER_STATE_DELTA_OP: &str = "quorix.cluster_state.delta.v1";

/// Internal `RaftCommand::RawMetadata` op identifier for rolling-upgrade `cluster_version` updates.
pub const SET_CLUSTER_VERSION_OP: &str = "quorix.cluster_state.version.v1";

/// Output of a deterministic state transition on [`CowClusterState`].
pub struct CowStateTransition {
    /// Next immutable state after applying the delta.
    pub next_state: CowClusterState,
    /// Canonicalized delta form for replication/logging.
    pub canonical_delta: ClusterStateDelta,
    /// Deterministic outcome returned to the writer.
    pub outcome: ApplyOutcome,
    /// `true` if state fields mutated and `state_version` advanced.
    pub mutated: bool,
}

/// Deterministic reply serialized into `RaftCommandResponse::value` so rejected deltas agree
/// across every replica without aborting [`openraft::storage::RaftStateMachine::apply`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RaftDeltaReply {
    /// Delta succeeded (or was a no-op with optional `rejected_groups`).
    Ok(ApplyOutcome),
    /// Delta failed deterministic validation on every replica.
    Err {
        /// Structured error kind tag.
        kind: String,
        /// Human-readable error message.
        message: String,
        /// Optional resource/index identifier.
        resource: Option<String>,
        /// Optional index UUID string.
        index_uuid: Option<String>,
    },
}

impl RaftDeltaReply {
    /// Converts a [`QuorixError`] into a deterministic [`RaftDeltaReply::Err`].
    #[must_use]
    pub fn from_error(err: &QuorixError) -> Self {
        let (kind, resource, index_uuid) = match err {
            QuorixError::ResourceAlreadyExists {
                resource_type,
                resource_id,
                index_uuid,
                ..
            } => (
                format!("resource_already_exists:{resource_type}"),
                Some(resource_id.clone()),
                index_uuid.clone(),
            ),
            QuorixError::ResourceNotFound {
                resource_type,
                resource_id,
                ..
            } => (
                format!("resource_not_found:{resource_type}"),
                Some(resource_id.clone()),
                None,
            ),
            QuorixError::IndexNotFound { index, index_uuid } => (
                "index_not_found".to_owned(),
                Some(index.clone()),
                index_uuid.clone(),
            ),
            QuorixError::InvalidIndexName { index, .. } => {
                ("invalid_index_name".to_owned(), Some(index.clone()), None)
            }
            QuorixError::MapperParsing { index, .. } => {
                ("mapper_parsing".to_owned(), index.clone(), None)
            }
            QuorixError::StaleWriteIndex { data_stream, .. } => (
                "stale_write_index".to_owned(),
                Some(data_stream.clone()),
                None,
            ),
            QuorixError::IllegalArgument { .. } => ("illegal_argument".to_owned(), None, None),
            QuorixError::ServiceUnavailable { .. } => {
                ("service_unavailable".to_owned(), None, None)
            }
            _ => ("internal".to_owned(), None, None),
        };
        Self::Err {
            kind,
            message: err.to_string(),
            resource,
            index_uuid,
        }
    }

    /// Converts this reply back into a [`QuorixResult<ApplyOutcome>`].
    pub fn into_result(self) -> QuorixResult<ApplyOutcome> {
        match self {
            Self::Ok(outcome) => Ok(outcome),
            Self::Err {
                kind,
                message,
                resource,
                index_uuid,
            } => {
                if let Some(resource_type) = kind.strip_prefix("resource_already_exists:") {
                    Err(QuorixError::ResourceAlreadyExists {
                        resource_type: resource_type.to_owned(),
                        resource_id: resource.unwrap_or_default(),
                        index_uuid,
                        reason: message,
                    })
                } else if let Some(resource_type) = kind.strip_prefix("resource_not_found:") {
                    Err(QuorixError::ResourceNotFound {
                        resource_type: resource_type.to_owned(),
                        resource_id: resource.unwrap_or_default(),
                        reason: message,
                    })
                } else {
                    match kind.as_str() {
                        "index_not_found" => Err(QuorixError::IndexNotFound {
                            index: resource.unwrap_or_default(),
                            index_uuid,
                        }),
                        "invalid_index_name" => Err(QuorixError::InvalidIndexName {
                            index: resource.unwrap_or_default(),
                            reason: message,
                        }),
                        "mapper_parsing" => Err(QuorixError::MapperParsing {
                            reason: message,
                            index: resource,
                            caused_by: None,
                        }),
                        "illegal_argument" => Err(QuorixError::IllegalArgument { reason: message }),
                        "service_unavailable" => {
                            Err(QuorixError::ServiceUnavailable { reason: message })
                        }
                        _ => Err(QuorixError::Internal {
                            reason: message,
                            caused_by: None,
                        }),
                    }
                }
            }
        }
    }
}

/// Coarse Copy-on-Write cluster metadata structure synchronized with [`ClusterState`].
///
/// Cloning this struct copies only `Arc` reference counts. Mutating a single index via
/// `Arc::make_mut` clones only the pointer map (`10,000` entries ≈ 160–320 KB, `< 100 us`
/// in release builds).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CowClusterState {
    /// Cluster UUID.
    pub cluster_uuid: IndexUuid,
    /// Human-readable cluster name.
    pub cluster_name: String,
    /// Monotonically increasing cluster metadata version.
    pub state_version: u64,
    /// Rolling-upgrade cluster protocol version.
    pub cluster_version: u32,
    /// Monotonically increasing security epoch for FGAC / auth synchronization.
    pub security_epoch: u64,
    /// Coarse CoW map of index UUID to immutable [`IndexMetadata`].
    pub indices: Arc<CoarseMap<IndexUuid, Arc<IndexMetadata>>>,
    /// Coarse CoW secondary index mapping index name to [`IndexUuid`].
    pub indices_by_name: Arc<CoarseMap<String, IndexUuid>>,
    /// Flat canonical routing table spanning all live indices.
    pub shards: Arc<[ShardRouting]>,
    /// Coarse CoW map of component template name to [`ComponentTemplate`].
    pub component_templates: Arc<CoarseMap<String, Arc<ComponentTemplate>>>,
    /// Coarse CoW map of composable index template name to [`IndexTemplate`].
    pub index_templates: Arc<CoarseMap<String, Arc<IndexTemplate>>>,
    /// Coarse CoW map of legacy template name to [`LegacyIndexTemplate`].
    pub legacy_templates: Arc<CoarseMap<String, Arc<LegacyIndexTemplate>>>,
    /// Coarse CoW map of alias name to sorted map of `index_name -> AliasDefinition`.
    pub aliases: Arc<CoarseMap<String, Arc<BTreeMap<String, AliasDefinition>>>>,
    /// Coarse CoW map of data stream name to immutable [`DataStreamMetadata`].
    pub data_streams: Arc<CoarseMap<String, Arc<DataStreamMetadata>>>,
    /// Coarse CoW map of ingest pipeline ID to immutable [`IngestPipelineMetadata`].
    pub ingest_pipelines: Arc<CoarseMap<String, Arc<IngestPipelineMetadata>>>,
    /// Coarse CoW map of opaque durable configuration documents keyed by `"{kind}/{id}"`.
    pub custom: Arc<CoarseMap<String, Arc<String>>>,
}

impl CowClusterState {
    /// Constructs an empty initial [`CowClusterState`].
    #[must_use]
    pub fn empty(cluster_uuid: IndexUuid, cluster_name: impl Into<String>) -> Self {
        Self {
            cluster_uuid,
            cluster_name: cluster_name.into(),
            state_version: 0,
            cluster_version: 1,
            security_epoch: 0,
            indices: Arc::new(CoarseMap::new()),
            indices_by_name: Arc::new(CoarseMap::new()),
            shards: Arc::from([]),
            component_templates: Arc::new(CoarseMap::new()),
            index_templates: Arc::new(CoarseMap::new()),
            legacy_templates: Arc::new(CoarseMap::new()),
            aliases: Arc::new(CoarseMap::new()),
            data_streams: Arc::new(CoarseMap::new()),
            ingest_pipelines: Arc::new(CoarseMap::new()),
            custom: Arc::new(CoarseMap::new()),
        }
    }

    /// Constructs a [`CowClusterState`] sharing every `Arc` map from `state`.
    #[must_use]
    pub fn from_cluster_state(state: &ClusterState) -> Self {
        let shards = collect_flat_shards(&state.indices);
        Self {
            cluster_uuid: state.cluster_uuid,
            cluster_name: state.cluster_name.clone(),
            state_version: state.state_version,
            cluster_version: state.cluster_version,
            security_epoch: state.security_epoch,
            indices: Arc::clone(&state.indices),
            indices_by_name: Arc::clone(&state.indices_by_name),
            shards: Arc::from(shards),
            component_templates: Arc::clone(&state.component_templates),
            index_templates: Arc::clone(&state.index_templates),
            legacy_templates: Arc::clone(&state.legacy_templates),
            aliases: Arc::clone(&state.aliases),
            data_streams: Arc::clone(&state.data_streams),
            ingest_pipelines: Arc::clone(&state.ingest_pipelines),
            custom: Arc::clone(&state.custom),
        }
    }

    /// Converts this state into a [`ClusterState`] in O(1) by cloning `Arc` pointers only.
    #[must_use]
    pub fn to_cluster_state(&self) -> ClusterState {
        ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name.clone(),
            state_version: self.state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::clone(&self.indices),
            indices_by_name: Arc::clone(&self.indices_by_name),
            component_templates: Arc::clone(&self.component_templates),
            index_templates: Arc::clone(&self.index_templates),
            legacy_templates: Arc::clone(&self.legacy_templates),
            aliases: Arc::clone(&self.aliases),
            data_streams: Arc::clone(&self.data_streams),
            ingest_pipelines: Arc::clone(&self.ingest_pipelines),
            custom: Arc::clone(&self.custom),
        }
    }

    /// Returns the flat routing table spanning all live indices.
    #[must_use]
    pub fn shards(&self) -> &[ShardRouting] {
        &self.shards
    }

    /// Returns the number of live indices.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    /// Applies a single-index coarse CoW update using `Arc::make_mut` without rebuilding
    /// unrelated maps or cloning other [`IndexMetadata`] entries.
    pub fn insert_index_cow(&mut self, meta: Arc<IndexMetadata>) {
        let uuid = meta.uuid;
        let name = meta.name.clone();
        Arc::make_mut(&mut self.indices).insert(uuid, meta);
        if self.indices_by_name.get(&name) != Some(&uuid) {
            Arc::make_mut(&mut self.indices_by_name).insert(name, uuid);
        }
        self.state_version = self.state_version.saturating_add(1);
    }

    /// Updates `cluster_version` and bumps `state_version`.
    pub fn set_cluster_version(&self, cluster_version: u32) -> QuorixResult<Self> {
        let mut next = self.clone();
        next.cluster_version = cluster_version;
        next.state_version = self.next_state_version()?;
        Ok(next)
    }

    /// Validates and deterministically applies a [`ClusterStateDelta`] using coarse CoW.
    pub fn apply_delta(
        &self,
        delta: ClusterStateDelta,
        local_node_id: Option<&NodeId>,
    ) -> QuorixResult<CowStateTransition> {
        match delta {
            ClusterStateDelta::CreateIndex {
                uuid,
                name,
                settings,
                mapping,
                shards,
            } => self.apply_create_index(uuid, name, settings, mapping, shards, local_node_id),
            ClusterStateDelta::DeleteIndex { index_uuid } => self.apply_delete_index(index_uuid),
            ClusterStateDelta::PutMappingDelta(put) => self.apply_put_mapping(put),
            ClusterStateDelta::UpdateSettings { index_uuid, update } => {
                self.apply_update_settings(index_uuid, update)
            }
            ClusterStateDelta::AdvanceSecurityEpoch { new_epoch } => {
                self.apply_advance_security_epoch(new_epoch)
            }
            ClusterStateDelta::PutComponentTemplate(template) => {
                self.apply_put_component_template(template)
            }
            ClusterStateDelta::DeleteComponentTemplate { name } => {
                self.apply_delete_component_template(name)
            }
            ClusterStateDelta::PutIndexTemplate(template) => {
                self.apply_put_index_template(template)
            }
            ClusterStateDelta::DeleteIndexTemplate { name } => {
                self.apply_delete_index_template(name)
            }
            ClusterStateDelta::PutLegacyTemplate(template) => {
                self.apply_put_legacy_template(template)
            }
            ClusterStateDelta::DeleteLegacyTemplate { name } => {
                self.apply_delete_legacy_template(name)
            }
            ClusterStateDelta::UpdateAliases { actions } => self.apply_update_aliases(actions),
            ClusterStateDelta::CreateDataStream {
                data_stream,
                backing_uuid,
                settings,
                mapping,
                shards,
            } => self.apply_create_data_stream(
                data_stream,
                backing_uuid,
                settings,
                mapping,
                shards,
                local_node_id,
            ),
            ClusterStateDelta::RolloverDataStream {
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                settings,
                mapping,
                shards,
            } => self.apply_rollover_data_stream(
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                settings,
                mapping,
                shards,
                local_node_id,
            ),
            ClusterStateDelta::DeleteDataStream { name } => self.apply_delete_data_stream(name),
            ClusterStateDelta::PutIngestPipeline(pipeline) => {
                self.apply_put_ingest_pipeline(pipeline)
            }
            ClusterStateDelta::DeleteIngestPipeline { id } => self.apply_delete_ingest_pipeline(id),
            ClusterStateDelta::PutCustom { kind, id, value } => {
                self.apply_put_custom(kind, id, value)
            }
            ClusterStateDelta::DeleteCustom { kind, id } => self.apply_delete_custom(kind, id),
        }
    }

    fn data_stream_for_write_index(&self, backing_index: &str) -> Option<&Arc<DataStreamMetadata>> {
        self.data_streams
            .values()
            .find(|ds| ds.current_write_index() == Some(backing_index))
    }

    fn next_state_version(&self) -> QuorixResult<u64> {
        self.state_version
            .checked_add(1)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: "ClusterState state_version overflow".to_owned(),
            })
    }

    fn apply_create_index(
        &self,
        uuid: IndexUuid,
        name: String,
        settings: IndexSettings,
        mut mapping: IndexMapping,
        mut shards: Vec<ShardRouting>,
        local_node_id: Option<&NodeId>,
    ) -> QuorixResult<CowStateTransition> {
        validate_index_name(&name)?;
        settings.validate()?;

        if let Some(existing_uuid) = self.indices_by_name.get(&name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: name.clone(),
                index_uuid: Some(existing_uuid.to_string()),
                reason: format!("index [{name}/{existing_uuid}] already exists"),
            });
        }
        if self.aliases.contains_key(&name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index_or_alias".to_owned(),
                resource_id: name.clone(),
                index_uuid: None,
                reason: format!("an alias with name [{name}] already exists"),
            });
        }
        if self.data_streams.contains_key(&name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index_or_alias".to_owned(),
                resource_id: name.clone(),
                index_uuid: None,
                reason: format!("a data stream with name [{name}] already exists"),
            });
        }
        if let Some(existing_meta) = self.indices.get(&uuid) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: existing_meta.name.clone(),
                index_uuid: Some(uuid.to_string()),
                reason: format!(
                    "index UUID [{uuid}] already exists for index [{}]",
                    existing_meta.name
                ),
            });
        }

        for (key, field) in &mapping.fields {
            validate_mapping_entry(key, field, key).map_err(|reason| {
                QuorixError::MapperParsing {
                    reason: reason.to_string(),
                    index: Some(name.clone()),
                    caused_by: None,
                }
            })?;
        }
        let field_count = mapping.total_field_count();
        if field_count > settings.total_fields_limit {
            return Err(QuorixError::MapperParsing {
                reason: MappingRejectionReason::TotalFieldsLimitExceeded {
                    limit: settings.total_fields_limit,
                    current: 0,
                    attempted: field_count,
                }
                .to_string(),
                index: Some(name),
                caused_by: None,
            });
        }
        mapping.version = mapping.version.max(1);

        if shards.is_empty() {
            shards = synthesize_shards(uuid, &settings, local_node_id);
        } else {
            for shard in &shards {
                if shard.index_uuid != uuid {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "shard routing index_uuid [{}] does not match created index [{uuid}]",
                            shard.index_uuid
                        ),
                    });
                }
                if shard.shard_id.as_u32() >= settings.number_of_shards {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "shard_id {} is out of range for number_of_shards {}",
                            shard.shard_id, settings.number_of_shards
                        ),
                    });
                }
            }
            sort_shards_canonically(&mut shards);
        }

        let mapping_version = mapping.version;
        let meta = Arc::new(IndexMetadata {
            uuid,
            name: name.clone(),
            settings: settings.clone(),
            mapping: mapping.clone(),
            shards: Arc::from(shards.as_slice()),
        });

        let mut next = self.clone();
        Arc::make_mut(&mut next.indices).insert(uuid, meta);
        Arc::make_mut(&mut next.indices_by_name).insert(name.clone(), uuid);
        next.shards = Arc::from(collect_flat_shards(&next.indices));
        next.state_version = self.next_state_version()?;

        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: Some(mapping_version),
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };

        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::CreateIndex {
                uuid,
                name,
                settings,
                mapping,
                shards,
            },
            outcome,
            mutated: true,
        })
    }

    fn apply_delete_index(&self, index_uuid: IndexUuid) -> QuorixResult<CowStateTransition> {
        let Some(existing) = self.indices.get(&index_uuid) else {
            return Err(QuorixError::IndexNotFound {
                index: index_uuid.to_string(),
                index_uuid: Some(index_uuid.to_string()),
            });
        };
        if let Some(ds) = self.data_stream_for_write_index(&existing.name) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "cannot delete index [{}], it is the write index of data stream [{}]",
                    existing.name, ds.name
                ),
            });
        }

        let removed_name = existing.name.clone();
        let mut next = self.clone();
        Arc::make_mut(&mut next.indices).remove(&index_uuid);
        Arc::make_mut(&mut next.indices_by_name).remove(&removed_name);

        let aliases_map = Arc::make_mut(&mut next.aliases);
        let empty_aliases: Vec<String> = aliases_map
            .iter_mut()
            .filter_map(|(alias_name, bindings)| {
                if bindings.contains_key(&removed_name) {
                    let mut updated = (**bindings).clone();
                    updated.remove(&removed_name);
                    if updated.is_empty() {
                        return Some(alias_name.clone());
                    }
                    *bindings = Arc::new(updated);
                }
                None
            })
            .collect();
        for alias_name in empty_aliases {
            aliases_map.remove(&alias_name);
        }

        next.shards = Arc::from(collect_flat_shards(&next.indices));
        next.state_version = self.next_state_version()?;

        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };

        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::DeleteIndex { index_uuid },
            outcome,
            mutated: true,
        })
    }

    fn apply_put_mapping(&self, mut put: PutMappingDelta) -> QuorixResult<CowStateTransition> {
        let Some(existing_meta) = self.indices.get(&put.index_uuid) else {
            return Err(QuorixError::IndexNotFound {
                index: put.index_uuid.to_string(),
                index_uuid: Some(put.index_uuid.to_string()),
            });
        };

        put.canonicalize();

        let mut accepted_fields = existing_meta.mapping.fields.clone();
        let mut current_total = existing_meta.mapping.total_field_count();
        let limit = existing_meta.settings.total_fields_limit;
        let mut any_mutated = false;
        let mut rejected_groups = Vec::new();

        for group in &put.groups {
            match stage_mapping_group(group, &accepted_fields, current_total, limit) {
                Ok((staged, added_count, group_mutated)) => {
                    for (name, field) in staged {
                        accepted_fields.insert(name, field);
                    }
                    current_total = current_total.saturating_add(added_count);
                    any_mutated |= group_mutated;
                }
                Err(reason) => {
                    rejected_groups.push(MappingGroupRejection {
                        doc_group_id: group.doc_group_id,
                        reason,
                    });
                }
            }
        }

        if !any_mutated {
            let outcome = ApplyOutcome {
                state_version: self.state_version,
                mapping_version: Some(existing_meta.mapping.version),
                security_epoch: self.security_epoch,
                rejected_groups,
            };
            return Ok(CowStateTransition {
                next_state: self.clone(),
                canonical_delta: ClusterStateDelta::PutMappingDelta(put),
                outcome,
                mutated: false,
            });
        }

        let next_mapping_version =
            existing_meta
                .mapping
                .version
                .checked_add(1)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!(
                        "mapping_version overflow for index [{}]",
                        existing_meta.name
                    ),
                })?;

        let updated_meta = Arc::new(IndexMetadata {
            uuid: existing_meta.uuid,
            name: existing_meta.name.clone(),
            settings: existing_meta.settings.clone(),
            mapping: IndexMapping {
                version: next_mapping_version,
                dynamic: existing_meta.mapping.dynamic,
                date_detection: existing_meta.mapping.date_detection,
                dynamic_date_formats: existing_meta.mapping.dynamic_date_formats.clone(),
                numeric_detection: existing_meta.mapping.numeric_detection,
                dynamic_templates: existing_meta.mapping.dynamic_templates.clone(),
                fields: accepted_fields,
            },
            shards: Arc::clone(&existing_meta.shards),
        });

        let mut next = self.clone();
        Arc::make_mut(&mut next.indices).insert(put.index_uuid, updated_meta);
        next.state_version = self.next_state_version()?;

        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: Some(next_mapping_version),
            security_epoch: next.security_epoch,
            rejected_groups,
        };

        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::PutMappingDelta(put),
            outcome,
            mutated: true,
        })
    }

    fn apply_update_settings(
        &self,
        index_uuid: IndexUuid,
        update: IndexSettingsUpdate,
    ) -> QuorixResult<CowStateTransition> {
        let Some(existing_meta) = self.indices.get(&index_uuid) else {
            return Err(QuorixError::IndexNotFound {
                index: index_uuid.to_string(),
                index_uuid: Some(index_uuid.to_string()),
            });
        };

        let mut next_settings = existing_meta.settings.clone();
        let old_replicas = next_settings.number_of_replicas;
        if let Some(replicas) = update.number_of_replicas {
            next_settings.number_of_replicas = replicas;
        }
        if let Some(limit) = update.total_fields_limit {
            next_settings.total_fields_limit = limit;
        }
        if let Some(depth_limit) = update.mapping_depth_limit {
            next_settings.mapping_depth_limit = depth_limit;
        }
        if let Some(ignore_malformed) = update.ignore_malformed {
            next_settings.ignore_malformed = ignore_malformed;
        }
        if let Some(coerce) = update.coerce {
            next_settings.coerce = coerce;
        }
        if let Some(refresh_ms) = update.refresh_interval_ms {
            next_settings.refresh_interval_ms = refresh_ms;
        }
        for (key, value) in &update.extra {
            match value {
                Some(v) => {
                    next_settings.extra.insert(key.clone(), v.clone());
                }
                None => {
                    next_settings.extra.remove(key);
                }
            }
        }
        next_settings.validate()?;

        let shards_changed = next_settings.number_of_replicas != old_replicas;
        let next_shards = if shards_changed {
            let reconciled = reconcile_replicas(
                index_uuid,
                &existing_meta.shards,
                next_settings.number_of_shards,
                next_settings.number_of_replicas,
            );
            Arc::from(reconciled.as_slice())
        } else {
            Arc::clone(&existing_meta.shards)
        };

        let mapping_version = existing_meta.mapping.version;
        let updated_meta = Arc::new(IndexMetadata {
            uuid: existing_meta.uuid,
            name: existing_meta.name.clone(),
            settings: next_settings,
            mapping: existing_meta.mapping.clone(),
            shards: next_shards,
        });

        let mut next = self.clone();
        Arc::make_mut(&mut next.indices).insert(index_uuid, updated_meta);
        if shards_changed {
            next.shards = Arc::from(collect_flat_shards(&next.indices));
        }
        next.state_version = self.next_state_version()?;

        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: Some(mapping_version),
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };

        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::UpdateSettings { index_uuid, update },
            outcome,
            mutated: true,
        })
    }

    fn apply_advance_security_epoch(
        &self,
        new_epoch: Option<u64>,
    ) -> QuorixResult<CowStateTransition> {
        let target =
            match new_epoch {
                Some(epoch) => epoch,
                None => self.security_epoch.checked_add(1).ok_or_else(|| {
                    QuorixError::IllegalArgument {
                        reason: "security_epoch overflow".to_owned(),
                    }
                })?,
            };
        if target <= self.security_epoch {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "security_epoch must strictly increase (current: {}, requested: {target})",
                    self.security_epoch
                ),
            });
        }

        let mut next = self.clone();
        next.security_epoch = target;
        next.state_version = self.next_state_version()?;

        Ok(CowStateTransition {
            next_state: next.clone(),
            canonical_delta: ClusterStateDelta::AdvanceSecurityEpoch {
                new_epoch: Some(target),
            },
            outcome: ApplyOutcome {
                state_version: next.state_version,
                mapping_version: None,
                security_epoch: target,
                rejected_groups: Vec::new(),
            },
            mutated: true,
        })
    }

    fn apply_put_component_template(
        &self,
        template: ComponentTemplate,
    ) -> QuorixResult<CowStateTransition> {
        if template.name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "component template name must not be empty".to_owned(),
            });
        }
        let mut next = self.clone();
        Arc::make_mut(&mut next.component_templates)
            .insert(template.name.clone(), Arc::new(template.clone()));
        next.state_version = self.next_state_version()?;
        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };
        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::PutComponentTemplate(template),
            outcome,
            mutated: true,
        })
    }

    fn apply_delete_component_template(&self, name: String) -> QuorixResult<CowStateTransition> {
        if !self.component_templates.contains_key(&name) {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "component_template".to_owned(),
                resource_id: name.clone(),
                reason: format!("component template [{name}] missing"),
            });
        }
        let mut users: Vec<String> = self
            .index_templates
            .iter()
            .filter(|(_, tpl)| tpl.composed_of.iter().any(|c| c == &name))
            .map(|(tpl_name, _)| tpl_name.clone())
            .collect();
        if !users.is_empty() {
            users.sort();
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "unable to remove composable template [{name}] as it is in use by index templates [{}]",
                    users.join(", ")
                ),
            });
        }
        let mut next = self.clone();
        Arc::make_mut(&mut next.component_templates).remove(&name);
        next.state_version = self.next_state_version()?;
        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };
        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::DeleteComponentTemplate { name },
            outcome,
            mutated: true,
        })
    }

    fn apply_put_index_template(
        &self,
        template: IndexTemplate,
    ) -> QuorixResult<CowStateTransition> {
        if template.name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "index template name must not be empty".to_owned(),
            });
        }
        if template.index_patterns.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "index template [{}] must specify at least one index_pattern",
                    template.name
                ),
            });
        }
        for pattern in &template.index_patterns {
            if pattern.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "index template [{}] contains an empty index_pattern",
                        template.name
                    ),
                });
            }
        }
        for component in &template.composed_of {
            if !self.component_templates.contains_key(component) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "composable template [{}] template [{}] is missing",
                        template.name, component
                    ),
                });
            }
        }
        for (other_name, other) in self.index_templates.iter() {
            if other_name == &template.name || other.priority != template.priority {
                continue;
            }
            for pat_a in &template.index_patterns {
                for pat_b in &other.index_patterns {
                    if patterns_overlap(pat_a, pat_b) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "index template [{}] has index patterns [{}] matching patterns from existing older template [{}] with patterns [{}] and identical priority [{}]",
                                template.name,
                                template.index_patterns.join(", "),
                                other_name,
                                other.index_patterns.join(", "),
                                template.priority
                            ),
                        });
                    }
                }
            }
        }

        let mut next = self.clone();
        Arc::make_mut(&mut next.index_templates)
            .insert(template.name.clone(), Arc::new(template.clone()));
        next.state_version = self.next_state_version()?;
        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };
        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::PutIndexTemplate(template),
            outcome,
            mutated: true,
        })
    }

    fn apply_delete_index_template(&self, name: String) -> QuorixResult<CowStateTransition> {
        if !self.index_templates.contains_key(&name) {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "index_template".to_owned(),
                resource_id: name.clone(),
                reason: format!("index template [{name}] missing"),
            });
        }
        let mut next = self.clone();
        Arc::make_mut(&mut next.index_templates).remove(&name);
        next.state_version = self.next_state_version()?;
        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };
        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::DeleteIndexTemplate { name },
            outcome,
            mutated: true,
        })
    }

    fn apply_put_legacy_template(
        &self,
        template: LegacyIndexTemplate,
    ) -> QuorixResult<CowStateTransition> {
        if template.name.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "legacy index template name must not be empty".to_owned(),
            });
        }
        if template.index_patterns.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "legacy index template [{}] must specify at least one index_pattern",
                    template.name
                ),
            });
        }
        let mut next = self.clone();
        Arc::make_mut(&mut next.legacy_templates)
            .insert(template.name.clone(), Arc::new(template.clone()));
        next.state_version = self.next_state_version()?;
        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };
        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::PutLegacyTemplate(template),
            outcome,
            mutated: true,
        })
    }

    fn apply_delete_legacy_template(&self, name: String) -> QuorixResult<CowStateTransition> {
        if !self.legacy_templates.contains_key(&name) {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "index_template".to_owned(),
                resource_id: name.clone(),
                reason: format!("index_template_missing_exception: [{name}] missing"),
            });
        }
        let mut next = self.clone();
        Arc::make_mut(&mut next.legacy_templates).remove(&name);
        next.state_version = self.next_state_version()?;
        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };
        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::DeleteLegacyTemplate { name },
            outcome,
            mutated: true,
        })
    }

    fn apply_update_aliases(&self, actions: Vec<AliasAction>) -> QuorixResult<CowStateTransition> {
        let mut next_indices = (*self.indices).clone();
        let mut next_by_name = (*self.indices_by_name).clone();
        let mut next_aliases: BTreeMap<String, BTreeMap<String, AliasDefinition>> = self
            .aliases
            .iter()
            .map(|(k, v)| (k.clone(), (**v).clone()))
            .collect();
        let mut touched_aliases = BTreeSet::new();
        let mut removed_any_index = false;

        for action in &actions {
            match action {
                AliasAction::Add {
                    index,
                    alias,
                    definition,
                } => {
                    validate_index_name(alias)?;
                    if !next_by_name.contains_key(index) {
                        return Err(QuorixError::IndexNotFound {
                            index: index.clone(),
                            index_uuid: Some("_na_".to_owned()),
                        });
                    }
                    if next_by_name.contains_key(alias) {
                        return Err(QuorixError::ResourceAlreadyExists {
                            resource_type: "index_or_alias".to_owned(),
                            resource_id: alias.clone(),
                            index_uuid: None,
                            reason: format!(
                                "alias [{alias}] cannot be created because an index with the same name already exists"
                            ),
                        });
                    }
                    if self.data_streams.contains_key(alias) {
                        return Err(QuorixError::ResourceAlreadyExists {
                            resource_type: "index_or_alias".to_owned(),
                            resource_id: alias.clone(),
                            index_uuid: None,
                            reason: format!(
                                "alias [{alias}] cannot be created because a data stream with the same name already exists"
                            ),
                        });
                    }
                    next_aliases
                        .entry(alias.clone())
                        .or_default()
                        .insert(index.clone(), definition.clone());
                    touched_aliases.insert(alias.clone());
                }
                AliasAction::Remove { index, alias } => {
                    if !next_by_name.contains_key(index) {
                        return Err(QuorixError::IndexNotFound {
                            index: index.clone(),
                            index_uuid: Some("_na_".to_owned()),
                        });
                    }
                    let removed = next_aliases
                        .get_mut(alias)
                        .and_then(|bindings| bindings.remove(index))
                        .is_some();
                    if !removed {
                        return Err(QuorixError::ResourceNotFound {
                            resource_type: "alias".to_owned(),
                            resource_id: alias.clone(),
                            reason: format!("alias [{alias}] missing for index [{index}]"),
                        });
                    }
                    if next_aliases.get(alias).is_some_and(BTreeMap::is_empty) {
                        next_aliases.remove(alias);
                    }
                    touched_aliases.insert(alias.clone());
                }
                AliasAction::RemoveIndex { index } => {
                    if let Some(ds) = self.data_stream_for_write_index(index) {
                        return Err(QuorixError::IllegalArgument {
                            reason: format!(
                                "cannot delete index [{index}], it is the write index of data stream [{}]",
                                ds.name
                            ),
                        });
                    }
                    let Some(uuid) = next_by_name.remove(index) else {
                        return Err(QuorixError::IndexNotFound {
                            index: index.clone(),
                            index_uuid: Some("_na_".to_owned()),
                        });
                    };
                    next_indices.remove(&uuid);
                    removed_any_index = true;
                    let empty: Vec<String> = next_aliases
                        .iter_mut()
                        .filter_map(|(alias_name, bindings)| {
                            bindings.remove(index);
                            if bindings.is_empty() {
                                Some(alias_name.clone())
                            } else {
                                None
                            }
                        })
                        .collect();
                    for alias_name in empty {
                        next_aliases.remove(&alias_name);
                    }
                }
            }
        }

        for alias_name in &touched_aliases {
            if let Some(bindings) = next_aliases.get(alias_name) {
                let write_indices: Vec<&str> = bindings
                    .iter()
                    .filter_map(|(idx, def)| {
                        (def.is_write_index == Some(true)).then_some(idx.as_str())
                    })
                    .collect();
                if write_indices.len() > 1 {
                    return Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "alias [{alias_name}] has more than one write index [{}]",
                            write_indices.join(",")
                        ),
                    });
                }
            }
        }

        let mut aliases_cow = CoarseMap::with_capacity(next_aliases.len());
        for (alias_name, bindings) in next_aliases {
            aliases_cow.insert(alias_name, Arc::new(bindings));
        }

        let mut next = self.clone();
        next.indices = Arc::new(next_indices);
        next.indices_by_name = Arc::new(next_by_name);
        next.aliases = Arc::new(aliases_cow);
        if removed_any_index {
            next.shards = Arc::from(collect_flat_shards(&next.indices));
        }
        next.state_version = self.next_state_version()?;

        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };

        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::UpdateAliases { actions },
            outcome,
            mutated: true,
        })
    }

    fn apply_create_data_stream(
        &self,
        data_stream: DataStreamMetadata,
        backing_uuid: IndexUuid,
        settings: IndexSettings,
        mut mapping: IndexMapping,
        mut shards: Vec<ShardRouting>,
        local_node_id: Option<&NodeId>,
    ) -> QuorixResult<CowStateTransition> {
        validate_index_name(&data_stream.name)?;
        if self.data_streams.contains_key(&data_stream.name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "data_stream".to_owned(),
                resource_id: data_stream.name.clone(),
                index_uuid: None,
                reason: format!("data stream [{}] already exists", data_stream.name),
            });
        }
        if self.indices_by_name.contains_key(&data_stream.name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index_or_alias".to_owned(),
                resource_id: data_stream.name.clone(),
                index_uuid: self
                    .indices_by_name
                    .get(&data_stream.name)
                    .map(ToString::to_string),
                reason: format!("an index with name [{}] already exists", data_stream.name),
            });
        }
        if self.aliases.contains_key(&data_stream.name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index_or_alias".to_owned(),
                resource_id: data_stream.name.clone(),
                index_uuid: None,
                reason: format!("an alias with name [{}] already exists", data_stream.name),
            });
        }
        if data_stream.backing_indices.len() != 1 {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "new data stream [{}] must have exactly 1 initial backing index",
                    data_stream.name
                ),
            });
        }
        let backing_name = data_stream.backing_indices[0].clone();
        validate_index_name(&backing_name)?;
        settings.validate()?;
        if self.indices_by_name.contains_key(&backing_name) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: backing_name.clone(),
                index_uuid: self
                    .indices_by_name
                    .get(&backing_name)
                    .map(ToString::to_string),
                reason: format!("backing index [{backing_name}] already exists"),
            });
        }
        if self.indices.contains_key(&backing_uuid) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: backing_name.clone(),
                index_uuid: Some(backing_uuid.to_string()),
                reason: format!("backing index UUID [{backing_uuid}] already exists"),
            });
        }
        for (key, field) in &mapping.fields {
            validate_mapping_entry(key, field, key).map_err(|reason| {
                QuorixError::MapperParsing {
                    reason: reason.to_string(),
                    index: Some(backing_name.clone()),
                    caused_by: None,
                }
            })?;
        }
        mapping.version = mapping.version.max(1);
        if shards.is_empty() {
            shards = synthesize_shards(backing_uuid, &settings, local_node_id);
        } else {
            sort_shards_canonically(&mut shards);
        }

        let mapping_version = mapping.version;
        let meta = Arc::new(IndexMetadata {
            uuid: backing_uuid,
            name: backing_name.clone(),
            settings: settings.clone(),
            mapping: mapping.clone(),
            shards: Arc::from(shards.as_slice()),
        });

        let mut next = self.clone();
        Arc::make_mut(&mut next.indices).insert(backing_uuid, meta);
        Arc::make_mut(&mut next.indices_by_name).insert(backing_name, backing_uuid);
        Arc::make_mut(&mut next.data_streams)
            .insert(data_stream.name.clone(), Arc::new(data_stream.clone()));
        next.shards = Arc::from(collect_flat_shards(&next.indices));
        next.state_version = self.next_state_version()?;

        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: Some(mapping_version),
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };

        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::CreateDataStream {
                data_stream,
                backing_uuid,
                settings,
                mapping,
                shards,
            },
            outcome,
            mutated: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_rollover_data_stream(
        &self,
        name: String,
        expected_generation: u64,
        new_backing_index: String,
        new_backing_uuid: IndexUuid,
        settings: IndexSettings,
        mut mapping: IndexMapping,
        mut shards: Vec<ShardRouting>,
        local_node_id: Option<&NodeId>,
    ) -> QuorixResult<CowStateTransition> {
        let Some(existing_ds) = self.data_streams.get(&name) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "data_stream".to_owned(),
                resource_id: name.clone(),
                reason: format!("no such data stream [{name}]"),
            });
        };
        if existing_ds.generation != expected_generation {
            let current_write_index = existing_ds
                .current_write_index()
                .unwrap_or_default()
                .to_owned();
            return Err(QuorixError::StaleWriteIndex {
                data_stream: name,
                expected_generation,
                current_generation: existing_ds.generation,
                current_write_index,
            });
        }
        validate_index_name(&new_backing_index)?;
        settings.validate()?;
        if self.indices_by_name.contains_key(&new_backing_index) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: new_backing_index.clone(),
                index_uuid: self
                    .indices_by_name
                    .get(&new_backing_index)
                    .map(ToString::to_string),
                reason: format!("backing index [{new_backing_index}] already exists"),
            });
        }
        if self.indices.contains_key(&new_backing_uuid) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "index".to_owned(),
                resource_id: new_backing_index.clone(),
                index_uuid: Some(new_backing_uuid.to_string()),
                reason: format!("backing index UUID [{new_backing_uuid}] already exists"),
            });
        }
        let next_gen =
            existing_ds
                .generation
                .checked_add(1)
                .ok_or_else(|| QuorixError::IllegalArgument {
                    reason: format!("data stream [{name}] generation overflow"),
                })?;

        mapping.version = mapping.version.max(1);
        if shards.is_empty() {
            shards = synthesize_shards(new_backing_uuid, &settings, local_node_id);
        } else {
            sort_shards_canonically(&mut shards);
        }

        let mapping_version = mapping.version;
        let meta = Arc::new(IndexMetadata {
            uuid: new_backing_uuid,
            name: new_backing_index.clone(),
            settings: settings.clone(),
            mapping: mapping.clone(),
            shards: Arc::from(shards.as_slice()),
        });

        let mut updated_ds = (**existing_ds).clone();
        updated_ds.generation = next_gen;
        updated_ds.backing_indices.push(new_backing_index.clone());

        let mut next = self.clone();
        Arc::make_mut(&mut next.indices).insert(new_backing_uuid, meta);
        Arc::make_mut(&mut next.indices_by_name)
            .insert(new_backing_index.clone(), new_backing_uuid);
        Arc::make_mut(&mut next.data_streams).insert(name.clone(), Arc::new(updated_ds));
        next.shards = Arc::from(collect_flat_shards(&next.indices));
        next.state_version = self.next_state_version()?;

        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: Some(mapping_version),
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };

        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::RolloverDataStream {
                name,
                expected_generation,
                new_backing_index,
                new_backing_uuid,
                settings,
                mapping,
                shards,
            },
            outcome,
            mutated: true,
        })
    }

    fn apply_delete_data_stream(&self, name: String) -> QuorixResult<CowStateTransition> {
        let Some(existing_ds) = self.data_streams.get(&name) else {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "data_stream".to_owned(),
                resource_id: name.clone(),
                reason: format!("no such data stream [{name}]"),
            });
        };

        let backing_indices = existing_ds.backing_indices.clone();
        let mut next = self.clone();
        let indices_map = Arc::make_mut(&mut next.indices);
        let by_name_map = Arc::make_mut(&mut next.indices_by_name);
        let aliases_map = Arc::make_mut(&mut next.aliases);

        for backing_name in &backing_indices {
            if let Some(uuid) = by_name_map.remove(backing_name) {
                indices_map.remove(&uuid);
            }
            let empty_aliases: Vec<String> = aliases_map
                .iter_mut()
                .filter_map(|(alias_name, bindings)| {
                    if bindings.contains_key(backing_name) {
                        let mut updated = (**bindings).clone();
                        updated.remove(backing_name);
                        if updated.is_empty() {
                            return Some(alias_name.clone());
                        }
                        *bindings = Arc::new(updated);
                    }
                    None
                })
                .collect();
            for alias_name in empty_aliases {
                aliases_map.remove(&alias_name);
            }
        }
        Arc::make_mut(&mut next.data_streams).remove(&name);
        next.shards = Arc::from(collect_flat_shards(&next.indices));
        next.state_version = self.next_state_version()?;

        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };

        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::DeleteDataStream { name },
            outcome,
            mutated: true,
        })
    }

    fn apply_put_custom(
        &self,
        kind: String,
        id: String,
        value: String,
    ) -> QuorixResult<CowStateTransition> {
        if kind.is_empty() || kind.contains('/') || id.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "custom state kind must be non-empty without '/' and id must not be empty"
                    .to_owned(),
            });
        }
        let key = format!("{kind}/{id}");
        if self.custom.get(&key).is_some_and(|old| **old == value) {
            return Ok(self.unchanged_custom_transition());
        }
        let mut next = self.clone();
        Arc::make_mut(&mut next.custom).insert(key, Arc::new(value.clone()));
        next.state_version = self.next_state_version()?;
        Ok(Self::custom_transition(
            next,
            ClusterStateDelta::PutCustom { kind, id, value },
        ))
    }

    fn apply_delete_custom(&self, kind: String, id: String) -> QuorixResult<CowStateTransition> {
        let key = format!("{kind}/{id}");
        if self.custom.get(&key).is_none() {
            return Ok(self.unchanged_custom_transition());
        }
        let mut next = self.clone();
        Arc::make_mut(&mut next.custom).remove(&key);
        next.state_version = self.next_state_version()?;
        Ok(Self::custom_transition(
            next,
            ClusterStateDelta::DeleteCustom { kind, id },
        ))
    }

    fn unchanged_custom_transition(&self) -> CowStateTransition {
        CowStateTransition {
            next_state: self.clone(),
            canonical_delta: ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: None },
            outcome: ApplyOutcome {
                state_version: self.state_version,
                mapping_version: None,
                security_epoch: self.security_epoch,
                rejected_groups: Vec::new(),
            },
            mutated: false,
        }
    }

    fn custom_transition(next: Self, canonical_delta: ClusterStateDelta) -> CowStateTransition {
        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };
        CowStateTransition {
            next_state: next,
            canonical_delta,
            outcome,
            mutated: true,
        }
    }

    fn apply_put_ingest_pipeline(
        &self,
        pipeline: IngestPipelineMetadata,
    ) -> QuorixResult<CowStateTransition> {
        if pipeline.id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "ingest pipeline id must not be empty".to_owned(),
            });
        }
        let mut next = self.clone();
        Arc::make_mut(&mut next.ingest_pipelines)
            .insert(pipeline.id.clone(), Arc::new(pipeline.clone()));
        next.state_version = self.next_state_version()?;
        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };
        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::PutIngestPipeline(pipeline),
            outcome,
            mutated: true,
        })
    }

    fn apply_delete_ingest_pipeline(&self, id: String) -> QuorixResult<CowStateTransition> {
        let is_wildcard = id.contains('*');
        let matched: Vec<String> = self
            .ingest_pipelines
            .keys()
            .filter(|k| {
                if is_wildcard {
                    wildcard_match(&id, k)
                } else {
                    k.as_str() == id
                }
            })
            .cloned()
            .collect();
        if matched.is_empty() {
            return Err(QuorixError::ResourceNotFound {
                resource_type: "pipeline".to_owned(),
                resource_id: id.clone(),
                reason: format!("pipeline [{id}] is missing"),
            });
        }
        let mut next = self.clone();
        let pipelines_map = Arc::make_mut(&mut next.ingest_pipelines);
        for key in matched {
            pipelines_map.remove(&key);
        }
        next.state_version = self.next_state_version()?;
        let outcome = ApplyOutcome {
            state_version: next.state_version,
            mapping_version: None,
            security_epoch: next.security_epoch,
            rejected_groups: Vec::new(),
        };
        Ok(CowStateTransition {
            next_state: next,
            canonical_delta: ClusterStateDelta::DeleteIngestPipeline { id },
            outcome,
            mutated: true,
        })
    }
}

/// Deterministic, serde-compatible snapshot representation of [`CowClusterState`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerializableClusterState {
    /// Cluster UUID.
    pub cluster_uuid: IndexUuid,
    /// Human-readable cluster name.
    pub cluster_name: String,
    /// Monotonically increasing cluster metadata version.
    pub state_version: u64,
    /// Rolling-upgrade cluster protocol version.
    pub cluster_version: u32,
    /// Monotonically increasing security epoch.
    pub security_epoch: u64,
    /// Indices sorted by UUID string for deterministic snapshot bytes.
    pub indices: Vec<IndexMetadata>,
    /// Component templates sorted by name.
    pub component_templates: BTreeMap<String, ComponentTemplate>,
    /// Composable index templates sorted by name.
    pub index_templates: BTreeMap<String, IndexTemplate>,
    /// Legacy index templates sorted by name.
    pub legacy_templates: BTreeMap<String, LegacyIndexTemplate>,
    /// Aliases sorted by alias name then index name.
    pub aliases: BTreeMap<String, BTreeMap<String, AliasDefinition>>,
    /// Data streams sorted by name.
    pub data_streams: BTreeMap<String, DataStreamMetadata>,
    /// Ingest pipelines sorted by ID.
    pub ingest_pipelines: BTreeMap<String, IngestPipelineMetadata>,
    /// Opaque durable configuration documents sorted by `"{kind}/{id}"`.
    #[serde(default)]
    pub custom: BTreeMap<String, String>,
}

impl SerializableClusterState {
    /// Captures a deterministic snapshot representation from `cow`.
    #[must_use]
    pub fn from_cow(cow: &CowClusterState) -> Self {
        let mut indices: Vec<IndexMetadata> = cow.indices.values().map(|m| (**m).clone()).collect();
        indices.sort_by(|a, b| a.uuid.as_bytes().cmp(b.uuid.as_bytes()));

        Self {
            cluster_uuid: cow.cluster_uuid,
            cluster_name: cow.cluster_name.clone(),
            state_version: cow.state_version,
            cluster_version: cow.cluster_version,
            security_epoch: cow.security_epoch,
            indices,
            component_templates: cow
                .component_templates
                .iter()
                .map(|(k, v)| (k.clone(), (**v).clone()))
                .collect(),
            index_templates: cow
                .index_templates
                .iter()
                .map(|(k, v)| (k.clone(), (**v).clone()))
                .collect(),
            legacy_templates: cow
                .legacy_templates
                .iter()
                .map(|(k, v)| (k.clone(), (**v).clone()))
                .collect(),
            aliases: cow
                .aliases
                .iter()
                .map(|(k, v)| (k.clone(), (**v).clone()))
                .collect(),
            data_streams: cow
                .data_streams
                .iter()
                .map(|(k, v)| (k.clone(), (**v).clone()))
                .collect(),
            ingest_pipelines: cow
                .ingest_pipelines
                .iter()
                .map(|(k, v)| (k.clone(), (**v).clone()))
                .collect(),
            custom: cow
                .custom
                .iter()
                .map(|(k, v)| (k.clone(), (**v).clone()))
                .collect(),
        }
    }

    /// Reconstructs a [`CowClusterState`] from this snapshot payload.
    #[must_use]
    pub fn into_cow(self) -> CowClusterState {
        let mut indices = CoarseMap::with_capacity(self.indices.len());
        let mut indices_by_name = CoarseMap::with_capacity(self.indices.len());
        for meta in self.indices {
            let uuid = meta.uuid;
            let name = meta.name.clone();
            indices.insert(uuid, Arc::new(meta));
            indices_by_name.insert(name, uuid);
        }
        let shards = Arc::from(collect_flat_shards(&indices));

        let component_templates = self
            .component_templates
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect();
        let index_templates = self
            .index_templates
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect();
        let legacy_templates = self
            .legacy_templates
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect();
        let aliases = self
            .aliases
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect();
        let data_streams = self
            .data_streams
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect();
        let ingest_pipelines = self
            .ingest_pipelines
            .into_iter()
            .map(|(k, v)| (k, Arc::new(v)))
            .collect();

        CowClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name,
            state_version: self.state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::new(indices),
            indices_by_name: Arc::new(indices_by_name),
            shards,
            component_templates: Arc::new(component_templates),
            index_templates: Arc::new(index_templates),
            legacy_templates: Arc::new(legacy_templates),
            aliases: Arc::new(aliases),
            data_streams: Arc::new(data_streams),
            ingest_pipelines: Arc::new(ingest_pipelines),
            custom: Arc::new(
                self.custom
                    .into_iter()
                    .map(|(k, v)| (k, Arc::new(v)))
                    .collect(),
            ),
        }
    }
}

fn collect_flat_shards(indices: &CoarseMap<IndexUuid, Arc<IndexMetadata>>) -> Vec<ShardRouting> {
    let mut shards = Vec::new();
    for meta in indices.values() {
        shards.extend_from_slice(&meta.shards);
    }
    sort_shards_canonically(&mut shards);
    shards
}

fn sort_shards_canonically(shards: &mut [ShardRouting]) {
    shards.sort_by(|a, b| {
        a.index_uuid
            .as_bytes()
            .cmp(b.index_uuid.as_bytes())
            .then_with(|| a.shard_id.cmp(&b.shard_id))
            .then_with(|| b.primary.cmp(&a.primary))
            .then_with(|| a.node_id.cmp(&b.node_id))
            .then_with(|| a.state.cmp(&b.state))
            .then_with(|| a.primary_term.cmp(&b.primary_term))
    });
}

fn validate_index_name(name: &str) -> QuorixResult<()> {
    let invalid = |reason: &str| {
        Err(QuorixError::InvalidIndexName {
            index: name.to_owned(),
            reason: format!("Invalid index name [{name}], {reason}"),
        })
    };

    if name.is_empty() {
        return invalid("must not be empty");
    }
    if name.len() > 255 {
        return invalid("must not be longer than 255 bytes");
    }
    if name == "." || name == ".." {
        return invalid("must not be '.' or '..'");
    }
    if name.starts_with(['-', '_', '+']) {
        return invalid("must not start with '_', '-', or '+'");
    }
    for ch in name.chars() {
        if ch.is_ascii_uppercase() || ch.is_uppercase() {
            return invalid("must be lowercase");
        }
        if matches!(
            ch,
            '\\' | '/' | '*' | '?' | '"' | '<' | '>' | '|' | ',' | '#' | ':'
        ) || ch.is_whitespace()
            || ch.is_ascii_control()
        {
            return invalid(&format!("must not contain invalid character '{ch}'"));
        }
    }
    Ok(())
}

fn validate_mapping_entry(
    key: &str,
    field: &FieldMapping,
    path: &str,
) -> Result<(), MappingRejectionReason> {
    if key.is_empty() || field.name.is_empty() {
        return Err(MappingRejectionReason::InvalidFieldName {
            field: path.to_owned(),
            detail: "field name must not be empty".to_owned(),
        });
    }
    if key != field.name {
        return Err(MappingRejectionReason::InvalidFieldName {
            field: path.to_owned(),
            detail: format!(
                "sub_fields map key [{key}] does not match field.name [{}]",
                field.name
            ),
        });
    }
    for (sub_key, sub_field) in &field.sub_fields {
        let sub_path = format!("{path}.{sub_key}");
        validate_mapping_entry(sub_key, sub_field, &sub_path)?;
    }
    Ok(())
}

pub(crate) fn stage_mapping_group(
    group: &DocMappingGroup,
    accepted_fields: &BTreeMap<String, FieldMapping>,
    current_total: usize,
    limit: usize,
) -> Result<(BTreeMap<String, FieldMapping>, usize, bool), MappingRejectionReason> {
    let mut staged: BTreeMap<String, FieldMapping> = BTreeMap::new();
    let mut added_count = 0usize;
    let mut group_mutated = false;

    for incoming in &group.fields {
        validate_mapping_entry(&incoming.name, incoming, &incoming.name)?;

        let baseline = staged
            .get(&incoming.name)
            .or_else(|| accepted_fields.get(&incoming.name));

        let (merged, added, mutated) = merge_field_mapping(baseline, incoming, &incoming.name)?;
        let projected_total = current_total
            .saturating_add(added_count)
            .saturating_add(added);
        if added > 0 && projected_total > limit {
            return Err(MappingRejectionReason::TotalFieldsLimitExceeded {
                limit,
                current: current_total,
                attempted: projected_total,
            });
        }
        added_count = added_count.saturating_add(added);
        group_mutated |= mutated;
        staged.insert(incoming.name.clone(), merged);
    }

    Ok((staged, added_count, group_mutated))
}

fn merge_field_mapping(
    baseline: Option<&FieldMapping>,
    incoming: &FieldMapping,
    path: &str,
) -> Result<(FieldMapping, usize, bool), MappingRejectionReason> {
    let Some(existing) = baseline else {
        return Ok((incoming.clone(), incoming.field_count(), true));
    };

    if existing.field_type != incoming.field_type {
        return Err(MappingRejectionReason::FieldTypeConflict {
            field: path.to_owned(),
            existing: existing.field_type,
            incoming: incoming.field_type,
        });
    }
    if existing.indexed != incoming.indexed {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!(
                "indexed cannot change from {} to {}",
                existing.indexed, incoming.indexed
            ),
        });
    }
    if existing.doc_values != incoming.doc_values {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!(
                "doc_values cannot change from {} to {}",
                existing.doc_values, incoming.doc_values
            ),
        });
    }
    if existing.stored != incoming.stored {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!(
                "stored cannot change from {} to {}",
                existing.stored, incoming.stored
            ),
        });
    }

    if let Some(incoming_analyzer) = incoming.analyzer.as_deref() {
        let existing_effective = existing.analyzer.as_deref().unwrap_or("standard");
        if existing_effective != incoming_analyzer {
            return Err(MappingRejectionReason::IncompatibleParameters {
                field: path.to_owned(),
                detail: format!(
                    "analyzer cannot change from [{existing_effective}] to [{incoming_analyzer}]"
                ),
            });
        }
    }
    if let Some(incoming_enabled) = incoming.enabled {
        let existing_effective = existing.enabled.unwrap_or(true);
        if existing_effective != incoming_enabled {
            return Err(MappingRejectionReason::IncompatibleParameters {
                field: path.to_owned(),
                detail: format!(
                    "enabled cannot change from {existing_effective} to {incoming_enabled}"
                ),
            });
        }
    }
    if let Some(incoming_sf) = incoming.scaling_factor
        && let Some(existing_sf) = existing.scaling_factor
        && existing_sf.to_bits() != incoming_sf.to_bits()
    {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!("scaling_factor cannot change from {existing_sf} to {incoming_sf}"),
        });
    }
    if let Some(incoming_cv) = incoming.constant_value.as_deref()
        && let Some(existing_cv) = existing.constant_value.as_deref()
        && existing_cv != incoming_cv
    {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!("value cannot change from [{existing_cv}] to [{incoming_cv}]"),
        });
    }
    if let Some(incoming_ap) = incoming.alias_path.as_deref()
        && let Some(existing_ap) = existing.alias_path.as_deref()
        && existing_ap != incoming_ap
    {
        return Err(MappingRejectionReason::IncompatibleParameters {
            field: path.to_owned(),
            detail: format!("path cannot change from [{existing_ap}] to [{incoming_ap}]"),
        });
    }

    let mut merged = existing.clone();
    let mut added_count = 0usize;
    let mut mutated = false;

    if incoming.multi_valued && !merged.multi_valued {
        merged.multi_valued = true;
        mutated = true;
    }
    if let Some(ignore_above) = incoming.ignore_above
        && merged.ignore_above != Some(ignore_above)
    {
        merged.ignore_above = Some(ignore_above);
        mutated = true;
    }
    if let Some(dynamic) = incoming.dynamic
        && merged.dynamic != Some(dynamic)
    {
        merged.dynamic = Some(dynamic);
        mutated = true;
    }
    if let Some(coerce) = incoming.coerce
        && merged.coerce != Some(coerce)
    {
        merged.coerce = Some(coerce);
        mutated = true;
    }
    if let Some(ignore_malformed) = incoming.ignore_malformed
        && merged.ignore_malformed != Some(ignore_malformed)
    {
        merged.ignore_malformed = Some(ignore_malformed);
        mutated = true;
    }
    if let Some(sf) = incoming.scaling_factor
        && merged.scaling_factor.map(f64::to_bits) != Some(sf.to_bits())
    {
        merged.scaling_factor = Some(sf);
        mutated = true;
    }
    if let Some(cv) = incoming.constant_value.as_ref()
        && merged.constant_value.as_ref() != Some(cv)
    {
        merged.constant_value = Some(cv.clone());
        mutated = true;
    }
    if let Some(ap) = incoming.alias_path.as_ref()
        && merged.alias_path.as_ref() != Some(ap)
    {
        merged.alias_path = Some(ap.clone());
        mutated = true;
    }
    if let Some(store) = incoming.store
        && merged.store != Some(store)
    {
        merged.store = Some(store);
        mutated = true;
    }
    if let Some(meta) = incoming.meta.as_ref()
        && merged.meta.as_ref() != Some(meta)
    {
        merged.meta = Some(meta.clone());
        mutated = true;
    }
    if let Some(nv) = incoming.null_value.as_ref()
        && merged.null_value.as_ref() != Some(nv)
    {
        merged.null_value = Some(nv.clone());
        mutated = true;
    }
    if !incoming.copy_to.is_empty() && merged.copy_to != incoming.copy_to {
        merged.copy_to.clone_from(&incoming.copy_to);
        mutated = true;
    }
    if let Some(inc_knn) = incoming.knn {
        match merged.knn {
            Some(ex_knn) if ex_knn != inc_knn => {
                return Err(MappingRejectionReason::IncompatibleParameters {
                    field: path.to_owned(),
                    detail: format!("knn_vector configuration cannot change for [{path}]"),
                });
            }
            Some(_) => {}
            None => {
                merged.knn = Some(inc_knn);
                mutated = true;
            }
        }
    }

    for (sub_name, sub_incoming) in &incoming.sub_fields {
        let sub_path = format!("{path}.{sub_name}");
        let sub_baseline = merged.sub_fields.get(sub_name);
        let (sub_merged, sub_added, sub_mutated) =
            merge_field_mapping(sub_baseline, sub_incoming, &sub_path)?;
        if sub_mutated {
            merged.sub_fields.insert(sub_name.clone(), sub_merged);
            added_count = added_count.saturating_add(sub_added);
            mutated = true;
        }
    }

    Ok((merged, added_count, mutated))
}

fn synthesize_shards(
    index_uuid: IndexUuid,
    settings: &IndexSettings,
    local_node_id: Option<&NodeId>,
) -> Vec<ShardRouting> {
    let per_shard = 1usize.saturating_add(settings.number_of_replicas as usize);
    let total = (settings.number_of_shards as usize).saturating_mul(per_shard);
    let mut shards = Vec::with_capacity(total);

    for shard_idx in 0..settings.number_of_shards {
        let shard_id = ShardId::new(shard_idx);
        let (primary_node, primary_state, primary_term) = match local_node_id {
            Some(node) => (
                Some(node.clone()),
                ShardState::Started,
                PrimaryTerm::INITIAL,
            ),
            None => (None, ShardState::Unassigned, PrimaryTerm::UNASSIGNED),
        };
        shards.push(ShardRouting {
            index_uuid,
            shard_id,
            primary: true,
            node_id: primary_node,
            state: primary_state,
            primary_term,
        });

        for _ in 0..settings.number_of_replicas {
            shards.push(ShardRouting {
                index_uuid,
                shard_id,
                primary: false,
                node_id: None,
                state: ShardState::Unassigned,
                primary_term: PrimaryTerm::UNASSIGNED,
            });
        }
    }

    sort_shards_canonically(&mut shards);
    shards
}

fn reconcile_replicas(
    index_uuid: IndexUuid,
    existing_shards: &[ShardRouting],
    number_of_shards: u32,
    desired_replicas: u32,
) -> Vec<ShardRouting> {
    let desired = desired_replicas as usize;
    let mut out = Vec::new();

    for shard_idx in 0..number_of_shards {
        let shard_id = ShardId::new(shard_idx);
        let mut replicas = Vec::new();
        for shard in existing_shards {
            if shard.shard_id != shard_id {
                continue;
            }
            if shard.primary {
                out.push(shard.clone());
            } else {
                replicas.push(shard.clone());
            }
        }

        if replicas.len() < desired {
            let missing = desired - replicas.len();
            for _ in 0..missing {
                replicas.push(ShardRouting {
                    index_uuid,
                    shard_id,
                    primary: false,
                    node_id: None,
                    state: ShardState::Unassigned,
                    primary_term: PrimaryTerm::UNASSIGNED,
                });
            }
        } else if replicas.len() > desired {
            replicas.sort_by(|a, b| {
                replica_keep_rank(a.state)
                    .cmp(&replica_keep_rank(b.state))
                    .then_with(|| b.primary_term.cmp(&a.primary_term))
                    .then_with(|| a.node_id.cmp(&b.node_id))
            });
            replicas.truncate(desired);
        }

        out.extend(replicas);
    }

    sort_shards_canonically(&mut out);
    out
}

const fn replica_keep_rank(state: ShardState) -> u8 {
    match state {
        ShardState::Started => 0,
        ShardState::Relocating => 1,
        ShardState::Initializing => 2,
        ShardState::Unassigned => 3,
    }
}
