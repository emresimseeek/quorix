//! Replicated reply of a cluster-state delta and the persisted form of [`ClusterState`].

use std::collections::BTreeMap;
use std::sync::Arc;

use hashbrown::HashMap as CoarseMap;
use quorix_common::{
    AliasDefinition, ApplyOutcome, ClusterNode, ClusterState, ComponentTemplate,
    DataStreamMetadata, IndexMetadata, IndexTemplate, IndexUuid, IngestPipelineMetadata,
    LegacyIndexTemplate, NodeId, QuorixError, QuorixResult,
};
use serde::{Deserialize, Serialize};

/// Internal `RaftCommand::RawMetadata` op identifier for [`quorix_common::ClusterStateDelta`] entries.
pub const CLUSTER_STATE_DELTA_OP: &str = "quorix.cluster_state.delta.v1";

/// Internal `RaftCommand::RawMetadata` op identifier for rolling-upgrade `cluster_version` updates.
pub const SET_CLUSTER_VERSION_OP: &str = "quorix.cluster_state.version.v1";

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
            QuorixError::VersionConflict {
                index, index_uuid, ..
            } => (
                "version_conflict".to_owned(),
                Some(index.clone()),
                index_uuid.clone(),
            ),
            QuorixError::IllegalArgument { .. } => ("illegal_argument".to_owned(), None, None),
            QuorixError::ServiceUnavailable { .. } => {
                ("service_unavailable".to_owned(), None, None)
            }
            QuorixError::ClusterBlock { index, .. } => {
                ("cluster_block".to_owned(), index.clone(), None)
            }
            _ => ("internal".to_owned(), None, None),
        };
        Self::Err {
            kind,
            message: err.formatted_reason().into_owned(),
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
                        "version_conflict" => Err(QuorixError::VersionConflict {
                            index: resource.unwrap_or_default(),
                            index_uuid,
                            shard: None,
                            reason: message,
                        }),
                        "illegal_argument" => Err(QuorixError::IllegalArgument { reason: message }),
                        "service_unavailable" => {
                            Err(QuorixError::ServiceUnavailable { reason: message })
                        }
                        "cluster_block" => Err(QuorixError::ClusterBlock {
                            reason: message,
                            index: resource,
                        }),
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

/// Deterministic, serde-compatible snapshot representation of [`ClusterState`].
///
/// Fields added after the first release carry `serde(default)` so older snapshots still open.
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
    /// Indices sorted by UUID for deterministic snapshot bytes.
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
    /// Known nodes sorted by id.
    #[serde(default)]
    pub nodes: Vec<ClusterNode>,
    /// Data nodes in the order in which they got data.
    #[serde(default)]
    pub data_order: Vec<NodeId>,
    /// How copies are placed, `0` as in 1.0.0.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub placement_version: u32,
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}

impl SerializableClusterState {
    /// Captures a deterministic snapshot representation of `state`.
    #[must_use]
    pub fn from_state(state: &ClusterState) -> Self {
        let mut indices: Vec<IndexMetadata> =
            state.indices.values().map(|m| (**m).clone()).collect();
        indices.sort_by_key(|m| m.uuid);

        Self {
            cluster_uuid: state.cluster_uuid,
            cluster_name: state.cluster_name.clone(),
            state_version: state.state_version,
            cluster_version: state.cluster_version,
            security_epoch: state.security_epoch,
            indices,
            component_templates: clone_sorted(&state.component_templates),
            index_templates: clone_sorted(&state.index_templates),
            legacy_templates: clone_sorted(&state.legacy_templates),
            aliases: clone_sorted(&state.aliases),
            data_streams: clone_sorted(&state.data_streams),
            ingest_pipelines: clone_sorted(&state.ingest_pipelines),
            custom: clone_sorted(&state.custom),
            nodes: state.nodes.values().map(|n| (**n).clone()).collect(),
            data_order: (*state.data_order).clone(),
            placement_version: state.placement_version,
        }
    }

    /// Reconstructs a [`ClusterState`] from this snapshot payload.
    #[must_use]
    pub fn into_state(self) -> ClusterState {
        let mut indices = CoarseMap::with_capacity(self.indices.len());
        let mut indices_by_name = CoarseMap::with_capacity(self.indices.len());
        for meta in self.indices {
            indices_by_name.insert(meta.name.clone(), meta.uuid);
            indices.insert(meta.uuid, Arc::new(meta));
        }
        ClusterState {
            cluster_uuid: self.cluster_uuid,
            cluster_name: self.cluster_name,
            state_version: self.state_version,
            cluster_version: self.cluster_version,
            security_epoch: self.security_epoch,
            indices: Arc::new(indices),
            indices_by_name: Arc::new(indices_by_name),
            component_templates: Arc::new(arc_values(self.component_templates)),
            index_templates: Arc::new(arc_values(self.index_templates)),
            legacy_templates: Arc::new(arc_values(self.legacy_templates)),
            aliases: Arc::new(arc_values(self.aliases)),
            data_streams: Arc::new(arc_values(self.data_streams)),
            ingest_pipelines: Arc::new(arc_values(self.ingest_pipelines)),
            custom: Arc::new(arc_values(self.custom)),
            nodes: Arc::new(
                self.nodes
                    .into_iter()
                    .map(|n| (n.id.clone(), Arc::new(n)))
                    .collect(),
            ),
            data_order: Arc::new(self.data_order),
            placement_version: self.placement_version,
        }
    }
}

fn clone_sorted<V: Clone>(map: &CoarseMap<String, Arc<V>>) -> BTreeMap<String, V> {
    map.iter()
        .map(|(k, v)| (k.clone(), (**v).clone()))
        .collect()
}

fn arc_values<V>(map: BTreeMap<String, V>) -> CoarseMap<String, Arc<V>> {
    map.into_iter().map(|(k, v)| (k, Arc::new(v))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_error_keeps_reason_without_type_prefix() {
        let err = QuorixError::IllegalArgument {
            reason: "alias [swap] has more than one write index [swap-a,swap-b]".to_owned(),
        };
        let reply = RaftDeltaReply::from_error(&err);
        let restored = reply.into_result().expect_err("expected error");
        assert_eq!(restored.status_code(), 400);
        assert_eq!(restored.error_type(), "illegal_argument_exception");
        assert_eq!(
            restored.formatted_reason(),
            "alias [swap] has more than one write index [swap-a,swap-b]"
        );
    }
}
