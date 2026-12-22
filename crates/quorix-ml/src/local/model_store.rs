//! Content-addressed model chunk storage (`XXH3-128`), reassembly verification,
//! and per-node deployment lifecycle tracking.

use std::collections::{BTreeMap, HashMap};

use quorix_common::QuorixError;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_128;

use super::{ModelFormat, ModelTaskType};

/// Default chunk size for model artifact uploads (4 MiB).
pub const DEFAULT_CHUNK_SIZE: usize = 4 * 1024 * 1024;

/// Computes a lowercase 32-character hexadecimal `XXH3-128` digest for `bytes`.
#[must_use]
pub fn compute_xxh3_128_hex(bytes: &[u8]) -> String {
    format!("{:032x}", xxh3_128(bytes))
}

/// Lifecycle state machine for a local ML model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ModelLifecycleState {
    /// Model metadata registered; chunks may be uploaded and verified.
    Registered,
    /// Deployment initiated on one or more `ml` nodes.
    Deploying,
    /// Successfully deployed on all requested `ml` nodes.
    Deployed,
    /// Explicitly undeployed from all `ml` nodes.
    Undeployed,
    /// Deployment failed on at least one `ml` node.
    DeployFailed {
        /// Human-readable failure reason.
        reason: String,
    },
}

/// Per-node deployment state tracked for an `ml` node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeDeploymentStatus {
    /// Node identifier.
    pub node_id: String,
    /// Current lifecycle state on this node.
    pub state: ModelLifecycleState,
    /// Last error recorded on this node, if any.
    pub error: Option<String>,
}

/// Single content-addressed chunk of a model artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelChunk {
    /// Zero-based chunk index.
    pub chunk_number: u32,
    /// Expected length of `data` in bytes.
    pub byte_len: usize,
    /// Expected `XXH3-128` hex digest of `data`.
    pub checksum_xxh3_128: String,
    /// Raw chunk payload bytes.
    pub data: Vec<u8>,
}

impl ModelChunk {
    /// Constructs a chunk with a freshly computed `XXH3-128` digest.
    #[must_use]
    pub fn new(chunk_number: u32, data: Vec<u8>) -> Self {
        let checksum_xxh3_128 = compute_xxh3_128_hex(&data);
        let byte_len = data.len();
        Self {
            chunk_number,
            byte_len,
            checksum_xxh3_128,
            data,
        }
    }

    /// Verifies byte length and `XXH3-128` checksum integrity.
    pub fn verify(&self) -> Result<(), QuorixError> {
        if self.data.len() != self.byte_len {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "model chunk {} byte length mismatch: expected {}, got {}",
                    self.chunk_number,
                    self.byte_len,
                    self.data.len()
                ),
                caused_by: None,
            });
        }
        let actual = compute_xxh3_128_hex(&self.data);
        if actual != self.checksum_xxh3_128 {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "model chunk {} XXH3-128 checksum mismatch: expected {}, got {}",
                    self.chunk_number, self.checksum_xxh3_128, actual
                ),
                caused_by: None,
            });
        }
        Ok(())
    }
}

/// Manifest describing the complete chunked layout of a model artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelArtifactManifest {
    /// Unique model identifier.
    pub model_id: String,
    /// Model version string.
    pub version: String,
    /// Total unchunked artifact size in bytes.
    pub total_bytes: u64,
    /// Configured chunk size in bytes.
    pub chunk_size: usize,
    /// Total expected chunk count.
    pub chunk_count: u32,
    /// Ordered per-chunk `XXH3-128` hex digests.
    pub chunk_checksums: Vec<String>,
    /// Full artifact `XXH3-128` hex digest.
    pub artifact_checksum_xxh3_128: String,
    /// Artifact format.
    pub format: ModelFormat,
    /// Inference task type.
    pub task_type: ModelTaskType,
}

/// Metadata supplied when registering a model in [`ModelChunkStore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// Unique model identifier.
    pub model_id: String,
    /// Human-readable model name.
    pub name: String,
    /// Model version string.
    pub version: String,
    /// Complete artifact manifest with expected checksums.
    pub manifest: ModelArtifactManifest,
}

/// Stored record containing metadata, uploaded chunks, and node deployment states.
#[derive(Debug, Clone)]
pub struct StoredModelRecord {
    /// Registered model metadata.
    pub metadata: ModelMetadata,
    /// Global model lifecycle state.
    pub state: ModelLifecycleState,
    /// Uploaded chunks keyed by `chunk_number`.
    chunks: BTreeMap<u32, ModelChunk>,
    /// Per-node deployment state keyed by `node_id`.
    pub node_deployments: BTreeMap<String, NodeDeploymentStatus>,
}

impl StoredModelRecord {
    /// Returns the number of uploaded chunks currently stored.
    #[must_use]
    pub fn uploaded_chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Returns `true` when all expected chunks have been uploaded.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.chunks.len() == self.metadata.manifest.chunk_count as usize
    }

    /// Returns the list of node IDs currently in the [`ModelLifecycleState::Deployed`] state.
    #[must_use]
    pub fn deployed_nodes(&self) -> Vec<&str> {
        self.node_deployments
            .values()
            .filter(|n| matches!(n.state, ModelLifecycleState::Deployed))
            .map(|n| n.node_id.as_str())
            .collect()
    }
}

/// In-memory content-addressed model chunk store with `XXH3-128` integrity checks
/// and deployment lifecycle management.
#[derive(Debug, Default)]
pub struct ModelChunkStore {
    models: HashMap<String, StoredModelRecord>,
}

impl ModelChunkStore {
    /// Creates an empty [`ModelChunkStore`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Splits a raw artifact byte slice into chunks of `chunk_size` bytes, returning
    /// `(chunks, chunk_checksums, full_artifact_checksum_xxh3_128)`.
    pub fn split_into_chunks(
        artifact: &[u8],
        chunk_size: usize,
    ) -> Result<(Vec<ModelChunk>, Vec<String>, String), QuorixError> {
        if chunk_size == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "chunk_size must be > 0".to_string(),
            });
        }
        let full_checksum = compute_xxh3_128_hex(artifact);
        let mut chunks = Vec::new();
        let mut checksums = Vec::new();
        for (idx, slice) in artifact.chunks(chunk_size).enumerate() {
            let chunk_number = u32::try_from(idx).map_err(|_| QuorixError::IllegalArgument {
                reason: format!("chunk count exceeds u32::MAX at index {idx}"),
            })?;
            let chunk = ModelChunk::new(chunk_number, slice.to_vec());
            checksums.push(chunk.checksum_xxh3_128.clone());
            chunks.push(chunk);
        }
        Ok((chunks, checksums, full_checksum))
    }

    /// Builds a [`ModelArtifactManifest`] and chunk list directly from an in-memory artifact.
    pub fn build_manifest_and_chunks(
        model_id: impl Into<String>,
        version: impl Into<String>,
        format: ModelFormat,
        task_type: ModelTaskType,
        artifact: &[u8],
        chunk_size: usize,
    ) -> Result<(ModelArtifactManifest, Vec<ModelChunk>), QuorixError> {
        let (chunks, chunk_checksums, artifact_checksum_xxh3_128) =
            Self::split_into_chunks(artifact, chunk_size)?;
        let chunk_count =
            u32::try_from(chunks.len()).map_err(|_| QuorixError::IllegalArgument {
                reason: "artifact chunk count exceeds u32::MAX".to_string(),
            })?;
        let manifest = ModelArtifactManifest {
            model_id: model_id.into(),
            version: version.into(),
            total_bytes: artifact.len() as u64,
            chunk_size,
            chunk_count,
            chunk_checksums,
            artifact_checksum_xxh3_128,
            format,
            task_type,
        };
        Ok((manifest, chunks))
    }

    /// Registers a new model record in [`ModelLifecycleState::Registered`].
    pub fn register_model(&mut self, metadata: ModelMetadata) -> Result<(), QuorixError> {
        if metadata.model_id.trim().is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "model_id must not be empty".to_string(),
            });
        }
        if metadata.manifest.chunk_size == 0 {
            return Err(QuorixError::IllegalArgument {
                reason: "manifest chunk_size must be > 0".to_string(),
            });
        }
        if metadata.manifest.chunk_checksums.len() != metadata.manifest.chunk_count as usize {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "manifest chunk_checksums length ({}) does not match chunk_count ({})",
                    metadata.manifest.chunk_checksums.len(),
                    metadata.manifest.chunk_count
                ),
            });
        }
        if self.models.contains_key(&metadata.model_id) {
            return Err(QuorixError::ResourceAlreadyExists {
                resource_type: "ml_model".to_string(),
                resource_id: metadata.model_id,
                index_uuid: None,
                reason: "model is already registered".to_string(),
            });
        }
        let model_id = metadata.model_id.clone();
        self.models.insert(
            model_id,
            StoredModelRecord {
                metadata,
                state: ModelLifecycleState::Registered,
                chunks: BTreeMap::new(),
                node_deployments: BTreeMap::new(),
            },
        );
        Ok(())
    }

    /// Uploads and verifies a single model chunk against both its own digest and the manifest.
    pub fn put_chunk(&mut self, model_id: &str, chunk: ModelChunk) -> Result<(), QuorixError> {
        chunk.verify()?;
        let record = self
            .models
            .get_mut(model_id)
            .ok_or_else(|| model_not_found(model_id))?;

        let idx = chunk.chunk_number as usize;
        let expected_checksum = record
            .metadata
            .manifest
            .chunk_checksums
            .get(idx)
            .ok_or_else(|| QuorixError::IllegalArgument {
                reason: format!(
                    "chunk_number {} out of range for model '{model_id}' (chunk_count = {})",
                    chunk.chunk_number, record.metadata.manifest.chunk_count
                ),
            })?;

        if &chunk.checksum_xxh3_128 != expected_checksum {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "model '{model_id}' chunk {} does not match manifest XXH3-128: expected {expected_checksum}, got {}",
                    chunk.chunk_number, chunk.checksum_xxh3_128
                ),
                caused_by: None,
            });
        }

        record.chunks.insert(chunk.chunk_number, chunk);
        Ok(())
    }

    /// Reassembles all uploaded chunks in order and verifies total length, every chunk checksum,
    /// and the full-artifact `XXH3-128` digest.
    pub fn reassemble_and_verify(&self, model_id: &str) -> Result<Vec<u8>, QuorixError> {
        let record = self
            .models
            .get(model_id)
            .ok_or_else(|| model_not_found(model_id))?;
        let manifest = &record.metadata.manifest;

        let mut out = Vec::with_capacity(manifest.total_bytes as usize);
        for chunk_num in 0..manifest.chunk_count {
            let chunk =
                record
                    .chunks
                    .get(&chunk_num)
                    .ok_or_else(|| QuorixError::IllegalArgument {
                        reason: format!("model '{model_id}' is missing chunk {chunk_num}"),
                    })?;
            chunk.verify()?;
            let expected = &manifest.chunk_checksums[chunk_num as usize];
            if &chunk.checksum_xxh3_128 != expected {
                return Err(QuorixError::StorageCorruption {
                    reason: format!(
                        "model '{model_id}' chunk {chunk_num} checksum mismatch against manifest"
                    ),
                    caused_by: None,
                });
            }
            out.extend_from_slice(&chunk.data);
        }

        if out.len() as u64 != manifest.total_bytes {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "model '{model_id}' reassembled byte length mismatch: expected {}, got {}",
                    manifest.total_bytes,
                    out.len()
                ),
                caused_by: None,
            });
        }

        let actual_full = compute_xxh3_128_hex(&out);
        if actual_full != manifest.artifact_checksum_xxh3_128 {
            return Err(QuorixError::StorageCorruption {
                reason: format!(
                    "model '{model_id}' full-artifact XXH3-128 mismatch: expected {}, got {actual_full}",
                    manifest.artifact_checksum_xxh3_128
                ),
                caused_by: None,
            });
        }

        Ok(out)
    }

    /// Transitions a complete model into [`ModelLifecycleState::Deploying`] across `target_nodes`.
    pub fn begin_deploy(
        &mut self,
        model_id: &str,
        target_nodes: &[String],
    ) -> Result<(), QuorixError> {
        if target_nodes.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "target_nodes must not be empty".to_string(),
            });
        }
        // Verify completeness and integrity before deploying.
        let _ = self.reassemble_and_verify(model_id)?;

        let record = self
            .models
            .get_mut(model_id)
            .ok_or_else(|| model_not_found(model_id))?;

        match &record.state {
            ModelLifecycleState::Registered
            | ModelLifecycleState::Undeployed
            | ModelLifecycleState::DeployFailed { .. } => {}
            other => {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "cannot begin deploy for model '{model_id}' from state {other:?}"
                    ),
                });
            }
        }

        record.state = ModelLifecycleState::Deploying;
        record.node_deployments.clear();
        for node_id in target_nodes {
            record.node_deployments.insert(
                node_id.clone(),
                NodeDeploymentStatus {
                    node_id: node_id.clone(),
                    state: ModelLifecycleState::Deploying,
                    error: None,
                },
            );
        }
        Ok(())
    }

    /// Records successful deployment on `node_id`. Transitions the model to
    /// [`ModelLifecycleState::Deployed`] once all target nodes report deployed.
    pub fn mark_node_deployed(&mut self, model_id: &str, node_id: &str) -> Result<(), QuorixError> {
        let record = self
            .models
            .get_mut(model_id)
            .ok_or_else(|| model_not_found(model_id))?;
        let status = record.node_deployments.get_mut(node_id).ok_or_else(|| {
            QuorixError::ResourceNotFound {
                resource_type: "ml_node_deployment".to_string(),
                resource_id: format!("{model_id}@{node_id}"),
                reason: format!("node '{node_id}' is not targeted for model '{model_id}'"),
            }
        })?;
        status.state = ModelLifecycleState::Deployed;
        status.error = None;

        if !record.node_deployments.is_empty()
            && record
                .node_deployments
                .values()
                .all(|n| matches!(n.state, ModelLifecycleState::Deployed))
        {
            record.state = ModelLifecycleState::Deployed;
        }
        Ok(())
    }

    /// Records deployment failure on `node_id` and transitions the model to
    /// [`ModelLifecycleState::DeployFailed`].
    pub fn mark_node_failed(
        &mut self,
        model_id: &str,
        node_id: &str,
        reason: impl Into<String>,
    ) -> Result<(), QuorixError> {
        let reason = reason.into();
        let record = self
            .models
            .get_mut(model_id)
            .ok_or_else(|| model_not_found(model_id))?;
        let status = record.node_deployments.get_mut(node_id).ok_or_else(|| {
            QuorixError::ResourceNotFound {
                resource_type: "ml_node_deployment".to_string(),
                resource_id: format!("{model_id}@{node_id}"),
                reason: format!("node '{node_id}' is not targeted for model '{model_id}'"),
            }
        })?;
        status.state = ModelLifecycleState::DeployFailed {
            reason: reason.clone(),
        };
        status.error = Some(reason.clone());
        record.state = ModelLifecycleState::DeployFailed { reason };
        Ok(())
    }

    /// Undeploys `model_id` from a specific node (when `node_id` is `Some`) or all nodes (`None`).
    pub fn undeploy(&mut self, model_id: &str, node_id: Option<&str>) -> Result<(), QuorixError> {
        let record = self
            .models
            .get_mut(model_id)
            .ok_or_else(|| model_not_found(model_id))?;

        match node_id {
            Some(target) => {
                let status = record.node_deployments.get_mut(target).ok_or_else(|| {
                    QuorixError::ResourceNotFound {
                        resource_type: "ml_node_deployment".to_string(),
                        resource_id: format!("{model_id}@{target}"),
                        reason: format!("node '{target}' is not tracked for model '{model_id}'"),
                    }
                })?;
                status.state = ModelLifecycleState::Undeployed;
                status.error = None;
                let any_deployed = record
                    .node_deployments
                    .values()
                    .any(|n| matches!(n.state, ModelLifecycleState::Deployed));
                if !any_deployed {
                    record.state = ModelLifecycleState::Undeployed;
                }
            }
            None => {
                for status in record.node_deployments.values_mut() {
                    status.state = ModelLifecycleState::Undeployed;
                    status.error = None;
                }
                record.state = ModelLifecycleState::Undeployed;
            }
        }
        Ok(())
    }

    /// Retrieves a stored model record by ID.
    #[must_use]
    pub fn get_record(&self, model_id: &str) -> Option<&StoredModelRecord> {
        self.models.get(model_id)
    }

    /// Lists all stored model records ordered by `model_id`.
    #[must_use]
    pub fn list_models(&self) -> Vec<&StoredModelRecord> {
        let mut records: Vec<&StoredModelRecord> = self.models.values().collect();
        records.sort_by(|a, b| a.metadata.model_id.cmp(&b.metadata.model_id));
        records
    }
}

fn model_not_found(model_id: &str) -> QuorixError {
    QuorixError::ResourceNotFound {
        resource_type: "ml_model".to_string(),
        resource_id: model_id.to_string(),
        reason: format!("model '{model_id}' is not registered"),
    }
}
