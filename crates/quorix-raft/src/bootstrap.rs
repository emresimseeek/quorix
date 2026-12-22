//! Cluster Manager bootstrap discovery and double-bootstrap protection.
//!
//! Mirrors OpenSearch's `discovery.seed_hosts` and `cluster.initial_cluster_manager_nodes`
//! settings while enforcing:
//! 1. Non-empty, deduplicated, validated initial Cluster Manager lists.
//! 2. Deterministic bootstrap-initiator selection (lexicographically smallest configured node
//!    name) to avoid concurrent initialization races.
//! 3. Strict refusal to re-bootstrap when durable Raft state (`vote.bin`, `log.bin`,
//!    `committed.bin`, or `snapshot.bin`) already exists on disk.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;

use quorix_common::{QuorixError, QuorixResult};
use quorix_storage::StorageIo;

use crate::codec::file_exists;
use crate::log_storage::{COMMITTED_FILENAME, LOG_FILENAME, VOTE_FILENAME};
use crate::metadata_store::OpenRaftMetadataStore;
use crate::state_machine::SNAPSHOT_FILENAME;
use crate::types::QuorixRaftNode;

/// Discovery and initial quorum configuration for Cluster Manager bootstrap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterBootstrapConfig {
    /// Seed peer addresses (`discovery.seed_hosts`).
    pub seed_hosts: Vec<String>,
    /// Initial Cluster Manager node identifiers (`cluster.initial_cluster_manager_nodes`).
    pub initial_cluster_manager_nodes: Vec<String>,
}

/// Action taken by [`bootstrap_cluster_node`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BootstrapAction {
    /// This node deterministically initialized the fresh cluster quorum.
    InitializedCluster {
        /// Initial voter node IDs.
        initial_voters: BTreeSet<u64>,
    },
    /// This node is not the bootstrap initiator; it should discover the elected leader via
    /// `seed_hosts` and join using Learner-first promotion.
    AwaitSeedOrJoinAsLearner {
        /// Deterministic bootstrap initiator node name.
        initiator_node: String,
    },
    /// Durable Raft state already exists on disk; bootstrap was skipped to prevent split-brain.
    RecoveredExistingState,
}

impl ClusterBootstrapConfig {
    /// Constructs a new [`ClusterBootstrapConfig`].
    #[must_use]
    pub fn new(seed_hosts: Vec<String>, initial_cluster_manager_nodes: Vec<String>) -> Self {
        Self {
            seed_hosts,
            initial_cluster_manager_nodes,
        }
    }

    /// Validates `seed_hosts` and `initial_cluster_manager_nodes`.
    pub fn validate(&self) -> QuorixResult<()> {
        if self.initial_cluster_manager_nodes.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "cluster.initial_cluster_manager_nodes must not be empty".to_owned(),
            });
        }
        if self.seed_hosts.is_empty() {
            return Err(QuorixError::IllegalArgument {
                reason: "discovery.seed_hosts must not be empty".to_owned(),
            });
        }

        let mut seen_managers = BTreeSet::new();
        for name in &self.initial_cluster_manager_nodes {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: "cluster.initial_cluster_manager_nodes contains an empty node name"
                        .to_owned(),
                });
            }
            if !seen_managers.insert(trimmed.to_owned()) {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "cluster.initial_cluster_manager_nodes contains duplicate node '{trimmed}'"
                    ),
                });
            }
        }

        for host in &self.seed_hosts {
            if host.trim().is_empty() {
                return Err(QuorixError::IllegalArgument {
                    reason: "discovery.seed_hosts contains an empty host entry".to_owned(),
                });
            }
        }

        Ok(())
    }

    /// Returns the deterministic bootstrap initiator (lexicographically smallest name in
    /// `initial_cluster_manager_nodes`).
    pub fn bootstrap_initiator(&self) -> Option<&str> {
        self.initial_cluster_manager_nodes
            .iter()
            .map(String::as_str)
            .min()
    }

    /// Returns `true` when `local_node_name` is the deterministic bootstrap initiator.
    #[must_use]
    pub fn is_bootstrap_initiator(&self, local_node_name: &str) -> bool {
        self.bootstrap_initiator() == Some(local_node_name)
    }
}

/// Returns `true` if any durable OpenRaft state file exists inside `dir`.
pub async fn has_durable_raft_state<S: StorageIo>(storage: &S, dir: &Path) -> io::Result<bool> {
    for filename in [
        VOTE_FILENAME,
        LOG_FILENAME,
        COMMITTED_FILENAME,
        SNAPSHOT_FILENAME,
    ] {
        if file_exists(storage, dir, filename).await? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Refuses to bootstrap if durable Raft state already exists in `dir`.
pub async fn ensure_fresh_for_bootstrap<S: StorageIo>(storage: &S, dir: &Path) -> QuorixResult<()> {
    let exists =
        has_durable_raft_state(storage, dir)
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!(
                    "failed to inspect durable Raft state in {}: {err}",
                    dir.display()
                ),
                caused_by: None,
            })?;
    if exists {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "refusing to double-bootstrap: durable Raft state already exists in {}",
                dir.display()
            ),
        });
    }
    Ok(())
}

/// Validates `config`, skips bootstrap with [`BootstrapAction::RecoveredExistingState`] when durable
/// state already exists, and deterministically initializes the cluster on the designated bootstrap seed node.
///
/// Non-seed nodes return [`BootstrapAction::AwaitSeedOrJoinAsLearner`] and must join through
/// `OpenRaftMetadataStore::join_cluster_manager`.
pub async fn bootstrap_cluster_node<S: StorageIo>(
    store: &OpenRaftMetadataStore<S>,
    storage: &S,
    dir: &Path,
    config: &ClusterBootstrapConfig,
    local_node_name: &str,
    initial_members: BTreeMap<u64, QuorixRaftNode>,
) -> QuorixResult<BootstrapAction> {
    config.validate()?;
    let existing =
        has_durable_raft_state(storage, dir)
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!(
                    "failed to inspect durable Raft state in {}: {err}",
                    dir.display()
                ),
                caused_by: None,
            })?;
    if existing {
        return Ok(BootstrapAction::RecoveredExistingState);
    }

    if initial_members.len() != config.initial_cluster_manager_nodes.len() {
        return Err(QuorixError::IllegalArgument {
            reason: format!(
                "initial_members count ({}) does not match cluster.initial_cluster_manager_nodes count ({})",
                initial_members.len(),
                config.initial_cluster_manager_nodes.len()
            ),
        });
    }

    let initiator = config
        .bootstrap_initiator()
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: "cluster.initial_cluster_manager_nodes must not be empty".to_owned(),
        })?;

    if local_node_name != initiator {
        return Ok(BootstrapAction::AwaitSeedOrJoinAsLearner {
            initiator_node: initiator.to_owned(),
        });
    }

    let initial_voters: BTreeSet<u64> = initial_members.keys().copied().collect();
    store
        .raft()
        .initialize(initial_members)
        .await
        .map_err(|err| QuorixError::ServiceUnavailable {
            reason: format!("failed to initialize Raft cluster on seed '{local_node_name}': {err}"),
        })?;

    Ok(BootstrapAction::InitializedCluster { initial_voters })
}
