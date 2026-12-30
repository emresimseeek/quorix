//! Cluster metadata contracts, coarse Copy-on-Write [`ClusterState`], canonical
//! [`PutMappingDelta`] partial-apply, and the single-node crash-safe [`LocalWalMetadataStore`]
//!.
//!
//! # Example
//!
//! ```
//! use std::sync::Arc;
//! use std::time::Duration;
//!
//! use quorix_common::{
//!     ClusterStateDelta, IndexSettings, IndexUuid, LocalWalMetadataStore, MetadataStore,
//! };
//!
//! let store: Arc<dyn MetadataStore> = Arc::new(LocalWalMetadataStore::in_memory(
//!     IndexUuid::from_bytes([1u8; 16]),
//!     "quorix-doc-test",
//! ));
//! assert_eq!(store.current_state().state_version, 0);
//! assert!(store.current_state().index_by_name("logs").is_none());
//! let _ = (ClusterStateDelta::AdvanceSecurityEpoch { new_epoch: None }, IndexSettings::default(), Duration::from_secs(1));
//! ```

#![deny(unsafe_code)]

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::watch;

use crate::error::{QuorixError, QuorixResult};

pub mod allocation_rules;
mod cluster;
mod legacy_placement;
mod local_wal;
mod state;
mod templates;

#[cfg(test)]
mod cluster_tests;
#[cfg(test)]
mod tests;

pub use allocation_rules::{
    CLUSTER_CREATE_INDEX_AUTO_RELEASE, CLUSTER_CREATE_INDEX_BLOCK,
    DEFAULT_DISK_WATERMARK_FLOOD_STAGE, DEFAULT_DISK_WATERMARK_HIGH, DEFAULT_DISK_WATERMARK_LOW,
    DISK_ENABLE_FOR_SINGLE_DATA_NODE, DISK_INCLUDE_RELOCATIONS, DISK_REROUTE_INTERVAL,
    DISK_THRESHOLD_ENABLED, DISK_USAGE_CUSTOM_KIND, DISK_WATERMARK_FLOOD_STAGE,
    DISK_WATERMARK_HIGH, DISK_WATERMARK_LOW, DiskUsageLevel, DiskWatermarkValue, DiskWatermarks,
    NodeDiskUsage, SHARD_SIZE_ROUNDING_BYTES, VolumeDiskSpace, cluster_create_index_block,
    disk_usage_map, round_shard_size_up, transient_create_index_block,
};
pub use cluster::{
    COMPAT_108_ATTR, COMPAT_110_ATTR, COMPAT_SEMANTIC_OPTIONS_ATTR, ClusterNode, CopyMove,
    HISTORY_PLACEMENT_VERSION, INDEX_BALANCE_PLACEMENT_VERSION, IndexAllocation,
    LATEST_PLACEMENT_VERSION, MAX_CLUSTER_NODES, ML_ENCRYPTED_CREDENTIALS_ATTR, MovePlanner,
    PLACEMENT_VERSION, PRIMARY_TERM_PLACEMENT_VERSION, RESIZE_OWNER_CUSTOM_KIND,
    RESIZE_OWNER_PLACEMENT_VERSION, ResizeOwner, SHARD_PLACEMENT_VERSION, SPLIT_INDICES_ENABLED,
    STEP_ASIDE_PLACEMENT_VERSION, can_move_unit_copy, node_supports_108_features,
    node_supports_110_features, node_supports_encrypted_ml_credentials,
    node_supports_semantic_options, reported_placement_version, should_split_new_index,
    should_split_new_index_with,
};
pub use local_wal::{LocalWalMetadataStore, WalRecoveryStats};
pub use state::{
    ApplyOutcome, ClusterState, ClusterStateDelta, DEFAULT_COERCE, DEFAULT_IGNORE_MALFORMED,
    DEFAULT_MAPPING_DEPTH_LIMIT, DEFAULT_NUMBER_OF_REPLICAS, DEFAULT_NUMBER_OF_SHARDS,
    DEFAULT_REFRESH_INTERVAL_MS, DEFAULT_TOTAL_FIELDS_LIMIT, DocMappingGroup, DynamicMappingMode,
    DynamicTemplate, FieldMapping, FieldType, IndexMapping, IndexMetadata, IndexSettings,
    IndexSettingsUpdate, JoinConfig, KnnCompressionLevel, KnnDataType, KnnEngine, KnnMethodName,
    KnnMethodParameters, KnnMethodSpec, KnnSpaceType, KnnVectorConfig, KnnVectorMode, LeaderStamp,
    MappingGroupRejection, MappingRejectionReason, MappingRootUpdate, PutMappingDelta,
    ShardRouting, ShardState, StateTransition, is_leader_only_custom_kind, stage_mapping_group,
    validate_alias_name,
};
pub use templates::{
    AliasAction, AliasDefinition, ComponentTemplate, DEFAULT_DATA_STREAM_TIMESTAMP_FIELD,
    DataStreamMetadata, DataStreamSpec, IndexTemplate, IngestPipelineMetadata, LegacyIndexTemplate,
    TemplateBody, patterns_actually_overlap, patterns_overlap, wildcard_match,
};

/// Object-safe boxed `Send` future alias used on polymorphic boundary traits.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// `dyn`-compatible cluster metadata store contract.
///
/// Single-node setups run [`LocalWalMetadataStore`]; clustered nodes swap in `OpenRaftMetadataStore`
/// behind `Arc<dyn MetadataStore>` with zero caller rewrite.
pub trait MetadataStore: Send + Sync + 'static {
    /// Returns a lock-free snapshot of the latest committed [`ClusterState`].
    ///
    /// Callers must never hold references derived from guards across `.await` points; this
    /// method returns an owned `Arc<ClusterState>`.
    fn current_state(&self) -> Arc<ClusterState>;

    /// Returns the Unix epoch timestamp (milliseconds) of the last committed metadata contact.
    fn last_leader_contact_ms(&self) -> u64;

    /// Whether this node has joined and applied the leader's current committed state.
    ///
    /// Standalone stores with no cluster return `true`.
    fn is_caught_up(&self) -> bool {
        true
    }

    /// Waits until `current_state().security_epoch >= epoch` or `timeout` elapses.
    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>>;

    /// Validates, durably persists, and commits a [`ClusterStateDelta`].
    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>>;

    /// Subscribes to the `state_version` of the applied state; the value rises with every change.
    ///
    /// The default is for stores that cannot announce changes: the receiver never changes.
    fn subscribe(&self) -> watch::Receiver<u64> {
        watch::channel(self.current_state().state_version).1
    }

    /// Waits until the applied `state_version` is at least `version`, or fails when `timeout`
    /// elapses first. Must be awaited inside a Tokio runtime (it uses the Tokio timer).
    fn wait_for_state_version(
        &self,
        version: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>> {
        let mut rx = self.subscribe();
        Box::pin(async move {
            let timed_out = |seen: u64| QuorixError::Timeout {
                reason: format!(
                    "timed out after {timeout:?} waiting for state_version {version} (current: {seen})"
                ),
            };
            if *rx.borrow_and_update() >= version {
                return Ok(());
            }
            let reached = {
                let waited =
                    tokio::time::timeout(timeout, rx.wait_for(|seen| *seen >= version)).await;
                match waited {
                    Ok(Ok(_)) => Some(true),
                    Ok(Err(_)) => None,
                    Err(_) => Some(false),
                }
            };
            match reached {
                Some(true) => Ok(()),
                Some(false) => {
                    let seen = *rx.borrow();
                    Err(timed_out(seen))
                }
                None => Err(QuorixError::ServiceUnavailable {
                    reason: "metadata store shut down while waiting for state_version".to_owned(),
                }),
            }
        })
    }
}
