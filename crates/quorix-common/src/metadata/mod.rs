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

use crate::error::QuorixResult;

mod local_wal;
mod state;
mod templates;

#[cfg(test)]
mod tests;

pub use local_wal::{LocalWalMetadataStore, WalRecoveryStats};
pub use state::{
    ApplyOutcome, ClusterState, ClusterStateDelta, DEFAULT_COERCE, DEFAULT_IGNORE_MALFORMED,
    DEFAULT_MAPPING_DEPTH_LIMIT, DEFAULT_NUMBER_OF_REPLICAS, DEFAULT_NUMBER_OF_SHARDS,
    DEFAULT_REFRESH_INTERVAL_MS, DEFAULT_TOTAL_FIELDS_LIMIT, DocMappingGroup, DynamicMappingMode,
    DynamicTemplate, FieldMapping, FieldType, IndexMapping, IndexMetadata, IndexSettings,
    IndexSettingsUpdate, KnnCompressionLevel, KnnDataType, KnnEngine, KnnMethodName,
    KnnMethodParameters, KnnMethodSpec, KnnSpaceType, KnnVectorConfig, KnnVectorMode,
    MappingGroupRejection, MappingRejectionReason, PutMappingDelta, ShardRouting, ShardState,
};
pub use templates::{
    AliasAction, AliasDefinition, ComponentTemplate, DEFAULT_DATA_STREAM_TIMESTAMP_FIELD,
    DataStreamMetadata, DataStreamSpec, IndexTemplate, IngestPipelineMetadata, LegacyIndexTemplate,
    TemplateBody, patterns_overlap, wildcard_match,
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

    /// Waits until `current_state().security_epoch >= epoch` or `timeout` elapses.
    fn wait_for_security_epoch(
        &self,
        epoch: u64,
        timeout: Duration,
    ) -> BoxFuture<'_, QuorixResult<()>>;

    /// Validates, durably persists, and commits a [`ClusterStateDelta`].
    fn apply_delta(&self, delta: ClusterStateDelta) -> BoxFuture<'_, QuorixResult<ApplyOutcome>>;
}
