//! OpenRaft MetadataStore, coarse CoW ClusterState, PutMappingDelta, and virtual bucket leases.

pub mod bootstrap;
mod codec;
pub mod liveness;
pub mod log_storage;
pub mod mapping_barrier;
pub mod mapping_delta;
pub mod membership;
pub mod metadata_store;
pub mod network;
pub mod phi_accrual;
pub mod secrets;
pub mod secrets_store;
pub mod snapshot_stream;
pub mod state_codec;
pub mod state_machine;
pub mod timing;
pub mod types;

pub use bootstrap::{
    BootstrapAction, ClusterBootstrapConfig, bootstrap_cluster_node, ensure_fresh_for_bootstrap,
    has_durable_raft_state,
};

pub use liveness::{
    ClusterLivenessTracker, DEFAULT_DELAYED_TIMEOUT_MS, DEFAULT_SUSPECT_PHI_FACTOR, LivenessConfig,
    MonotonicLivenessTracker, NodeFailureAction, NodeLivenessState, NodeRoleSet,
};
pub use log_storage::{
    COMMITTED_FILENAME, LOG_FILENAME, LogScanReport, PURGED_FILENAME, QuorixRaftLogReader,
    QuorixRaftLogStorage, VOTE_FILENAME, inspect_log_file,
};
pub use mapping_barrier::{
    MappingVersionBarrier, Plane2ApplyReceipt, Plane2ReplicaWalApplier, Plane2WalFrame,
};
pub use mapping_delta::{
    CanonicalPutMappingDelta, CanonicalPutMappingDeltaProto, DocMappingGroup, DocMappingGroupProto,
    FieldAttributeProto, FieldMappingEntry, FieldMappingEntryProto, GroupApplyOutcome,
    PutMappingBatchResult,
};
pub use membership::{
    ClusterManagerMembership, DEFAULT_CATCHUP_POLL_INTERVAL, DEFAULT_MAX_CATCHUP_LAG_ENTRIES,
    MembershipJoinOutcome, MembershipPolicy, StepDownOutcome,
};
pub use metadata_store::{
    DeltaForwarder, LocalClusterRouter, OpenRaftMetadataStore, QuorixRaftHandle,
};
pub use network::{
    DEFAULT_SNAPSHOT_CHUNK_BYTES, MAX_RPC_BYTES, MAX_SNAPSHOT_BYTES, MAX_SNAPSHOT_CHUNK_BYTES,
    RaftRpcKind, RaftRpcServer, RaftTransport, TransportNetworkFactory,
};
pub use phi_accrual::{
    DEFAULT_ACCEPTABLE_HEARTBEAT_PAUSE_MS, DEFAULT_HEARTBEAT_INTERVAL_MS, DEFAULT_MAX_SAMPLE_SIZE,
    DEFAULT_MIN_STD_DEV_MS, DEFAULT_PHI_THRESHOLD, PhiAccrualConfig, PhiAccrualDetector,
    neg_log10_normal_upper_tail,
};
pub use secrets::{
    AeadAlgorithm, DEK_LEN, EncryptedSecretEnvelope, KeyEncryptionProvider, KeystoreSecretInfo,
    LocalNodeKeystore, MockKmsProvider, NONCE_LEN, SecretRoleScope, TAG_LEN, WrappedDek,
    ZeroizingDek, ZeroizingSecret, build_payload_aad, build_wrap_aad,
};
pub use secrets_store::{
    SECRET_KEY_PREFIX, SecretRotateDekCommand, SecretStoreReply, decode_secret_envelope,
    encode_secret_envelope, filter_secrets_for_role, secret_storage_key,
};
pub use snapshot_stream::{
    CHUNK_FRAME_HEADER_LEN, CHUNK_STREAM_MAGIC, DEFAULT_INDICES_PER_CHUNK, DEFAULT_MAX_CHUNK_BYTES,
    DecodedSnapshot, HARD_MAX_CHUNK_BYTES, SnapshotChunk, SnapshotChunkFrameProto,
    SnapshotChunkReceiver, SnapshotChunkSender, SnapshotHeaderChunk, SnapshotIndexChunk,
    SnapshotStreamConfig, SnapshotStreamStats, SnapshotTrailerChunk, is_chunked_snapshot,
};
pub use state_codec::{
    CLUSTER_STATE_DELTA_OP, RaftDeltaReply, SET_CLUSTER_VERSION_OP, SerializableClusterState,
};
pub use state_machine::{
    QuorixRaftSnapshotBuilder, QuorixRaftStateMachine, SNAPSHOT_FILENAME,
    check_snapshot_placement_version,
};
pub use timing::RaftTimingConfig;
pub use types::{
    QuorixRaftNode, QuorixRaftTypeConfig, RaftCommand, RaftCommandProto, RaftCommandResponse,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-raft";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_storage::CRATE_NAME,
    quorix_transport::CRATE_NAME,
];

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "quorix-raft");
    }
}
