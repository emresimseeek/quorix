//! Unified `quorix` server, observability, and migration CLI binary crate.

#![deny(unsafe_code)]

pub mod alloc_trim;
pub mod cluster_boot;
pub mod config;
pub mod health;
pub mod keystore;
pub mod logging;
pub mod migrate;
pub mod node;
mod recovery_files;
pub mod storage_backend;

pub use cluster_boot::{
    ClusterRaftStore, ClusterStorage, HttpReply, MultiNodeClusterHarness, QuorixClusterNode,
    QuorixConfig, http_request,
};
pub use config::{
    CheckConfigArgs, CliAction, CliArgs, ConfigDiagnostic, ConfigDiagnosticKind,
    ConfigDiagnosticsReport, ConfigWarning, DiskWatermarks, HealthArgs, HotReloadableTlsConfig,
    NodeConfig, NodeHttpTlsConfig, ThreadPoolOverrides, TransportTlsConfig, diagnose_config_file,
    diagnose_opensearch_config, format_config_diagnostics, help_text, metadata_state_dir,
    parse_cli_args, stripe_shard_dir,
};
pub use health::execute_health_command;
pub use keystore::{
    DEFAULT_KEK_ID, DEFAULT_KEYSTORE_PATH, KeystoreCommand, execute_keystore_command,
    keystore_help_text, parse_keystore_args,
};
pub use logging::{LogLevel, NodeLogger};
pub use migrate::{
    CloneMetaArgs, CloneMetaReport, CloneOperation, CompatibilityLevel, DEFAULT_SHADOW_CONCURRENCY,
    DEFAULT_SNAPSHOT_IMPORT_BATCH_SIZE, DocIdParity, ErrorCounts, HitCountSummary,
    HttpClientConfig, IndexCountParity, IndexListParity, LatencySummary, MAX_SHADOW_SAMPLE_RATE,
    MIN_SHADOW_SAMPLE_RATE, MappingFieldDiff, MappingParity, MigrateCommand, MigrateHttpClient,
    MigrateHttpError, MigrateOutput, PreflightArgs, PreflightFinding, PreflightReport,
    PreflightSummary, QueryParityResult, RankingParity, RankingSummary, ReindexArgs,
    ReindexIndexResult, ReindexReport, ShadowDiffArgs, ShadowDiffReport, ShadowLatency,
    ShadowLatencyPair, ShadowMismatch, ShadowQuery, SnapshotBlobCheck, SnapshotImportArgs,
    SnapshotImportReport, SnapshotIndexResult, SourceHashMismatch, SourceHashParity, StatusCode,
    VerifyArgs, VerifyOptions, VerifyQuery, VerifyReport, execute_migrate_command,
    format_clone_meta_report, format_preflight_report, format_reindex_report,
    format_shadow_diff_report, format_snapshot_import_report, format_verify_report, kendall_tau,
    load_shadow_queries_ndjson, migrate_help_text, parse_migrate_args, run_clone_meta,
    run_preflight, run_reindex, run_shadow_diff, run_shadow_diff_with_clients, run_snapshot_import,
    run_snapshot_import_with_store, run_verify,
};
pub use node::QuorixNode;
pub use storage_backend::{DEFAULT_WAL_SEGMENT_BYTES, DiskNodePersistence, RecoveredIndexData};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-cli";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_storage::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_search::CRATE_NAME,
    quorix_transport::CRATE_NAME,
    quorix_raft::CRATE_NAME,
    quorix_cluster::CRATE_NAME,
    quorix_security::CRATE_NAME,
    quorix_plugins::CRATE_NAME,
    quorix_http::CRATE_NAME,
];

/// Returns the formatted version banner for the `quorix` CLI binary.
#[must_use]
pub fn version_banner() -> String {
    format!(
        "{} v{} (OpenSearch 3.10.1 / Lucene 10.6.0 compatibility target)",
        CRATE_NAME,
        env!("CARGO_PKG_VERSION")
    )
}

#[cfg(test)]
mod tests {
    use super::{CRATE_NAME, version_banner};

    #[test]
    fn banner_contains_crate_name() {
        assert_eq!(CRATE_NAME, "quorix-cli");
        assert!(version_banner().contains("quorix-cli"));
    }
}
