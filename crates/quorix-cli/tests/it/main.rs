//! Integration tests of `quorix-cli`: one program, one module per topic.

mod cli_lifecycle;
mod cluster_aggs;
mod cluster_by_query_auth;
mod cluster_convert;
mod cluster_jobs;
mod cluster_jobs_secure;
mod cluster_nodes;
mod cluster_refresh;
mod cluster_replication;
mod cluster_retry;
mod cluster_safety;
mod cluster_search;
mod cluster_snapshot;
mod cluster_spread;
mod cluster_sql;
mod cluster_support;
mod double_crash_recovery;
mod migrate_cli;
mod migrate_reindex_verify;
mod migrate_snapshot_shadow;
mod periodic_refresh;
mod security_and_tls_cli;
mod server_process;
mod shard_units;
mod snapshot_data;
mod split_files;
