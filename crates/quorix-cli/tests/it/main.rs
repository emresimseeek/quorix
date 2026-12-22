//! Integration tests of `quorix-cli`: one program, one module per topic.

mod cli_lifecycle;
mod double_crash_recovery;
mod migrate_cli;
mod migrate_reindex_verify;
mod migrate_snapshot_shadow;
mod multinode_ha_boot;
mod periodic_refresh;
mod security_and_tls_cli;
mod server_process;
