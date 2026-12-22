//! Integration tests of `quorix-cluster`: one program, one module per topic.

mod allocator_watermarks_dangling;
mod ccr_and_wlm;
mod failover_and_peer_recovery;
mod pinning_leases;
mod pull_based_ingestion;
mod remote_manifest_fencing;
mod remote_segment_store;
mod remote_translog_durability;
mod scatter_gather_and_ars;
mod segment_replication;
mod tree_reduce_and_tasks;
mod wal_and_doc_replication;
