//! Integration tests of `quorix-raft`: one binary, one module per topic.

mod support;

mod cluster_join_and_restart;
mod data_of_1_0;
mod encrypted_secrets;
mod failover;
mod mapping_delta_and_barrier;
mod membership_and_streaming_snapshots;
mod openraft_metadata_store;
mod phi_accrual_liveness;
mod raft_storage_durability;
mod snapshot_file;
