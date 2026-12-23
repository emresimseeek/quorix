//! Integration tests of `quorix-storage`: one program, one module per topic.

mod commit_recovery;
mod foyer_hybrid_cache;
mod object_store_cas_and_faults;
mod object_store_https;
mod sim_storage_dst;
mod storage_io_conformance;
mod wal_codec_replay;
mod wal_group_commit;
