//! Files written by 1.0.0: the log of a node of a three node cluster with three indices, and a
//! snapshot that 1.0.0 wrote of the same state.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use quorix_common::{ClusterState, MetadataStore};
use quorix_raft::{QuorixRaftStateMachine, SNAPSHOT_FILENAME};
use quorix_storage::SimStorageIo;

use crate::membership_and_streaming_snapshots::{snapshot_config, write_sim_file};
use crate::support::{HANG_LIMIT, Router, open_node, uuid_from_u64};

const LOG: &[u8] = include_bytes!("fixtures/v1_0_0/raft_log.bin");
const COMMITTED: &[u8] = include_bytes!("fixtures/v1_0_0/committed.bin");
const SNAPSHOT: &[u8] = include_bytes!("fixtures/v1_0_0/snapshot.bin");

async fn storage_with(files: &[(&str, &[u8])]) -> (Arc<SimStorageIo>, PathBuf) {
    let storage = Arc::new(SimStorageIo::new());
    let dir = PathBuf::from("/of-1-0");
    storage.create_dir_all(&dir).expect("create_dir_all");
    for (name, bytes) in files {
        write_sim_file(storage.as_ref(), &dir.join(Path::new(name)), bytes).await;
    }
    (storage, dir)
}

async fn of_the_snapshot() -> Arc<ClusterState> {
    let (storage, dir) = storage_with(&[(SNAPSHOT_FILENAME, SNAPSHOT)]).await;
    QuorixRaftStateMachine::open(storage, dir)
        .await
        .expect("a snapshot of 1.0.0 opens")
        .current_state()
}

#[tokio::test]
async fn a_snapshot_of_1_0_opens_without_a_placement_version() {
    let state = of_the_snapshot().await;
    assert_eq!(state.index_count(), 3);
    assert_eq!(state.placement_version, 0);
    assert_eq!(state.nodes.len(), 3);
    for name in ["alpha", "beta", "gamma"] {
        let meta = state.index_by_name(name).expect(name);
        assert!(meta.shard_allocations.is_empty(), "{name}");
        assert_eq!(meta.unit_count(), 1, "{name}");
        let encoded = serde_json::to_string(&**meta).expect("encode");
        assert!(!encoded.contains("\"shard_allocations\""), "{name}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_log_of_1_0_applies_to_the_state_1_0_made_of_it() {
    let expected = of_the_snapshot().await;
    let (storage, dir) = storage_with(&[("raft_log.bin", LOG), ("committed.bin", COMMITTED)]).await;
    let router = Router::new();
    let (node, _, _) = open_node(
        &router,
        storage,
        dir,
        1,
        uuid_from_u64(1),
        "quorix-cluster",
        snapshot_config("quorix-cluster"),
    )
    .await;
    // The node applies its committed log while it starts.
    tokio::time::timeout(HANG_LIMIT, async {
        while node.current_state().state_version < expected.state_version {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the log is applied");
    let state = node.current_state();
    assert_eq!(state.state_version, expected.state_version);
    assert_eq!(state.nodes, expected.nodes);
    assert_eq!(state.data_order, expected.data_order);
    assert_eq!(state.indices, expected.indices);
}
