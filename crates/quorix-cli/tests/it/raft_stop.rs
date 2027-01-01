//! A node whose Raft core stopped for good says so, so that its process can end and be started
//! again.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use quorix_common::durability::{Observer, observe};

use crate::cluster_support::{Cluster, NAMES, WAIT};

/// Fails the sync of the directory that holds the vote of one node, once.
#[derive(Default)]
struct VoteDisk {
    node_dir: OnceLock<PathBuf>,
    armed: AtomicBool,
}

impl Observer for VoteDisk {
    fn file_sync(&self, file: &File) -> io::Result<()> {
        file.sync_all()
    }

    fn dir_sync(&self, dir: &Path) -> io::Result<()> {
        let of_node = self.node_dir.get().is_some_and(|node| {
            dir.canonicalize()
                .is_ok_and(|dir| dir.starts_with(node) && dir.join("vote.bin").exists())
        });
        if of_node && self.armed.swap(false, Ordering::AcqRel) {
            return Err(io::Error::from_raw_os_error(5));
        }
        File::open(dir)?.sync_all()
    }

    fn wal_segment_bytes(&self) -> u64 {
        64 * 1024 * 1024
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_write_of_the_vote_is_reported_and_a_restart_gets_over_it() {
    let disk = Arc::new(VoteDisk::default());
    observe(Some(Arc::clone(&disk) as Arc<dyn Observer>));
    let mut cluster = Cluster::start("raft-stop").await;
    let leader_id = cluster
        .node("a")
        .cluster_core()
        .expect("clustered")
        .leader_id()
        .expect("a formed cluster has a leader");
    let leader = cluster.name_of(&leader_id);
    let victim = NAMES
        .into_iter()
        .find(|name| *name != leader)
        .expect("three nodes");
    disk.node_dir
        .set(cluster.dir.0.join(victim).canonicalize().expect("node dir"))
        .expect("set once");

    // The election that follows the loss of the leader makes the victim write its vote.
    disk.armed.store(true, Ordering::Release);
    cluster.stop(leader).await;
    let reason = tokio::time::timeout(WAIT, cluster.node(victim).failed())
        .await
        .expect("the node does not say that its Raft core stopped");
    assert!(reason.starts_with("raft stopped"), "{reason}");

    cluster.stop(victim).await;
    cluster.restart(victim).await;
    cluster.restart(leader).await;
    cluster.wait_formed().await;
    cluster.shutdown().await;
    observe(None);
}
