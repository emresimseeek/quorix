//! A snapshot build runs beside the state machine worker, so `snapshot.bin` can be written by a
//! build and by the install of a leader's snapshot at the same time.

use std::collections::VecDeque;
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Waker};

use openraft::EntryPayload;
use openraft::storage::{RaftSnapshotBuilder, RaftStateMachine};
use openraft::type_config::alias::{EntryOf, LeaderIdOf, LogIdOf, SnapshotOf};
use openraft::vote::RaftLeaderId;
use quorix_common::QuorixResult;
use quorix_raft::{QuorixRaftStateMachine, QuorixRaftTypeConfig, RaftCommand};
use quorix_storage::{MmapSlice, OpenFlags, SimStorageIo, StorageIo};
use tokio::sync::Semaphore;

type QEntry = EntryOf<QuorixRaftTypeConfig>;
type Applied = (
    QEntry,
    Option<openraft::storage::ApplyResponder<QuorixRaftTypeConfig>>,
);

/// [`SimStorageIo`] that stops one writer of the snapshot's temporary file, right after it has
/// opened the file.
struct GatedStorage {
    inner: SimStorageIo,
    armed: AtomicBool,
    gate: Semaphore,
}

impl GatedStorage {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: SimStorageIo::new(),
            armed: AtomicBool::new(false),
            gate: Semaphore::new(0),
        })
    }
}

impl StorageIo for GatedStorage {
    type File = <SimStorageIo as StorageIo>::File;

    async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        self.inner.open_direct(path, flags).await
    }

    async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let file = self.inner.open_buffered(path, flags).await?;
        if path.ends_with("snapshot.bin.tmp") && self.armed.swap(false, Ordering::SeqCst) {
            self.gate
                .acquire()
                .await
                .expect("gate is never closed")
                .forget();
        }
        Ok(file)
    }

    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice> {
        self.inner.mmap_read_only(path).await
    }

    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
        self.inner.preallocate_zeroed(file, len).await
    }

    async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
        self.inner.fsync_dir(dir).await
    }

    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
        self.inner.atomic_rename(from, to).await
    }

    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
        self.inner.read_dir(dir).await
    }

    async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
        self.inner.remove_file(path).await
    }
}

struct Entries(VecDeque<io::Result<Applied>>);

impl futures_core::Stream for Entries {
    type Item = io::Result<Applied>;

    fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(self.0.pop_front())
    }
}

fn log_id(index: u64) -> LogIdOf<QuorixRaftTypeConfig> {
    LogIdOf::<QuorixRaftTypeConfig>::new(
        LeaderIdOf::<QuorixRaftTypeConfig>::new(1, 1).to_committed(),
        index,
    )
}

async fn apply<S: StorageIo>(
    sm: &mut QuorixRaftStateMachine<S>,
    indexes: std::ops::RangeInclusive<u64>,
) {
    let entries = indexes.map(|index| {
        let entry = QEntry {
            log_id: log_id(index),
            payload: EntryPayload::Normal(RaftCommand::Put {
                key: format!("key-{index}"),
                value: vec![b'v'; 100],
            }),
        };
        Ok((entry, None))
    });
    sm.apply(Entries(entries.collect())).await.expect("apply");
}

fn dir() -> PathBuf {
    PathBuf::from("/raft")
}

async fn open(storage: &Arc<GatedStorage>) -> QuorixRaftStateMachine<GatedStorage> {
    storage
        .inner
        .create_dir_all(&dir())
        .expect("create_dir_all");
    QuorixRaftStateMachine::open(Arc::clone(storage), dir())
        .await
        .expect("the state machine opens")
}

/// The snapshot a leader that has applied the entries up to `last` sends.
async fn leader_snapshot(last: u64) -> SnapshotOf<QuorixRaftTypeConfig, std::io::Cursor<Vec<u8>>> {
    let mut sm = open(&GatedStorage::new()).await;
    apply(&mut sm, 1..=last).await;
    let mut builder = sm.get_snapshot_builder().await;
    builder.build_snapshot().await.expect("leader build")
}

fn poll_once<F: Future>(future: Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

#[tokio::test]
async fn a_build_that_ends_late_does_not_replace_a_newer_snapshot() {
    let storage = GatedStorage::new();
    let mut sm = open(&storage).await;
    apply(&mut sm, 1..=2).await;
    let mut builder = sm.get_snapshot_builder().await;

    let snapshot = leader_snapshot(50).await;
    sm.install_snapshot(&snapshot.meta, snapshot.snapshot)
        .await
        .expect("install");
    builder.build_snapshot().await.expect("build");

    let mut reopened = open(&storage).await;
    let (applied, _) = reopened.applied_state().await.expect("applied_state");
    assert_eq!(applied, Some(log_id(50)));
}

#[tokio::test]
async fn an_install_during_a_build_leaves_a_snapshot_that_opens() {
    let storage = GatedStorage::new();
    let mut sm = open(&storage).await;
    apply(&mut sm, 1..=2).await;
    let mut builder = sm.get_snapshot_builder().await;
    let snapshot = leader_snapshot(50).await;

    storage.armed.store(true, Ordering::SeqCst);
    let mut build = pin!(builder.build_snapshot());
    assert!(poll_once(build.as_mut()).is_pending(), "the build is held");
    let mut install = pin!(sm.install_snapshot(&snapshot.meta, snapshot.snapshot));
    // It finishes here when nothing makes it wait for the build.
    let installed = poll_once(install.as_mut());
    storage.gate.add_permits(1);
    build.await.expect("build");
    match installed {
        Poll::Ready(result) => result.expect("install"),
        Poll::Pending => install.await.expect("install"),
    }

    let mut reopened = open(&storage).await;
    let (applied, _) = reopened.applied_state().await.expect("applied_state");
    assert_eq!(applied, Some(log_id(50)));
}
