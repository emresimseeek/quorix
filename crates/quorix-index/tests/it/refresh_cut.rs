//! A refresh publishes a point-in-time cut: every write and delete is either entirely part of
//! it or entirely left for the next refresh, so the visible document count never moves while
//! documents are overwritten.
//!
//! The model below registers segments and applies tombstones exactly as the engine does: it
//! skips the segments sealed after the cut and drains only the tombstones up to the cut.

#![deny(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use quorix_common::{
    PrimaryTerm, QuorixClock, QuorixResult, SegmentUlid, SeqNo, ShardId, SimClock, SimRng,
};
use quorix_index::{
    ConcurrencyCheck, DocOpType, DocumentId, DwptBuffer, DwptDocument, DwptFlushSink, DwptPool,
    DwptPoolConfig, FlushedSegmentInfo, IndexOpResult, QsegFlushSink,
};

type Hook = Box<dyn FnOnce() + Send>;

/// Flush sink that runs a hook once, right before the first flush it sees. The hook runs inside
/// the refresh, after its cut.
struct HookSink {
    inner: QsegFlushSink,
    hook: Mutex<Option<Hook>>,
}

impl DwptFlushSink for HookSink {
    fn flush_dwpt(&self, dwpt: &DwptBuffer) -> QuorixResult<FlushedSegmentInfo> {
        let hook = self
            .hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(hook) = hook {
            hook();
        }
        self.inner.flush_dwpt(dwpt)
    }
}

impl HookSink {
    fn set_hook(&self, hook: impl FnOnce() + Send + 'static) {
        *self
            .hook
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Box::new(hook));
    }
}

fn make_pool(
    max_active: usize,
    max_docs_per_dwpt: u32,
    buffer_bytes: usize,
) -> (Arc<DwptPool>, Arc<HookSink>) {
    let config = DwptPoolConfig::new("cut", ShardId::new(0), buffer_bytes)
        .with_max_active_dwpts(max_active)
        .with_max_docs_per_dwpt(max_docs_per_dwpt)
        .with_doc_lock_stripes(64)
        .with_version_map_shards(16);
    let sink = Arc::new(HookSink {
        inner: QsegFlushSink::in_memory(),
        hook: Mutex::new(None),
    });
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let pool = DwptPool::with_clock_and_rng(
        config,
        Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
        clock,
        Box::new(SimRng::from_seed(5)),
        Box::new(SimRng::from_seed(6)),
    )
    .expect("pool");
    (Arc::new(pool), sink)
}

fn put(pool: &DwptPool, id: &str) -> IndexOpResult {
    pool.index_document(&DwptDocument {
        id: DocumentId::user_provided(id.to_owned()).expect("id"),
        op_type: DocOpType::Index,
        concurrency: ConcurrencyCheck::None,
        primary_term: PrimaryTerm::INITIAL,
        fields: &[],
        raw_source: br#"{"n":1}"#,
    })
    .expect("index")
}

fn remove(pool: &DwptPool, id: &str) -> SeqNo {
    pool.delete_document(id, PrimaryTerm::INITIAL, ConcurrencyCheck::None)
        .expect("delete")
        .seq_no
}

/// The segment set and live docs a searcher sees, maintained like the engine does.
struct Published {
    sink: Arc<HookSink>,
    registered: HashSet<SegmentUlid>,
    docs: HashMap<SegmentUlid, u32>,
    applied: HashSet<(SegmentUlid, u32)>,
}

impl Published {
    fn new(sink: &Arc<HookSink>) -> Self {
        Self {
            sink: Arc::clone(sink),
            registered: HashSet::new(),
            docs: HashMap::new(),
            applied: HashSet::new(),
        }
    }

    fn refresh(&mut self, pool: &DwptPool) {
        let (_, generation) = pool.refresh_with_cut().expect("refresh");
        let listed = self.sink.inner.flushed_ulids();
        let sealed_after_cut: HashSet<SegmentUlid> = pool
            .sealed_since_cut()
            .into_iter()
            .map(|(ulid, _)| ulid)
            .collect();
        for ulid in listed {
            if self.registered.contains(&ulid) || sealed_after_cut.contains(&ulid) {
                continue;
            }
            let doc_count = self
                .sink
                .inner
                .open_reader(ulid)
                .expect("open")
                .expect("flushed segment")
                .doc_count();
            self.docs.insert(ulid, doc_count);
            self.registered.insert(ulid);
        }
        let vmap = pool.live_version_map();
        for tombstone in vmap.drain_tombstones_through(generation) {
            assert!(
                self.registered.contains(&tombstone.segment_ulid),
                "a tombstone up to the cut names a segment this refresh registered"
            );
            self.applied
                .insert((tombstone.segment_ulid, tombstone.doc_id));
        }
    }

    fn visible(&self) -> usize {
        let total: u32 = self.docs.values().sum();
        usize::try_from(total).expect("fits") - self.applied.len()
    }

    fn is_registered(&self, ulid: SegmentUlid) -> bool {
        self.registered.contains(&ulid)
    }
}

#[test]
fn overwrite_after_the_cut_keeps_the_old_version_until_the_next_refresh() {
    let (pool, sink) = make_pool(2, u32::MAX >> 1, 64 * 1024 * 1024);
    let mut published = Published::new(&sink);
    put(&pool, "x");
    published.refresh(&pool);
    assert_eq!(published.visible(), 1);

    // The overwrite happens while the refresh flushes the buffer of `y`, after the cut.
    put(&pool, "y");
    let writer = Arc::clone(&pool);
    sink.set_hook(move || {
        put(&writer, "x");
    });
    published.refresh(&pool);
    let vmap = pool.live_version_map();
    assert_eq!(
        published.visible(),
        2,
        "the old version of x stays visible, the new one is not published yet"
    );
    assert!(
        vmap.tombstone_count() > 0,
        "the tombstone of the overwrite waits for the next refresh"
    );

    published.refresh(&pool);
    assert_eq!(published.visible(), 2, "exactly one version of x and y");
    assert_eq!(vmap.tombstone_count(), 0);
    assert_eq!(vmap.superseded_len(), 0);
}

#[test]
fn versions_in_two_buffers_with_a_third_after_the_cut_show_exactly_one() {
    // v1 in one buffer, v2 in another (a second thread), both before the cut; v3 after it.
    let (pool, sink) = make_pool(4, u32::MAX >> 1, 64 * 1024 * 1024);
    let mut published = Published::new(&sink);
    let v1 = put(&pool, "x");
    let second = Arc::clone(&pool);
    let v2 = std::thread::spawn(move || put(&second, "x"))
        .join()
        .expect("second writer");
    assert_ne!(v1.seq_no, v2.seq_no);
    assert_eq!(pool.live_version_map().superseded_len(), 1);

    let writer = Arc::clone(&pool);
    let v3: Arc<Mutex<Option<IndexOpResult>>> = Arc::new(Mutex::new(None));
    let v3_slot = Arc::clone(&v3);
    sink.set_hook(move || {
        let result = put(&writer, "x");
        *v3_slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(result);
    });
    published.refresh(&pool);
    let v3 = v3
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
        .expect("hook ran");
    assert_eq!(
        published.visible(),
        1,
        "v1 is hidden by v2, v2 stays visible until v3 is published"
    );

    published.refresh(&pool);
    assert_eq!(published.visible(), 1, "only v3");
    let vmap = pool.live_version_map();
    assert_eq!(vmap.tombstone_count(), 0);
    assert_eq!(vmap.superseded_len(), 0);
    assert_eq!(
        vmap.get_or_published("x").map(|e| e.seq_no),
        Some(v3.seq_no)
    );
}

#[test]
fn delete_of_a_buffered_document_before_the_cut_hides_it_in_this_refresh() {
    let (pool, sink) = make_pool(2, u32::MAX >> 1, 64 * 1024 * 1024);
    let mut published = Published::new(&sink);
    put(&pool, "keep");
    put(&pool, "gone");
    remove(&pool, "gone");
    assert_eq!(pool.live_version_map().superseded_len(), 1);
    published.refresh(&pool);
    assert_eq!(published.visible(), 1);
    assert_eq!(pool.live_version_map().superseded_len(), 0);
}

#[test]
fn delete_after_the_cut_applies_at_the_next_refresh() {
    let (pool, sink) = make_pool(2, u32::MAX >> 1, 64 * 1024 * 1024);
    let mut published = Published::new(&sink);
    put(&pool, "a");
    put(&pool, "b");
    let writer = Arc::clone(&pool);
    sink.set_hook(move || {
        remove(&writer, "a");
    });
    published.refresh(&pool);
    assert_eq!(published.visible(), 2, "the delete is not part of the cut");
    published.refresh(&pool);
    assert_eq!(published.visible(), 1);
    assert_eq!(pool.live_version_map().tombstone_count(), 0);
    assert_eq!(pool.live_version_map().superseded_len(), 0);
}

#[test]
fn segment_sealed_after_the_cut_is_registered_by_the_next_refresh() {
    let (pool, sink) = make_pool(2, u32::MAX >> 1, 64 * 1024 * 1024);
    let mut published = Published::new(&sink);
    put(&pool, "first");

    // An auto flush seals and flushes `late` while the refresh is running.
    let writer = Arc::clone(&pool);
    let late: Arc<Mutex<Option<IndexOpResult>>> = Arc::new(Mutex::new(None));
    let late_slot = Arc::clone(&late);
    sink.set_hook(move || {
        let result = put(&writer, "late");
        *late_slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(result);
        writer.flush_largest().expect("flush").expect("segment");
    });
    published.refresh(&pool);
    let late = late
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .take()
        .expect("hook ran");
    assert_eq!(published.visible(), 1, "only `first` belongs to the cut");

    let held = pool.sealed_since_cut();
    assert_eq!(held.len(), 1);
    let (late_segment, floor) = held[0];
    assert!(!published.is_registered(late_segment));
    assert!(
        sink.inner.flushed_ulids().contains(&late_segment),
        "the segment is flushed already"
    );
    assert_eq!(
        floor,
        late.seq_no.as_i64() - 1,
        "a commit must not claim anything from the held-back segment"
    );

    published.refresh(&pool);
    assert!(published.is_registered(late_segment));
    assert_eq!(published.visible(), 2);
    assert!(pool.sealed_since_cut().is_empty());
}

#[test]
fn failed_refresh_releases_the_barrier() {
    struct Failing;
    impl DwptFlushSink for Failing {
        fn flush_dwpt(&self, _dwpt: &DwptBuffer) -> QuorixResult<FlushedSegmentInfo> {
            Err(quorix_common::QuorixError::Internal {
                reason: "injected flush failure".to_owned(),
                caused_by: None,
            })
        }
    }
    let config = DwptPoolConfig::new("cut", ShardId::new(0), 64 * 1024 * 1024)
        .with_max_active_dwpts(2)
        .with_doc_lock_stripes(64)
        .with_version_map_shards(16);
    let clock: Arc<dyn QuorixClock> = Arc::new(SimClock::new(1_700_000_000_000));
    let pool = Arc::new(
        DwptPool::with_clock_and_rng(
            config,
            Arc::new(Failing),
            clock,
            Box::new(SimRng::from_seed(7)),
            Box::new(SimRng::from_seed(8)),
        )
        .expect("pool"),
    );
    put(&pool, "a");
    assert!(pool.refresh_with_cut().is_err());
    // Writes and deletes still go through: the barrier is gone.
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let writer = Arc::clone(&pool);
    std::thread::spawn(move || {
        put(&writer, "b");
        remove(&writer, "b");
        done_tx.send(()).ok();
    });
    done_rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("writes proceed after a failed refresh");
}

/// Overwrites racing refreshes never change the visible count. With `max_docs_per_dwpt = 7` the
/// writers also seal buffers (auto flushes) while the refreshes run.
fn overwrites_racing_refreshes(max_docs_per_dwpt: u32) {
    const IDS: usize = 40;
    const WRITERS: usize = 3;
    #[cfg(not(miri))]
    const ROUNDS: usize = 300;
    #[cfg(miri)]
    const ROUNDS: usize = 12;

    let (pool, sink) = make_pool(4, max_docs_per_dwpt, 64 * 1024 * 1024);
    let mut published = Published::new(&sink);
    for i in 0..IDS {
        put(&pool, &format!("id-{i}"));
    }
    published.refresh(&pool);
    assert_eq!(published.visible(), IDS);

    let done = AtomicBool::new(false);
    let finished = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for writer in 0..WRITERS {
            let pool = &pool;
            let done = &done;
            let finished = &finished;
            scope.spawn(move || {
                for round in 0..ROUNDS {
                    let id = format!("id-{}", (round * 7 + writer * 13) % IDS);
                    put(pool, &id);
                }
                if finished.fetch_add(1, Ordering::AcqRel) + 1 == WRITERS {
                    done.store(true, Ordering::Release);
                }
            });
        }
        let mut refreshes = 0usize;
        while !done.load(Ordering::Acquire) {
            published.refresh(&pool);
            refreshes += 1;
            assert_eq!(
                published.visible(),
                IDS,
                "visible count moved at refresh {refreshes}"
            );
        }
    });
    published.refresh(&pool);
    assert_eq!(published.visible(), IDS);
    published.refresh(&pool);
    assert_eq!(published.visible(), IDS);
    let vmap = pool.live_version_map();
    assert_eq!(vmap.tombstone_count(), 0);
    assert_eq!(vmap.superseded_len(), 0, "the side records do not pile up");
}

#[test]
fn overwrites_racing_refreshes_keep_the_visible_count() {
    overwrites_racing_refreshes(u32::MAX >> 1);
}

#[test]
fn overwrites_racing_refreshes_and_auto_flushes_keep_the_visible_count() {
    overwrites_racing_refreshes(7);
}

#[test]
fn refresh_to_storage_failure_keeps_buffer_and_removes_partial_file() {
    use quorix_storage::{
        AlignedBufPool, SimFaultKind, SimFaultOp, SimFaultRule, SimStorageIo, StorageIo,
    };
    use std::path::Path;
    use std::task::{Context, Poll, Waker};

    fn block_on_sim<F: std::future::Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("SimStorageIo future unexpectedly returned Pending"),
        }
    }

    let (pool, _) = make_pool(1, u32::MAX >> 1, 64 * 1024 * 1024);
    let doc_a = put(&pool, "a");
    let doc_b = put(&pool, "b");
    let io = SimStorageIo::new();
    let buf_pool = AlignedBufPool::with_capacity(8);
    let dir = Path::new("/shard/r2s");
    io.create_dir_all(dir).expect("mkdir");

    io.inject_fault(SimFaultRule::one_shot(
        SimFaultOp::WriteAt,
        SimFaultKind::NoSpace,
    ));
    assert!(block_on_sim(pool.refresh_to_storage(&io, &buf_pool, dir)).is_err());
    assert!(
        block_on_sim(io.read_dir(dir)).expect("readdir").is_empty(),
        "failed refresh_to_storage must remove its temporary .qseg.tmp file"
    );
    assert!(pool.has_unflushed_documents());
    assert_eq!(pool.settled_seq_no(), -1);
    assert_eq!(
        pool.read_unflushed_source("a", doc_a.seq_no).as_deref(),
        Some(br#"{"n":1}"#.as_slice())
    );
    assert_eq!(
        pool.read_unflushed_source("b", doc_b.seq_no).as_deref(),
        Some(br#"{"n":1}"#.as_slice())
    );

    io.clear_faults();
    let flushed = block_on_sim(pool.refresh_to_storage(&io, &buf_pool, dir)).expect("retry");
    assert_eq!(flushed.len(), 1);
    let files = block_on_sim(io.read_dir(dir)).expect("readdir");
    assert_eq!(files.len(), 1);
    assert!(files[0].to_string_lossy().ends_with(".qseg"));
    assert!(!pool.has_unflushed_documents());
    assert_eq!(pool.settled_seq_no(), doc_b.seq_no.as_i64());
}

#[test]
fn dropping_refresh_to_storage_mid_await_restores_every_remaining_buffer() {
    use quorix_storage::{AlignedBufPool, OpenFlags, SimStorageIo, StorageIo};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::{Context, Poll, Waker};

    struct PendingFirstOpenIo {
        inner: SimStorageIo,
        pend_once: AtomicBool,
    }

    impl StorageIo for PendingFirstOpenIo {
        type File = <SimStorageIo as StorageIo>::File;

        async fn open_direct(
            &self,
            path: &Path,
            flags: OpenFlags,
        ) -> quorix_common::QuorixResult<Self::File> {
            self.inner.open_direct(path, flags).await
        }

        async fn open_buffered(
            &self,
            path: &Path,
            flags: OpenFlags,
        ) -> quorix_common::QuorixResult<Self::File> {
            if self.pend_once.swap(false, Ordering::AcqRel) {
                std::future::pending::<()>().await;
            }
            self.inner.open_buffered(path, flags).await
        }

        async fn mmap_read_only(
            &self,
            path: &Path,
        ) -> quorix_common::QuorixResult<quorix_storage::MmapSlice> {
            self.inner.mmap_read_only(path).await
        }

        async fn preallocate_zeroed(
            &self,
            file: &Self::File,
            len: u64,
        ) -> quorix_common::QuorixResult<()> {
            self.inner.preallocate_zeroed(file, len).await
        }

        async fn fsync_dir(&self, dir: &Path) -> quorix_common::QuorixResult<()> {
            self.inner.fsync_dir(dir).await
        }

        async fn atomic_rename(&self, from: &Path, to: &Path) -> quorix_common::QuorixResult<()> {
            self.inner.atomic_rename(from, to).await
        }

        async fn read_dir(&self, dir: &Path) -> quorix_common::QuorixResult<Vec<PathBuf>> {
            self.inner.read_dir(dir).await
        }

        async fn remove_file(&self, path: &Path) -> quorix_common::QuorixResult<()> {
            self.inner.remove_file(path).await
        }
    }

    fn block_on_sim<F: std::future::Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("SimStorageIo future unexpectedly returned Pending"),
        }
    }

    // Use 2 active DWPT slots and place one doc in each slot concurrently via scoped threads.
    let (pool, _) = make_pool(2, u32::MAX >> 1, 64 * 1024 * 1024);
    let _a = put(&pool, "a");
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
    std::thread::scope(|scope| {
        let b1 = std::sync::Arc::clone(&barrier);
        let p1 = std::sync::Arc::clone(&pool);
        let h1 = scope.spawn(move || {
            let _w = p1.begin_write();
            b1.wait();
            put(&p1, "b")
        });
        let b2 = std::sync::Arc::clone(&barrier);
        let p2 = std::sync::Arc::clone(&pool);
        let h2 = scope.spawn(move || {
            let _w = p2.begin_write();
            b2.wait();
            put(&p2, "c")
        });
        h1.join().expect("h1");
        h2.join().expect("h2");
    });
    // Ensure we actually created 2 non-empty buffers so dropping mid-await exercises the second.
    let non_empty_slots = pool
        .active_dwpt_bytes()
        .into_iter()
        .filter(|b| *b > 0)
        .count();
    assert!(
        non_empty_slots >= 2,
        "expected 2 non-empty slots, got {non_empty_slots}"
    );

    let io = PendingFirstOpenIo {
        inner: SimStorageIo::new(),
        pend_once: AtomicBool::new(true),
    };
    let buf_pool = AlignedBufPool::with_capacity(8);
    let dir = Path::new("/shard/drop");
    io.inner.create_dir_all(dir).expect("mkdir");

    {
        let mut fut = std::pin::pin!(pool.refresh_to_storage(&io, &buf_pool, dir));
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        assert!(
            matches!(fut.as_mut().poll(&mut cx), Poll::Pending),
            "first open_buffered must pause mid-await"
        );
        // Dropping `fut` here must restore BOTH buffers via their InFlightFlushGuards.
    }

    assert_eq!(pool.unflushed_docs_and_bytes().0, 3);
    assert_eq!(pool.flushing_bytes(), 0);
    assert!(pool.active_buffered_bytes() > 0);
    let flushed = block_on_sim(pool.refresh_to_storage(&io, &buf_pool, dir)).expect("retry");
    assert_eq!(flushed.len(), non_empty_slots);
    assert!(!pool.has_unflushed_documents());
    assert_eq!(pool.unflushed_docs_and_bytes().0, 0);
}
