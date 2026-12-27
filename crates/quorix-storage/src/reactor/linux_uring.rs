#![allow(unsafe_code)]

//! Dedicated per-core Linux `io_uring` reactor implementing [`StorageIo`] and [`RandomReadWrite`].
//!
//! Each reactor thread owns its [`IoUring`] instance and a bounded generation-tagged
//! [`InFlightSlab`] retaining `(Arc<OwnedFd>, AlignedBuf, oneshot::Sender)` until the kernel
//! delivers the matching CQE, guaranteeing zero DMA Use-After-Free even when caller `Future`s
//! are dropped mid-flight.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io;
use std::mem::MaybeUninit;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crossbeam_queue::ArrayQueue;
use io_uring::types::{Fd, FsyncFlags};
use io_uring::{IoUring, opcode, squeue};
use quorix_common::{QuorixError, QuorixResult};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, oneshot};

pub use super::UringInitError;
use super::{InFlightSlab, ReactorConfig, ReactorStats, io_error_to_quorix, io_error_with_context};
use crate::aligned_buf::{AlignedBuf, PAGE_SIZE};
use crate::mmap_slice::{FileAdvice, MmapSlice, advise_raw_fd};
use crate::traits::{OpenFlags, RandomReadWrite, StorageIo, SyncMode};

/// Reserved `user_data` value for `eventfd` wakeup polling (unreachable by `InFlightSlab`).
const EVENTFD_USER_DATA: u64 = u64::MAX;

/// Maximum chunk size (1 MiB) reused when preallocating zero-filled files.
const PREALLOC_CHUNK_BYTES: usize = 1024 * 1024;

type IoBufResult = (QuorixResult<usize>, AlignedBuf);
type BatchResults = Vec<IoBufResult>;

/// Linux `io_uring`-backed [`StorageIo`] implementation running dedicated reactor threads.
#[derive(Clone)]
pub struct LinuxUringStorageIo {
    inner: Arc<LinuxUringReactor>,
}

impl std::fmt::Debug for LinuxUringStorageIo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinuxUringStorageIo")
            .field("config", &self.inner.config)
            .field("stats", &self.inner.stats.snapshot())
            .finish()
    }
}

impl LinuxUringStorageIo {
    /// Probes `io_uring_setup` and spawns `config.worker_count` dedicated reactor threads.
    ///
    /// Returns [`UringInitError::Unavailable`] when the kernel or container `seccomp` policy
    /// denies `io_uring` with `EPERM` or `ENOSYS`.
    pub fn probe_and_new(config: ReactorConfig) -> Result<Self, UringInitError> {
        Self::build(config, true)
    }

    #[cfg(test)]
    pub(crate) fn probe_and_new_without_rwf_dsync(
        config: ReactorConfig,
    ) -> Result<Self, UringInitError> {
        Self::build(config, false)
    }

    fn build(config: ReactorConfig, initial_rwf_dsync: bool) -> Result<Self, UringInitError> {
        let config = config.normalized();
        let mut rings = Vec::with_capacity(config.worker_count);
        for _ in 0..config.worker_count {
            let ring = try_build_ring(config.ring_entries, config.enable_coop_taskrun)
                .map_err(UringInitError::from_io_error)?;
            rings.push(ring);
        }

        let inner = LinuxUringReactor::spawn(rings, config, initial_rwf_dsync)
            .map_err(UringInitError::from_io_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Returns the normalized [`ReactorConfig`] active on this storage backend.
    #[must_use]
    pub fn config(&self) -> ReactorConfig {
        self.inner.config
    }

    /// Returns the shared telemetry counters for all reactor threads.
    #[must_use]
    pub fn stats(&self) -> &Arc<ReactorStats> {
        &self.inner.stats
    }

    /// Waits asynchronously until every queued and in-flight command (including orphaned
    /// buffers awaiting CQE reclamation) has completed.
    pub async fn wait_idle(&self) {
        self.inner.wait_idle().await;
    }

    /// Gracefully drains all in-flight operations and joins all reactor threads.
    ///
    /// Safe to call multiple times; also invoked automatically when the last handle drops.
    pub fn shutdown(&self) {
        self.inner.shutdown();
    }
}

impl StorageIo for LinuxUringStorageIo {
    type File = LinuxUringFile;

    async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let path_owned = path.to_path_buf();
        let (fd, direct_io) =
            tokio::task::spawn_blocking(move || open_linux_file(&path_owned, flags, true))
                .await
                .map_err(|err| QuorixError::Internal {
                    reason: format!("open_direct worker panicked: {err}"),
                    caused_by: None,
                })?
                .map_err(|err| {
                    io_error_with_context(format!("open_direct '{}'", path.display()), err)
                })?;
        Ok(LinuxUringFile {
            fd: Arc::new(fd),
            direct_io,
            reactor: Arc::clone(&self.inner),
        })
    }

    async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let path_owned = path.to_path_buf();
        let (fd, direct_io) =
            tokio::task::spawn_blocking(move || open_linux_file(&path_owned, flags, false))
                .await
                .map_err(|err| QuorixError::Internal {
                    reason: format!("open_buffered worker panicked: {err}"),
                    caused_by: None,
                })?
                .map_err(|err| {
                    io_error_with_context(format!("open_buffered '{}'", path.display()), err)
                })?;
        Ok(LinuxUringFile {
            fd: Arc::new(fd),
            direct_io,
            reactor: Arc::clone(&self.inner),
        })
    }

    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice> {
        let path_owned = path.to_path_buf();
        tokio::task::spawn_blocking(move || MmapSlice::map_read_only(&path_owned))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("mmap_read_only worker panicked: {err}"),
                caused_by: None,
            })?
    }

    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
        let mut buf = AlignedBuf::new_unpooled(PREALLOC_CHUNK_BYTES);
        let mut offset = 0u64;
        while offset < len {
            let remaining = (len - offset) as usize;
            let raw_len = remaining.min(PREALLOC_CHUNK_BYTES);
            let write_len = if file.direct_io {
                raw_len.next_multiple_of(PAGE_SIZE)
            } else {
                raw_len
            };
            buf.zero_all();
            buf.set_len(write_len);
            let (res, returned) = file.write_at(offset, buf, SyncMode::None).await;
            buf = returned;
            let written = res?;
            if written != write_len {
                return Err(QuorixError::Io {
                    reason: format!(
                        "short preallocate_zeroed write: expected {write_len}, wrote {written}"
                    ),
                    caused_by: None,
                });
            }
            offset += raw_len as u64;
        }
        drop(buf);

        let fd = Arc::clone(&file.fd);
        tokio::task::spawn_blocking(move || fd_truncate(&fd, len))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("preallocate_zeroed ftruncate worker panicked: {err}"),
                caused_by: None,
            })?
            .map_err(|err| io_error_with_context("preallocate_zeroed ftruncate", err))?;

        file.fsync().await
    }

    async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
        let dir_owned = dir.to_path_buf();
        let dir_fd = tokio::task::spawn_blocking(move || -> io::Result<OwnedFd> {
            let dir_file = OpenOptions::new().read(true).open(&dir_owned)?;
            Ok(OwnedFd::from(dir_file))
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("fsync_dir open worker panicked: {err}"),
            caused_by: None,
        })?
        .map_err(|err| io_error_with_context(format!("open dir '{}'", dir.display()), err))?;

        self.inner.fsync_dir(Arc::new(dir_fd)).await
    }

    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
        let from_owned = from.to_path_buf();
        let to_owned = to.to_path_buf();
        tokio::task::spawn_blocking(move || std::fs::rename(&from_owned, &to_owned))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("atomic_rename worker panicked: {err}"),
                caused_by: None,
            })?
            .map_err(|err| {
                io_error_with_context(
                    format!("rename '{}' -> '{}'", from.display(), to.display()),
                    err,
                )
            })
    }

    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
        let dir_owned = dir.to_path_buf();
        tokio::task::spawn_blocking(move || -> io::Result<Vec<PathBuf>> {
            let mut entries = Vec::new();
            for entry in std::fs::read_dir(&dir_owned)? {
                entries.push(entry?.path());
            }
            entries.sort();
            Ok(entries)
        })
        .await
        .map_err(|err| QuorixError::Internal {
            reason: format!("read_dir worker panicked: {err}"),
            caused_by: None,
        })?
        .map_err(|err| io_error_with_context(format!("read_dir '{}'", dir.display()), err))
    }

    async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
        let path_owned = path.to_path_buf();
        tokio::task::spawn_blocking(move || std::fs::remove_file(&path_owned))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("remove_file worker panicked: {err}"),
                caused_by: None,
            })?
            .map_err(|err| io_error_with_context(format!("remove_file '{}'", path.display()), err))
    }
}

/// Cloneable file handle issued by [`LinuxUringStorageIo`].
#[derive(Clone)]
pub struct LinuxUringFile {
    fd: Arc<OwnedFd>,
    direct_io: bool,
    reactor: Arc<LinuxUringReactor>,
}

impl std::fmt::Debug for LinuxUringFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinuxUringFile")
            .field("fd", &self.fd.as_raw_fd())
            .field("direct_io", &self.direct_io)
            .finish()
    }
}

impl LinuxUringFile {
    /// Returns `true` if `O_DIRECT` was enabled on this descriptor.
    #[must_use]
    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    /// Returns the raw file descriptor owned by this handle.
    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

impl RandomReadWrite for LinuxUringFile {
    async fn read_at(&self, offset: u64, len: usize, mut buf: AlignedBuf) -> IoBufResult {
        if len > buf.cap() {
            buf.clear();
            return (
                Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "read len ({len}) exceeds AlignedBuf capacity ({})",
                        buf.cap()
                    ),
                }),
                buf,
            );
        }
        if len == 0 {
            buf.clear();
            return (Ok(0), buf);
        }
        let Ok(len_u32) = u32::try_from(len) else {
            buf.clear();
            return (
                Err(QuorixError::IllegalArgument {
                    reason: "read len exceeds u32::MAX".to_owned(),
                }),
                buf,
            );
        };
        self.reactor
            .read_at(Arc::clone(&self.fd), offset, len_u32, buf)
            .await
    }

    async fn read_batch(&self, ops: Vec<(u64, usize, AlignedBuf)>) -> BatchResults {
        if ops.is_empty() {
            return Vec::new();
        }
        let chunk_limit = self.reactor.config.max_inflight_per_reactor;
        if ops.len() <= chunk_limit {
            return self.reactor.read_batch(Arc::clone(&self.fd), ops).await;
        }

        let mut results = Vec::with_capacity(ops.len());
        let mut iter = ops.into_iter();
        loop {
            let chunk: Vec<(u64, usize, AlignedBuf)> = iter.by_ref().take(chunk_limit).collect();
            if chunk.is_empty() {
                break;
            }
            results.extend(self.reactor.read_batch(Arc::clone(&self.fd), chunk).await);
        }
        results
    }

    async fn write_at(&self, offset: u64, buf: AlignedBuf, sync: SyncMode) -> IoBufResult {
        if buf.is_empty() {
            return match sync {
                SyncMode::None => (Ok(0), buf),
                SyncMode::Dsync => match self.fsync().await {
                    Ok(()) => (Ok(0), buf),
                    Err(err) => (Err(err), buf),
                },
            };
        }
        if u32::try_from(buf.len()).is_err() {
            return (
                Err(QuorixError::IllegalArgument {
                    reason: "write len exceeds u32::MAX".to_owned(),
                }),
                buf,
            );
        }
        self.reactor
            .write_at(Arc::clone(&self.fd), offset, buf, sync)
            .await
    }

    async fn fsync(&self) -> QuorixResult<()> {
        self.reactor.sync_file(Arc::clone(&self.fd)).await
    }

    async fn len(&self) -> QuorixResult<u64> {
        let fd = Arc::clone(&self.fd);
        tokio::task::spawn_blocking(move || fd_len(&fd))
            .await
            .map_err(|err| QuorixError::Internal {
                reason: format!("len fstat worker panicked: {err}"),
                caused_by: None,
            })?
            .map_err(|err| io_error_with_context("fstat", err))
    }

    fn advise_read(&self, advice: FileAdvice, offset: u64, len: u64) -> QuorixResult<()> {
        if self.direct_io {
            return Ok(());
        }
        advise_raw_fd(self.fd.as_raw_fd(), advice, offset, len)
            .map_err(|err| io_error_with_context("advise_read", err))
    }
}

// ============================================================================
// Reactor Coordination & Shared Shard State
// ============================================================================

struct ReactorShardShared {
    cmd_queue: ArrayQueue<UringCmd>,
    slot_sem: Arc<Semaphore>,
    event_fd: OwnedFd,
    sleeping: AtomicBool,
    pending_enqueues: AtomicUsize,
    shutdown: AtomicBool,
    pending_commands: Arc<AtomicUsize>,
    idle_notify: Arc<Notify>,
    stats: Arc<ReactorStats>,
}

struct ValidatedBatchOp {
    offset: u64,
    buf: AlignedBuf,
    len: QuorixResult<u32>,
}

enum UringCmd {
    Read {
        fd: Arc<OwnedFd>,
        offset: u64,
        len: u32,
        buf: AlignedBuf,
        tx: oneshot::Sender<IoBufResult>,
        permit: OwnedSemaphorePermit,
    },
    ReadBatch {
        fd: Arc<OwnedFd>,
        ops: Vec<ValidatedBatchOp>,
        tx: oneshot::Sender<BatchResults>,
        permit: OwnedSemaphorePermit,
    },
    Write {
        fd: Arc<OwnedFd>,
        offset: u64,
        buf: AlignedBuf,
        sync: SyncMode,
        tx: oneshot::Sender<IoBufResult>,
        permit: OwnedSemaphorePermit,
    },
    SyncFile {
        fd: Arc<OwnedFd>,
        tx: oneshot::Sender<QuorixResult<()>>,
        permit: OwnedSemaphorePermit,
    },
    FsyncDir {
        dir_fd: Arc<OwnedFd>,
        tx: oneshot::Sender<QuorixResult<()>>,
        permit: OwnedSemaphorePermit,
    },
}

struct LinuxUringReactor {
    config: ReactorConfig,
    shards: Vec<Arc<ReactorShardShared>>,
    next_shard: AtomicUsize,
    pending_commands: Arc<AtomicUsize>,
    idle_notify: Arc<Notify>,
    stats: Arc<ReactorStats>,
    shutdown_flag: AtomicBool,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl LinuxUringReactor {
    fn spawn(
        rings: Vec<IoUring>,
        config: ReactorConfig,
        initial_rwf_dsync: bool,
    ) -> io::Result<Self> {
        let pending_commands = Arc::new(AtomicUsize::new(0));
        let idle_notify = Arc::new(Notify::new());
        let stats = Arc::new(ReactorStats::new());
        let queue_cap = config.max_inflight_per_reactor + 64;

        let mut shards = Vec::with_capacity(rings.len());
        let mut handles = Vec::with_capacity(rings.len());

        for (idx, ring) in rings.into_iter().enumerate() {
            let event_fd = create_eventfd()?;
            let shared = Arc::new(ReactorShardShared {
                cmd_queue: ArrayQueue::new(queue_cap),
                slot_sem: Arc::new(Semaphore::new(config.max_inflight_per_reactor)),
                event_fd,
                sleeping: AtomicBool::new(false),
                pending_enqueues: AtomicUsize::new(0),
                shutdown: AtomicBool::new(false),
                pending_commands: Arc::clone(&pending_commands),
                idle_notify: Arc::clone(&idle_notify),
                stats: Arc::clone(&stats),
            });
            let thread_shared = Arc::clone(&shared);
            let slab_cap = config.max_inflight_per_reactor;
            let spawn_res = std::thread::Builder::new()
                .name(format!("quorix-iouring-{idx}"))
                .spawn(move || {
                    uring_reactor_loop(ring, thread_shared, slab_cap, initial_rwf_dsync)
                });
            match spawn_res {
                Ok(handle) => {
                    shards.push(shared);
                    handles.push(handle);
                }
                Err(err) => {
                    // Cleanly shut down any shards already spawned before propagating the error.
                    for s in &shards {
                        s.slot_sem.close();
                        s.shutdown.store(true, Ordering::SeqCst);
                        write_eventfd(s.event_fd.as_raw_fd());
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(err);
                }
            }
        }

        Ok(Self {
            config,
            shards,
            next_shard: AtomicUsize::new(0),
            pending_commands,
            idle_notify,
            stats,
            shutdown_flag: AtomicBool::new(false),
            handles: Mutex::new(handles),
        })
    }

    fn pick_shard(&self) -> &Arc<ReactorShardShared> {
        let idx = self.next_shard.fetch_add(1, Ordering::Relaxed) % self.shards.len();
        &self.shards[idx]
    }

    fn submit_cmd(
        &self,
        shard: &Arc<ReactorShardShared>,
        mut cmd: UringCmd,
    ) -> Result<(), UringCmd> {
        shard.pending_enqueues.fetch_add(1, Ordering::SeqCst);
        if shard.shutdown.load(Ordering::SeqCst) {
            shard.pending_enqueues.fetch_sub(1, Ordering::SeqCst);
            return Err(cmd);
        }
        increment_pending(&self.pending_commands);
        loop {
            match shard.cmd_queue.push(cmd) {
                Ok(()) => break,
                Err(rejected) => {
                    cmd = rejected;
                    std::thread::yield_now();
                }
            }
        }
        shard.pending_enqueues.fetch_sub(1, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        if shard.sleeping.swap(false, Ordering::SeqCst) || shard.shutdown.load(Ordering::SeqCst) {
            write_eventfd(shard.event_fd.as_raw_fd());
        }
        Ok(())
    }

    async fn read_at(
        &self,
        fd: Arc<OwnedFd>,
        offset: u64,
        len: u32,
        buf: AlignedBuf,
    ) -> IoBufResult {
        let shard = self.pick_shard();
        let Ok(permit) = Arc::clone(&shard.slot_sem).acquire_owned().await else {
            return (Err(reactor_closed_error()), buf);
        };
        let (tx, rx) = oneshot::channel();
        if let Err(UringCmd::Read { buf, .. }) = self.submit_cmd(
            shard,
            UringCmd::Read {
                fd,
                offset,
                len,
                buf,
                tx,
                permit,
            },
        ) {
            return (Err(reactor_closed_error()), buf);
        }
        rx.await.unwrap_or_else(|_| {
            (
                Err(reactor_exited_error()),
                AlignedBuf::new_unpooled(PAGE_SIZE),
            )
        })
    }

    async fn read_batch(
        &self,
        fd: Arc<OwnedFd>,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> BatchResults {
        let shard = self.pick_shard();
        let permit_count = u32::try_from(ops.len()).expect("batch size bounded by slab capacity");
        let Ok(permit) = Arc::clone(&shard.slot_sem)
            .acquire_many_owned(permit_count)
            .await
        else {
            return ops
                .into_iter()
                .map(|(_, _, buf)| (Err(reactor_closed_error()), buf))
                .collect();
        };

        let validated: Vec<ValidatedBatchOp> = ops
            .into_iter()
            .map(|(offset, len, mut buf)| {
                let checked = if len > buf.cap() {
                    buf.clear();
                    Err(QuorixError::IllegalArgument {
                        reason: format!(
                            "read len ({len}) exceeds AlignedBuf capacity ({})",
                            buf.cap()
                        ),
                    })
                } else if let Ok(len_u32) = u32::try_from(len) {
                    Ok(len_u32)
                } else {
                    buf.clear();
                    Err(QuorixError::IllegalArgument {
                        reason: "read len exceeds u32::MAX".to_owned(),
                    })
                };
                ValidatedBatchOp {
                    offset,
                    buf,
                    len: checked,
                }
            })
            .collect();

        let (tx, rx) = oneshot::channel();
        if let Err(UringCmd::ReadBatch { ops, .. }) = self.submit_cmd(
            shard,
            UringCmd::ReadBatch {
                fd,
                ops: validated,
                tx,
                permit,
            },
        ) {
            return ops
                .into_iter()
                .map(|op| (Err(reactor_closed_error()), op.buf))
                .collect();
        }
        rx.await.unwrap_or_default()
    }

    async fn write_at(
        &self,
        fd: Arc<OwnedFd>,
        offset: u64,
        buf: AlignedBuf,
        sync: SyncMode,
    ) -> IoBufResult {
        let shard = self.pick_shard();
        // Reserve 2 slab slots for SyncMode::Dsync so transparent RWF_DSYNC -> IOSQE_IO_LINK
        // downgrade (Write + Fsync) always fits without overflowing the shard's InFlightSlab.
        let permits_needed = if sync == SyncMode::Dsync { 2 } else { 1 };
        let Ok(permit) = Arc::clone(&shard.slot_sem)
            .acquire_many_owned(permits_needed)
            .await
        else {
            return (Err(reactor_closed_error()), buf);
        };
        let (tx, rx) = oneshot::channel();
        if let Err(UringCmd::Write { buf, .. }) = self.submit_cmd(
            shard,
            UringCmd::Write {
                fd,
                offset,
                buf,
                sync,
                tx,
                permit,
            },
        ) {
            return (Err(reactor_closed_error()), buf);
        }
        rx.await.unwrap_or_else(|_| {
            (
                Err(reactor_exited_error()),
                AlignedBuf::new_unpooled(PAGE_SIZE),
            )
        })
    }

    async fn sync_file(&self, fd: Arc<OwnedFd>) -> QuorixResult<()> {
        let shard = self.pick_shard();
        let permit = Arc::clone(&shard.slot_sem)
            .acquire_owned()
            .await
            .map_err(|_| reactor_closed_error())?;
        let (tx, rx) = oneshot::channel();
        if self
            .submit_cmd(shard, UringCmd::SyncFile { fd, tx, permit })
            .is_err()
        {
            return Err(reactor_closed_error());
        }
        rx.await.map_err(|_| reactor_exited_error())?
    }

    async fn fsync_dir(&self, dir_fd: Arc<OwnedFd>) -> QuorixResult<()> {
        let shard = self.pick_shard();
        let permit = Arc::clone(&shard.slot_sem)
            .acquire_owned()
            .await
            .map_err(|_| reactor_closed_error())?;
        let (tx, rx) = oneshot::channel();
        if self
            .submit_cmd(shard, UringCmd::FsyncDir { dir_fd, tx, permit })
            .is_err()
        {
            return Err(reactor_closed_error());
        }
        rx.await.map_err(|_| reactor_exited_error())?
    }

    async fn wait_idle(&self) {
        loop {
            let notified = self.idle_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.pending_commands.load(Ordering::SeqCst) == 0 {
                return;
            }
            notified.await;
        }
    }

    fn shutdown(&self) {
        if self.shutdown_flag.swap(true, Ordering::SeqCst) {
            return;
        }
        for shard in &self.shards {
            shard.slot_sem.close();
            shard.shutdown.store(true, Ordering::SeqCst);
            write_eventfd(shard.event_fd.as_raw_fd());
        }
        let handles = {
            let mut guard = self.handles.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl Drop for LinuxUringReactor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ============================================================================
// Reactor-Local InFlightSlab State Machine
// ============================================================================

struct BatchState {
    remaining: usize,
    results: Vec<Option<IoBufResult>>,
    tx: Option<oneshot::Sender<BatchResults>>,
    _permit: Option<OwnedSemaphorePermit>,
}

struct LinkedWriteState {
    fd: Arc<OwnedFd>,
    buf: Option<AlignedBuf>,
    base_offset: u64,
    written: usize,
    write_result: Option<i32>,
    fsync_result: Option<i32>,
    disable_rwf_on_success: bool,
    tx: Option<oneshot::Sender<IoBufResult>>,
    _permit: OwnedSemaphorePermit,
}

enum InFlightOp {
    Read {
        fd: Arc<OwnedFd>,
        buf: AlignedBuf,
        offset: u64,
        len: u32,
        tx: oneshot::Sender<IoBufResult>,
        _permit: OwnedSemaphorePermit,
    },
    BatchRead {
        fd: Arc<OwnedFd>,
        buf: AlignedBuf,
        offset: u64,
        len: u32,
        idx: usize,
        batch: Rc<RefCell<BatchState>>,
    },
    Write {
        fd: Arc<OwnedFd>,
        buf: AlignedBuf,
        offset: u64,
        written: usize,
        sync: SyncMode,
        used_rwf_dsync: bool,
        tx: oneshot::Sender<IoBufResult>,
        _permit: OwnedSemaphorePermit,
    },
    LinkedWritePart {
        state: Rc<RefCell<LinkedWriteState>>,
    },
    LinkedFsyncPart {
        state: Rc<RefCell<LinkedWriteState>>,
    },
    SyncFile {
        fd: Arc<OwnedFd>,
        tx: oneshot::Sender<QuorixResult<()>>,
        _permit: OwnedSemaphorePermit,
    },
    FsyncDir {
        dir_fd: Arc<OwnedFd>,
        tx: oneshot::Sender<QuorixResult<()>>,
        _permit: OwnedSemaphorePermit,
    },
}

enum PendingSubmit {
    Single(squeue::Entry),
    Linked(squeue::Entry, squeue::Entry),
}

struct ReactorContext<'a> {
    shared: &'a ReactorShardShared,
    rwf_dsync_supported: bool,
    eventfd_armed: bool,
    io_sqes_staged: usize,
    retries: VecDeque<PendingSubmit>,
}

fn uring_reactor_loop(
    mut ring: IoUring,
    shared: Arc<ReactorShardShared>,
    slab_cap: usize,
    initial_rwf_dsync: bool,
) {
    let mut slab: InFlightSlab<InFlightOp> = InFlightSlab::with_shared_counters(
        slab_cap,
        shared.stats.inflight_counter(),
        shared.stats.orphan_reclaimed_counter(),
    );
    let mut ctx = ReactorContext {
        shared: &shared,
        rwf_dsync_supported: initial_rwf_dsync,
        eventfd_armed: false,
        io_sqes_staged: 0,
        retries: VecDeque::new(),
    };

    loop {
        while let Some(cmd) = shared.cmd_queue.pop() {
            enqueue_cmd(&mut ring, &mut slab, &mut ctx, cmd);
        }

        flush_retries(&mut ring, &mut slab, &mut ctx);
        process_cqes(&mut ring, &mut slab, &mut ctx);
        flush_retries(&mut ring, &mut slab, &mut ctx);

        if shared.shutdown.load(Ordering::SeqCst) && shared.cmd_queue.is_empty() {
            if shared.pending_enqueues.load(Ordering::SeqCst) > 0 {
                std::thread::yield_now();
                continue;
            }
            if slab.is_empty() && ctx.retries.is_empty() {
                break;
            }
            flush_enter_counter(&mut ctx);
            let _ = ring.submit_and_wait(1);
            process_cqes(&mut ring, &mut slab, &mut ctx);
            flush_retries(&mut ring, &mut slab, &mut ctx);
            continue;
        }

        if !shared.cmd_queue.is_empty() || !ctx.retries.is_empty() {
            continue;
        }

        if !ctx.eventfd_armed && !ring.submission().is_full() {
            let poll_sqe =
                opcode::PollAdd::new(Fd(shared.event_fd.as_raw_fd()), libc::POLLIN as u32)
                    .build()
                    .user_data(EVENTFD_USER_DATA);
            if push_sqe_raw(&mut ring, &poll_sqe).is_ok() {
                ctx.eventfd_armed = true;
            }
        }

        shared.sleeping.store(true, Ordering::SeqCst);
        if !shared.cmd_queue.is_empty()
            || shared.shutdown.load(Ordering::SeqCst)
            || !ctx.retries.is_empty()
        {
            shared.sleeping.store(false, Ordering::SeqCst);
            continue;
        }

        flush_enter_counter(&mut ctx);
        let _ = ring.submit_and_wait(1);
        shared.sleeping.store(false, Ordering::SeqCst);
    }

    // Drop the ring explicitly before `shared` (and `shared.event_fd`) can be released.
    drop(ring);
}

fn flush_enter_counter(ctx: &mut ReactorContext<'_>) {
    if ctx.io_sqes_staged > 0 {
        ctx.shared.stats.record_enter_call();
        ctx.io_sqes_staged = 0;
    }
}

fn enqueue_cmd(
    ring: &mut IoUring,
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
    cmd: UringCmd,
) {
    match cmd {
        UringCmd::Read {
            fd,
            offset,
            len,
            buf,
            tx,
            permit,
        } => {
            ctx.shared.stats.record_submission(1);
            let raw_fd = fd.as_raw_fd();
            let mut op = InFlightOp::Read {
                fd,
                buf,
                offset,
                len,
                tx,
                _permit: permit,
            };
            let ptr = match &mut op {
                InFlightOp::Read { buf, .. } => buf.as_mut_ptr(),
                _ => unreachable!(),
            };
            let op_id = match slab.insert(op) {
                Ok(id) => id,
                Err(full) => {
                    if let InFlightOp::Read { mut buf, tx, .. } = full.into_inner() {
                        buf.clear();
                        deliver_buf_result(tx, Err(slab_full_error()), buf, slab, ctx);
                    }
                    return;
                }
            };
            let sqe = opcode::Read::new(Fd(raw_fd), ptr, len)
                .offset(offset)
                .build()
                .user_data(op_id);
            if let Err(err) = push_one_io_sqe(ring, &sqe, slab, ctx)
                && let Some(InFlightOp::Read { mut buf, tx, .. }) = slab.remove(op_id)
            {
                buf.clear();
                deliver_buf_result(tx, Err(io_error_to_quorix(err)), buf, slab, ctx);
            }
        }
        UringCmd::ReadBatch {
            fd,
            ops,
            tx,
            permit,
        } => {
            let total = ops.len();
            let valid_sqes = ops
                .iter()
                .filter(|op| matches!(op.len, Ok(n) if n > 0))
                .count();
            if valid_sqes > 0 {
                ctx.shared.stats.record_batch_submission();
                ensure_sq_space_for_batch(ring, valid_sqes, slab, ctx);
            }

            let mut results = Vec::with_capacity(total);
            results.resize_with(total, || None);
            let batch = Rc::new(RefCell::new(BatchState {
                remaining: total,
                results,
                tx: Some(tx),
                _permit: Some(permit),
            }));

            for (idx, mut op) in ops.into_iter().enumerate() {
                ctx.shared.stats.record_submission(1);
                match op.len {
                    Err(err) => {
                        op.buf.clear();
                        complete_batch_slot(&batch, idx, Err(err), op.buf, slab, ctx);
                    }
                    Ok(0) => {
                        op.buf.clear();
                        complete_batch_slot(&batch, idx, Ok(0), op.buf, slab, ctx);
                    }
                    Ok(len_u32) => {
                        let raw_fd = fd.as_raw_fd();
                        let mut slot_op = InFlightOp::BatchRead {
                            fd: Arc::clone(&fd),
                            buf: op.buf,
                            offset: op.offset,
                            len: len_u32,
                            idx,
                            batch: Rc::clone(&batch),
                        };
                        let ptr = match &mut slot_op {
                            InFlightOp::BatchRead { buf, .. } => buf.as_mut_ptr(),
                            _ => unreachable!(),
                        };
                        let op_id = match slab.insert(slot_op) {
                            Ok(id) => id,
                            Err(full) => {
                                if let InFlightOp::BatchRead { mut buf, .. } = full.into_inner() {
                                    buf.clear();
                                    complete_batch_slot(
                                        &batch,
                                        idx,
                                        Err(slab_full_error()),
                                        buf,
                                        slab,
                                        ctx,
                                    );
                                }
                                continue;
                            }
                        };
                        let sqe = opcode::Read::new(Fd(raw_fd), ptr, len_u32)
                            .offset(op.offset)
                            .build()
                            .user_data(op_id);
                        if let Err(err) = push_one_io_sqe(ring, &sqe, slab, ctx)
                            && let Some(InFlightOp::BatchRead { mut buf, .. }) = slab.remove(op_id)
                        {
                            buf.clear();
                            complete_batch_slot(
                                &batch,
                                idx,
                                Err(io_error_to_quorix(err)),
                                buf,
                                slab,
                                ctx,
                            );
                        }
                    }
                }
            }
        }
        UringCmd::Write {
            fd,
            offset,
            buf,
            sync,
            tx,
            permit,
        } => {
            ctx.shared.stats.record_submission(1);
            submit_write_op(ring, slab, ctx, fd, buf, offset, 0, sync, tx, permit);
        }
        UringCmd::SyncFile { fd, tx, permit } => {
            ctx.shared.stats.record_submission(1);
            let raw_fd = fd.as_raw_fd();
            let op_id = match slab.insert(InFlightOp::SyncFile {
                fd,
                tx,
                _permit: permit,
            }) {
                Ok(id) => id,
                Err(full) => {
                    if let InFlightOp::SyncFile { tx, .. } = full.into_inner() {
                        deliver_unit_result(tx, Err(slab_full_error()), ctx);
                    }
                    return;
                }
            };
            let sqe = opcode::Fsync::new(Fd(raw_fd))
                .flags(FsyncFlags::DATASYNC)
                .build()
                .user_data(op_id);
            if let Err(err) = push_one_io_sqe(ring, &sqe, slab, ctx)
                && let Some(InFlightOp::SyncFile { tx, .. }) = slab.remove(op_id)
            {
                deliver_unit_result(tx, Err(io_error_to_quorix(err)), ctx);
            }
        }
        UringCmd::FsyncDir { dir_fd, tx, permit } => {
            ctx.shared.stats.record_submission(1);
            let raw_fd = dir_fd.as_raw_fd();
            let op_id = match slab.insert(InFlightOp::FsyncDir {
                dir_fd,
                tx,
                _permit: permit,
            }) {
                Ok(id) => id,
                Err(full) => {
                    if let InFlightOp::FsyncDir { tx, .. } = full.into_inner() {
                        deliver_unit_result(tx, Err(slab_full_error()), ctx);
                    }
                    return;
                }
            };
            let sqe = opcode::Fsync::new(Fd(raw_fd)).build().user_data(op_id);
            if let Err(err) = push_one_io_sqe(ring, &sqe, slab, ctx)
                && let Some(InFlightOp::FsyncDir { tx, .. }) = slab.remove(op_id)
            {
                deliver_unit_result(tx, Err(io_error_to_quorix(err)), ctx);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_write_op(
    ring: &mut IoUring,
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
    fd: Arc<OwnedFd>,
    buf: AlignedBuf,
    base_offset: u64,
    written: usize,
    sync: SyncMode,
    tx: oneshot::Sender<IoBufResult>,
    permit: OwnedSemaphorePermit,
) {
    let raw_fd = fd.as_raw_fd();
    let remaining = buf.len() - written;
    let cur_offset = base_offset + written as u64;
    // SAFETY: `written < buf.len() <= buf.cap()`, keeping `src_ptr` strictly inside the
    // uniquely owned `AlignedBuf` heap allocation.
    let src_ptr = unsafe { buf.as_ptr().add(written) };
    let len_u32 = remaining as u32;

    if sync == SyncMode::Dsync && !ctx.rwf_dsync_supported {
        let Some((write_id, fsync_id, state)) =
            insert_linked_write_pair(slab, fd, buf, base_offset, written, false, tx, permit, ctx)
        else {
            return;
        };
        let (write_sqe, fsync_sqe) =
            build_linked_write_sqes(raw_fd, src_ptr, len_u32, cur_offset, write_id, fsync_id);
        if let Err(err) = push_linked_io_pair(ring, &write_sqe, &fsync_sqe, slab, ctx) {
            let _ = slab.remove(write_id);
            let _ = slab.remove(fsync_id);
            fail_linked_state(&state, io_error_to_quorix(err), slab, ctx);
        }
        return;
    }

    let use_rwf = sync == SyncMode::Dsync && ctx.rwf_dsync_supported;
    let op_id = match slab.insert(InFlightOp::Write {
        fd,
        buf,
        offset: base_offset,
        written,
        sync,
        used_rwf_dsync: use_rwf,
        tx,
        _permit: permit,
    }) {
        Ok(id) => id,
        Err(full) => {
            if let InFlightOp::Write { buf, tx, .. } = full.into_inner() {
                deliver_buf_result(tx, Err(slab_full_error()), buf, slab, ctx);
            }
            return;
        }
    };
    let mut builder = opcode::Write::new(Fd(raw_fd), src_ptr, len_u32).offset(cur_offset);
    if use_rwf {
        builder = builder.rw_flags(libc::RWF_DSYNC);
    }
    let sqe = builder.build().user_data(op_id);
    if let Err(err) = push_one_io_sqe(ring, &sqe, slab, ctx)
        && let Some(InFlightOp::Write { buf, tx, .. }) = slab.remove(op_id)
    {
        deliver_buf_result(tx, Err(io_error_to_quorix(err)), buf, slab, ctx);
    }
}

fn process_cqes(
    ring: &mut IoUring,
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
) {
    let entries: Vec<(u64, i32)> = {
        let cq = ring.completion();
        cq.map(|cqe| (cqe.user_data(), cqe.result())).collect()
    };

    for (user_data, res) in entries {
        if user_data == EVENTFD_USER_DATA {
            ctx.eventfd_armed = false;
            drain_eventfd(ctx.shared.event_fd.as_raw_fd());
            continue;
        }

        // Fast-path orphan reclamation strictly after CQE completion when the caller Future has
        // already dropped its receiver.
        let is_orphan_terminal = match slab.get(user_data) {
            Some(InFlightOp::Read { tx, .. }) => {
                res != -libc::EINTR && res != -libc::EAGAIN && tx.is_closed()
            }
            Some(InFlightOp::Write {
                buf,
                written,
                used_rwf_dsync,
                tx,
                ..
            }) => {
                let will_downgrade =
                    *used_rwf_dsync && (res == -libc::EOPNOTSUPP || res == -libc::EINVAL);
                let will_retry = res == -libc::EINTR || res == -libc::EAGAIN;
                let partial_write = res > 0 && (*written + res as usize) < buf.len();
                !will_downgrade && !will_retry && !partial_write && tx.is_closed()
            }
            _ => false,
        };
        if is_orphan_terminal && slab.reclaim_orphaned(user_data) {
            ctx.shared.stats.record_completion(1);
            decrement_pending(&ctx.shared.pending_commands, &ctx.shared.idle_notify);
            continue;
        }

        let Some(op) = slab.remove(user_data) else {
            continue;
        };

        match op {
            InFlightOp::Read {
                fd,
                mut buf,
                offset,
                len,
                tx,
                _permit,
            } => {
                if res == -libc::EINTR || res == -libc::EAGAIN {
                    retry_read(slab, ctx, fd, buf, offset, len, tx, _permit);
                } else if res < 0 {
                    buf.clear();
                    let err = io_error_to_quorix(io::Error::from_raw_os_error(-res));
                    deliver_buf_result(tx, Err(err), buf, slab, ctx);
                } else {
                    let n = res as usize;
                    buf.set_len(n);
                    deliver_buf_result(tx, Ok(n), buf, slab, ctx);
                }
            }
            InFlightOp::BatchRead {
                fd,
                mut buf,
                offset,
                len,
                idx,
                batch,
            } => {
                if res == -libc::EINTR || res == -libc::EAGAIN {
                    retry_batch_read(slab, ctx, fd, buf, offset, len, idx, batch);
                } else if res < 0 {
                    buf.clear();
                    let err = io_error_to_quorix(io::Error::from_raw_os_error(-res));
                    complete_batch_slot(&batch, idx, Err(err), buf, slab, ctx);
                } else {
                    let n = res as usize;
                    buf.set_len(n);
                    complete_batch_slot(&batch, idx, Ok(n), buf, slab, ctx);
                }
            }
            InFlightOp::Write {
                fd,
                buf,
                offset,
                mut written,
                sync,
                used_rwf_dsync,
                tx,
                _permit,
            } => {
                if used_rwf_dsync && (res == -libc::EOPNOTSUPP || res == -libc::EINVAL) {
                    let disable_on_success = if res == -libc::EOPNOTSUPP {
                        ctx.rwf_dsync_supported = false;
                        false
                    } else {
                        true
                    };
                    queue_linked_write_retry(
                        slab,
                        ctx,
                        fd,
                        buf,
                        offset,
                        written,
                        disable_on_success,
                        tx,
                        _permit,
                    );
                    continue;
                }

                if res == -libc::EINTR || res == -libc::EAGAIN {
                    queue_single_write_retry(
                        slab,
                        ctx,
                        fd,
                        buf,
                        offset,
                        written,
                        sync,
                        used_rwf_dsync,
                        tx,
                        _permit,
                    );
                    continue;
                }

                if res < 0 {
                    let err = io_error_to_quorix(io::Error::from_raw_os_error(-res));
                    deliver_buf_result(tx, Err(err), buf, slab, ctx);
                } else if res == 0 && written < buf.len() {
                    let err = io_error_to_quorix(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "io_uring write returned 0 bytes",
                    ));
                    deliver_buf_result(tx, Err(err), buf, slab, ctx);
                } else {
                    written += res as usize;
                    if written < buf.len() {
                        queue_single_write_retry(
                            slab,
                            ctx,
                            fd,
                            buf,
                            offset,
                            written,
                            sync,
                            used_rwf_dsync,
                            tx,
                            _permit,
                        );
                    } else {
                        deliver_buf_result(tx, Ok(written), buf, slab, ctx);
                    }
                }
            }
            InFlightOp::LinkedWritePart { state } => {
                state.borrow_mut().write_result = Some(res);
                maybe_finish_linked_write(slab, ctx, state);
            }
            InFlightOp::LinkedFsyncPart { state } => {
                state.borrow_mut().fsync_result = Some(res);
                maybe_finish_linked_write(slab, ctx, state);
            }
            InFlightOp::SyncFile { fd, tx, _permit } => {
                if res == -libc::EINTR || res == -libc::EAGAIN {
                    let raw_fd = fd.as_raw_fd();
                    let op_id = match slab.insert(InFlightOp::SyncFile { fd, tx, _permit }) {
                        Ok(id) => id,
                        Err(full) => {
                            if let InFlightOp::SyncFile { tx, .. } = full.into_inner() {
                                deliver_unit_result(tx, Err(slab_full_error()), ctx);
                            }
                            continue;
                        }
                    };
                    let sqe = opcode::Fsync::new(Fd(raw_fd))
                        .flags(FsyncFlags::DATASYNC)
                        .build()
                        .user_data(op_id);
                    ctx.retries.push_back(PendingSubmit::Single(sqe));
                } else {
                    let r = if res < 0 {
                        Err(io_error_to_quorix(io::Error::from_raw_os_error(-res)))
                    } else {
                        Ok(())
                    };
                    deliver_unit_result(tx, r, ctx);
                }
            }
            InFlightOp::FsyncDir {
                dir_fd,
                tx,
                _permit,
            } => {
                if res == -libc::EINTR || res == -libc::EAGAIN {
                    let raw_fd = dir_fd.as_raw_fd();
                    let op_id = match slab.insert(InFlightOp::FsyncDir {
                        dir_fd,
                        tx,
                        _permit,
                    }) {
                        Ok(id) => id,
                        Err(full) => {
                            if let InFlightOp::FsyncDir { tx, .. } = full.into_inner() {
                                deliver_unit_result(tx, Err(slab_full_error()), ctx);
                            }
                            continue;
                        }
                    };
                    let sqe = opcode::Fsync::new(Fd(raw_fd)).build().user_data(op_id);
                    ctx.retries.push_back(PendingSubmit::Single(sqe));
                } else {
                    let r = if res < 0 {
                        Err(io_error_to_quorix(io::Error::from_raw_os_error(-res)))
                    } else {
                        Ok(())
                    };
                    deliver_unit_result(tx, r, ctx);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn retry_read(
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
    fd: Arc<OwnedFd>,
    buf: AlignedBuf,
    offset: u64,
    len: u32,
    tx: oneshot::Sender<IoBufResult>,
    permit: OwnedSemaphorePermit,
) {
    let raw_fd = fd.as_raw_fd();
    let mut op = InFlightOp::Read {
        fd,
        buf,
        offset,
        len,
        tx,
        _permit: permit,
    };
    let ptr = match &mut op {
        InFlightOp::Read { buf, .. } => buf.as_mut_ptr(),
        _ => unreachable!(),
    };
    let op_id = match slab.insert(op) {
        Ok(id) => id,
        Err(full) => {
            if let InFlightOp::Read { mut buf, tx, .. } = full.into_inner() {
                buf.clear();
                deliver_buf_result(tx, Err(slab_full_error()), buf, slab, ctx);
            }
            return;
        }
    };
    let sqe = opcode::Read::new(Fd(raw_fd), ptr, len)
        .offset(offset)
        .build()
        .user_data(op_id);
    ctx.retries.push_back(PendingSubmit::Single(sqe));
}

#[allow(clippy::too_many_arguments)]
fn retry_batch_read(
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
    fd: Arc<OwnedFd>,
    buf: AlignedBuf,
    offset: u64,
    len: u32,
    idx: usize,
    batch: Rc<RefCell<BatchState>>,
) {
    let raw_fd = fd.as_raw_fd();
    let mut op = InFlightOp::BatchRead {
        fd,
        buf,
        offset,
        len,
        idx,
        batch: Rc::clone(&batch),
    };
    let ptr = match &mut op {
        InFlightOp::BatchRead { buf, .. } => buf.as_mut_ptr(),
        _ => unreachable!(),
    };
    let op_id = match slab.insert(op) {
        Ok(id) => id,
        Err(full) => {
            if let InFlightOp::BatchRead { mut buf, .. } = full.into_inner() {
                buf.clear();
                complete_batch_slot(&batch, idx, Err(slab_full_error()), buf, slab, ctx);
            }
            return;
        }
    };
    let sqe = opcode::Read::new(Fd(raw_fd), ptr, len)
        .offset(offset)
        .build()
        .user_data(op_id);
    ctx.retries.push_back(PendingSubmit::Single(sqe));
}

#[allow(clippy::too_many_arguments)]
fn queue_single_write_retry(
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
    fd: Arc<OwnedFd>,
    buf: AlignedBuf,
    base_offset: u64,
    written: usize,
    sync: SyncMode,
    use_rwf: bool,
    tx: oneshot::Sender<IoBufResult>,
    permit: OwnedSemaphorePermit,
) {
    let raw_fd = fd.as_raw_fd();
    let remaining = (buf.len() - written) as u32;
    let cur_offset = base_offset + written as u64;
    // SAFETY: `written < buf.len() <= buf.cap()`, keeping `src_ptr` within the uniquely owned
    // `AlignedBuf` allocation.
    let src_ptr = unsafe { buf.as_ptr().add(written) };
    let op_id = match slab.insert(InFlightOp::Write {
        fd,
        buf,
        offset: base_offset,
        written,
        sync,
        used_rwf_dsync: use_rwf,
        tx,
        _permit: permit,
    }) {
        Ok(id) => id,
        Err(full) => {
            if let InFlightOp::Write { buf, tx, .. } = full.into_inner() {
                deliver_buf_result(tx, Err(slab_full_error()), buf, slab, ctx);
            }
            return;
        }
    };
    let mut builder = opcode::Write::new(Fd(raw_fd), src_ptr, remaining).offset(cur_offset);
    if use_rwf {
        builder = builder.rw_flags(libc::RWF_DSYNC);
    }
    ctx.retries
        .push_back(PendingSubmit::Single(builder.build().user_data(op_id)));
}

#[allow(clippy::too_many_arguments)]
fn insert_linked_write_pair(
    slab: &mut InFlightSlab<InFlightOp>,
    fd: Arc<OwnedFd>,
    buf: AlignedBuf,
    base_offset: u64,
    written: usize,
    disable_rwf_on_success: bool,
    tx: oneshot::Sender<IoBufResult>,
    permit: OwnedSemaphorePermit,
    ctx: &ReactorContext<'_>,
) -> Option<(u64, u64, Rc<RefCell<LinkedWriteState>>)> {
    let state = Rc::new(RefCell::new(LinkedWriteState {
        fd,
        buf: Some(buf),
        base_offset,
        written,
        write_result: None,
        fsync_result: None,
        disable_rwf_on_success,
        tx: Some(tx),
        _permit: permit,
    }));
    let write_id = match slab.insert(InFlightOp::LinkedWritePart {
        state: Rc::clone(&state),
    }) {
        Ok(id) => id,
        Err(_) => {
            fail_linked_state(&state, slab_full_error(), slab, ctx);
            return None;
        }
    };
    let fsync_id = match slab.insert(InFlightOp::LinkedFsyncPart {
        state: Rc::clone(&state),
    }) {
        Ok(id) => id,
        Err(_) => {
            let _ = slab.remove(write_id);
            fail_linked_state(&state, slab_full_error(), slab, ctx);
            return None;
        }
    };
    Some((write_id, fsync_id, state))
}

fn build_linked_write_sqes(
    raw_fd: RawFd,
    src_ptr: *const u8,
    len_u32: u32,
    cur_offset: u64,
    write_id: u64,
    fsync_id: u64,
) -> (squeue::Entry, squeue::Entry) {
    let write_sqe = opcode::Write::new(Fd(raw_fd), src_ptr, len_u32)
        .offset(cur_offset)
        .build()
        .flags(squeue::Flags::IO_LINK)
        .user_data(write_id);
    let fsync_sqe = opcode::Fsync::new(Fd(raw_fd))
        .flags(FsyncFlags::DATASYNC)
        .build()
        .user_data(fsync_id);
    (write_sqe, fsync_sqe)
}

#[allow(clippy::too_many_arguments)]
fn queue_linked_write_retry(
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
    fd: Arc<OwnedFd>,
    buf: AlignedBuf,
    base_offset: u64,
    written: usize,
    disable_rwf_on_success: bool,
    tx: oneshot::Sender<IoBufResult>,
    permit: OwnedSemaphorePermit,
) {
    let raw_fd = fd.as_raw_fd();
    let remaining = (buf.len() - written) as u32;
    let cur_offset = base_offset + written as u64;
    // SAFETY: `written < buf.len() <= buf.cap()`, keeping `src_ptr` within the uniquely owned
    // `AlignedBuf` allocation.
    let src_ptr = unsafe { buf.as_ptr().add(written) };
    let Some((write_id, fsync_id, _state)) = insert_linked_write_pair(
        slab,
        fd,
        buf,
        base_offset,
        written,
        disable_rwf_on_success,
        tx,
        permit,
        ctx,
    ) else {
        return;
    };
    let (write_sqe, fsync_sqe) =
        build_linked_write_sqes(raw_fd, src_ptr, remaining, cur_offset, write_id, fsync_id);
    ctx.retries
        .push_back(PendingSubmit::Linked(write_sqe, fsync_sqe));
}

fn maybe_finish_linked_write(
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
    state_rc: Rc<RefCell<LinkedWriteState>>,
) {
    let (write_res, fsync_res) = {
        let st = state_rc.borrow();
        match (st.write_result, st.fsync_result) {
            (Some(w), Some(f)) => (w, f),
            _ => return,
        }
    };

    if write_res == -libc::EINTR || write_res == -libc::EAGAIN {
        retry_linked_from_state(slab, ctx, state_rc, None);
        return;
    }

    if write_res < 0 {
        let err = io_error_to_quorix(io::Error::from_raw_os_error(-write_res));
        fail_linked_state(&state_rc, err, slab, ctx);
        return;
    }

    let (total_buf_len, prev_written, disable_rwf) = {
        let st = state_rc.borrow();
        (
            st.buf.as_ref().map_or(0, AlignedBuf::len),
            st.written,
            st.disable_rwf_on_success,
        )
    };
    if disable_rwf {
        ctx.rwf_dsync_supported = false;
    }
    if write_res == 0 && prev_written < total_buf_len {
        let err = io_error_to_quorix(io::Error::new(
            io::ErrorKind::WriteZero,
            "linked io_uring write returned 0 bytes",
        ));
        fail_linked_state(&state_rc, err, slab, ctx);
        return;
    }

    let new_written = prev_written + write_res as usize;
    if new_written < total_buf_len {
        retry_linked_from_state(slab, ctx, state_rc, Some(new_written));
        return;
    }

    if fsync_res == -libc::EINTR || fsync_res == -libc::EAGAIN {
        let raw_fd = {
            let mut st = state_rc.borrow_mut();
            st.fsync_result = None;
            st.fd.as_raw_fd()
        };
        let Ok(fsync_id) = slab.insert(InFlightOp::LinkedFsyncPart {
            state: Rc::clone(&state_rc),
        }) else {
            fail_linked_state(&state_rc, slab_full_error(), slab, ctx);
            return;
        };
        let fsync_sqe = opcode::Fsync::new(Fd(raw_fd))
            .flags(FsyncFlags::DATASYNC)
            .build()
            .user_data(fsync_id);
        ctx.retries.push_back(PendingSubmit::Single(fsync_sqe));
        return;
    }

    let outcome = if fsync_res < 0 {
        Err(io_error_to_quorix(io::Error::from_raw_os_error(-fsync_res)))
    } else {
        Ok(new_written)
    };
    let taken = {
        let mut st = state_rc.borrow_mut();
        st.buf.take().zip(st.tx.take())
    };
    if let Some((buf, tx)) = taken {
        deliver_buf_result(tx, outcome, buf, slab, ctx);
    }
}

fn retry_linked_from_state(
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
    state_rc: Rc<RefCell<LinkedWriteState>>,
    override_written: Option<usize>,
) {
    let Ok(inner) = Rc::try_unwrap(state_rc) else {
        return;
    };
    let owned = inner.into_inner();
    let (Some(buf), Some(tx)) = (owned.buf, owned.tx) else {
        return;
    };
    let written = override_written.unwrap_or(owned.written);
    queue_linked_write_retry(
        slab,
        ctx,
        owned.fd,
        buf,
        owned.base_offset,
        written,
        owned.disable_rwf_on_success,
        tx,
        owned._permit,
    );
}

fn fail_linked_state(
    state_rc: &Rc<RefCell<LinkedWriteState>>,
    err: QuorixError,
    slab: &InFlightSlab<InFlightOp>,
    ctx: &ReactorContext<'_>,
) {
    let taken = {
        let mut st = state_rc.borrow_mut();
        st.buf.take().zip(st.tx.take())
    };
    if let Some((buf, tx)) = taken {
        deliver_buf_result(tx, Err(err), buf, slab, ctx);
    }
}

fn complete_batch_slot(
    batch: &Rc<RefCell<BatchState>>,
    idx: usize,
    res: QuorixResult<usize>,
    buf: AlignedBuf,
    slab: &InFlightSlab<InFlightOp>,
    ctx: &ReactorContext<'_>,
) {
    ctx.shared.stats.record_completion(1);
    let finished = {
        let mut st = batch.borrow_mut();
        st.results[idx] = Some((res, buf));
        st.remaining -= 1;
        st.remaining == 0
    };

    if finished {
        let (collected, tx, permit) = {
            let mut st = batch.borrow_mut();
            let collected: BatchResults = st
                .results
                .drain(..)
                .map(|slot| slot.expect("batch slot populated"))
                .collect();
            (collected, st.tx.take(), st._permit.take())
        };
        let n = collected.len() as u64;
        if let Some(tx) = tx
            && let Err(unsent) = tx.send(collected)
        {
            drop(unsent);
            slab.record_orphan_reclaimed(n);
        }
        drop(permit);
        decrement_pending(&ctx.shared.pending_commands, &ctx.shared.idle_notify);
    }
}

fn deliver_buf_result(
    tx: oneshot::Sender<IoBufResult>,
    res: QuorixResult<usize>,
    buf: AlignedBuf,
    slab: &InFlightSlab<InFlightOp>,
    ctx: &ReactorContext<'_>,
) {
    ctx.shared.stats.record_completion(1);
    if let Err(unsent) = tx.send((res, buf)) {
        drop(unsent);
        slab.record_orphan_reclaimed(1);
    }
    decrement_pending(&ctx.shared.pending_commands, &ctx.shared.idle_notify);
}

fn deliver_unit_result(
    tx: oneshot::Sender<QuorixResult<()>>,
    res: QuorixResult<()>,
    ctx: &ReactorContext<'_>,
) {
    ctx.shared.stats.record_completion(1);
    let _ = tx.send(res);
    decrement_pending(&ctx.shared.pending_commands, &ctx.shared.idle_notify);
}

fn flush_retries(
    ring: &mut IoUring,
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
) {
    while let Some(item) = ctx.retries.pop_front() {
        match item {
            PendingSubmit::Single(sqe) => {
                let id = sqe.get_user_data();
                if let Err(err) = push_one_io_sqe(ring, &sqe, slab, ctx) {
                    fail_slab_entry(slab, id, io_error_to_quorix(err), ctx);
                }
            }
            PendingSubmit::Linked(first, second) => {
                let first_id = first.get_user_data();
                let second_id = second.get_user_data();
                if let Err(err) = push_linked_io_pair(ring, &first, &second, slab, ctx) {
                    let _ = slab.remove(second_id);
                    fail_slab_entry(slab, first_id, io_error_to_quorix(err), ctx);
                }
            }
        }
    }
}

fn fail_slab_entry(
    slab: &mut InFlightSlab<InFlightOp>,
    user_data: u64,
    err: QuorixError,
    ctx: &ReactorContext<'_>,
) {
    let Some(op) = slab.remove(user_data) else {
        return;
    };
    match op {
        InFlightOp::Read { mut buf, tx, .. } => {
            buf.clear();
            deliver_buf_result(tx, Err(err), buf, slab, ctx);
        }
        InFlightOp::BatchRead {
            mut buf,
            idx,
            batch,
            ..
        } => {
            buf.clear();
            complete_batch_slot(&batch, idx, Err(err), buf, slab, ctx);
        }
        InFlightOp::Write { buf, tx, .. } => {
            deliver_buf_result(tx, Err(err), buf, slab, ctx);
        }
        InFlightOp::LinkedWritePart { state } | InFlightOp::LinkedFsyncPart { state } => {
            fail_linked_state(&state, err, slab, ctx);
        }
        InFlightOp::SyncFile { tx, .. } | InFlightOp::FsyncDir { tx, .. } => {
            deliver_unit_result(tx, Err(err), ctx);
        }
    }
}

fn ensure_sq_space_for_batch(
    ring: &mut IoUring,
    needed: usize,
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
) {
    let (avail, cap) = {
        let sq = ring.submission();
        let cap = sq.capacity();
        (cap.saturating_sub(sq.len()), cap)
    };
    if avail < needed && needed <= cap {
        let _ = submit_sq_or_drain(ring, slab, ctx);
    }
}

fn push_sqe_raw(
    ring: &mut IoUring,
    entry: &squeue::Entry,
) -> Result<(), io_uring::squeue::PushError> {
    let mut sq = ring.submission();
    // SAFETY: Every `entry` pushed references file descriptors and buffers retained inside
    // `InFlightSlab` (or `shared.event_fd` for `PollAdd`) until the matching CQE returns.
    unsafe { sq.push(entry) }
}

fn push_one_io_sqe(
    ring: &mut IoUring,
    entry: &squeue::Entry,
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
) -> io::Result<()> {
    loop {
        let is_full = { ring.submission().is_full() };
        if !is_full && push_sqe_raw(ring, entry).is_ok() {
            ctx.io_sqes_staged += 1;
            return Ok(());
        }
        submit_sq_or_drain(ring, slab, ctx)?;
    }
}

fn push_linked_io_pair(
    ring: &mut IoUring,
    first: &squeue::Entry,
    second: &squeue::Entry,
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
) -> io::Result<()> {
    loop {
        let avail = {
            let sq = ring.submission();
            sq.capacity().saturating_sub(sq.len())
        };
        if avail >= 2 {
            let mut sq = ring.submission();
            // SAFETY: `first` (`IO_LINK` write) references `AlignedBuf` and `Arc<OwnedFd>` held
            // alive inside `LinkedWriteState` until both linked CQEs return.
            let r1 = unsafe { sq.push(first) };
            if r1.is_ok() {
                // SAFETY: `second` (`Fsync`) references `Arc<OwnedFd>` held alive inside
                // `LinkedWriteState` until both linked CQEs return, and `avail >= 2` ensures the
                // linked pair is never split across submits.
                let r2 = unsafe { sq.push(second) };
                assert!(r2.is_ok(), "SQ had >= 2 slots for linked write+fsync");
                ctx.io_sqes_staged += 2;
                return Ok(());
            }
        }
        submit_sq_or_drain(ring, slab, ctx)?;
    }
}

fn submit_sq_or_drain(
    ring: &mut IoUring,
    slab: &mut InFlightSlab<InFlightOp>,
    ctx: &mut ReactorContext<'_>,
) -> io::Result<()> {
    flush_enter_counter(ctx);
    match ring.submit() {
        Ok(_) => Ok(()),
        Err(err) if err.raw_os_error() == Some(libc::EBUSY) => {
            process_cqes(ring, slab, ctx);
            ring.submit().map(|_| ())
        }
        Err(err) => Err(err),
    }
}

fn increment_pending(pending: &AtomicUsize) {
    pending.fetch_add(1, Ordering::SeqCst);
}

fn decrement_pending(pending: &AtomicUsize, idle_notify: &Notify) {
    if pending.fetch_sub(1, Ordering::SeqCst) == 1 {
        idle_notify.notify_waiters();
    }
}

fn reactor_closed_error() -> QuorixError {
    QuorixError::Io {
        reason: "io_uring reactor is closed".to_owned(),
        caused_by: None,
    }
}

fn reactor_exited_error() -> QuorixError {
    QuorixError::Io {
        reason: "io_uring reactor exited unexpectedly".to_owned(),
        caused_by: None,
    }
}

fn slab_full_error() -> QuorixError {
    QuorixError::RejectedExecution {
        reason: "io_uring reactor in-flight slab is full".to_owned(),
    }
}

// ============================================================================
// Linux Syscall Helpers (at most ONE unsafe op per unsafe block)
// ============================================================================

fn try_build_ring(ring_entries: u32, enable_coop_taskrun: bool) -> io::Result<IoUring> {
    if enable_coop_taskrun {
        match IoUring::builder().setup_coop_taskrun().build(ring_entries) {
            Ok(ring) => return Ok(ring),
            Err(err) if err.raw_os_error() == Some(libc::EINVAL) => {}
            Err(err) => return Err(err),
        }
    }
    IoUring::new(ring_entries)
}

fn open_linux_file(
    path: &Path,
    flags: OpenFlags,
    request_direct: bool,
) -> io::Result<(OwnedFd, bool)> {
    let try_open = |open_flags: OpenFlags, direct: bool| -> io::Result<File> {
        let mut opts = open_flags.to_std_open_options();
        if direct {
            opts.custom_flags(libc::O_DIRECT);
        }
        opts.open(path)
    };

    match try_open(flags, request_direct) {
        Ok(file) => Ok((OwnedFd::from(file), request_direct)),
        Err(err)
            if request_direct
                && matches!(err.raw_os_error(), Some(libc::EINVAL | libc::ENOTSUP)) =>
        {
            match try_open(flags, false) {
                Ok(file) => Ok((OwnedFd::from(file), false)),
                // On Linux tmpfs, `O_CREAT | O_EXCL | O_DIRECT` may create the dentry inside VFS
                // `lookup_open` before `open_check_o_direct()` fails with `EINVAL`. If retrying
                // with `create_new` hits `AlreadyExists`, reopen the newly created file directly.
                Err(retry_err)
                    if flags.create_new && retry_err.kind() == io::ErrorKind::AlreadyExists =>
                {
                    let reopen_flags = flags.with_create_new(false).with_create(false);
                    let file = try_open(reopen_flags, false)?;
                    Ok((OwnedFd::from(file), false))
                }
                Err(retry_err) => Err(retry_err),
            }
        }
        Err(err) => Err(err),
    }
}

fn fd_truncate(fd: &OwnedFd, len: u64) -> io::Result<()> {
    let off: libc::off_t = len.try_into().map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "ftruncate length overflows off_t",
        )
    })?;
    let raw_fd = fd.as_raw_fd();
    loop {
        // SAFETY: `raw_fd` is a valid open file descriptor owned by `fd`, and `off >= 0`.
        let rc = unsafe { libc::ftruncate(raw_fd, off) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() != Some(libc::EINTR) {
            return Err(err);
        }
    }
}

fn fd_len(fd: &OwnedFd) -> io::Result<u64> {
    let raw_fd = fd.as_raw_fd();
    let mut stat = MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `raw_fd` is a valid open file descriptor owned by `fd`, and `stat.as_mut_ptr()`
    // points to properly aligned writable stack storage for `libc::stat`.
    let rc = unsafe { libc::fstat(raw_fd, stat.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `libc::fstat` returned `0`, so the kernel fully initialized `stat`.
    let stat = unsafe { stat.assume_init() };
    u64::try_from(stat.st_size).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "fstat reported negative file length",
        )
    })
}

fn create_eventfd() -> io::Result<OwnedFd> {
    // SAFETY: `eventfd` creates a new kernel descriptor without reading or writing caller memory.
    let raw = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw >= 0` is a freshly allocated descriptor owned exclusively by this caller.
    Ok(unsafe { OwnedFd::from_raw_fd(raw) })
}

fn write_eventfd(fd: RawFd) {
    let val = 1u64.to_ne_bytes();
    let ptr = val.as_ptr().cast::<libc::c_void>();
    // SAFETY: `fd` is an open `OwnedFd` kept alive by `ReactorShardShared`, and `ptr` points to
    // 8 initialized stack bytes for the duration of the syscall.
    let _ = unsafe { libc::write(fd, ptr, val.len()) };
}

fn drain_eventfd(fd: RawFd) {
    let mut buf = [0u8; 8];
    let ptr = buf.as_mut_ptr().cast::<libc::c_void>();
    loop {
        // SAFETY: `fd` is an open `OwnedFd` kept alive by `ReactorShardShared`, and `ptr` points
        // to 8 writable stack bytes for the duration of the syscall.
        let rc = unsafe { libc::read(fd, ptr, buf.len()) };
        if rc >= 0 {
            break;
        }
        if io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
            break;
        }
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use std::future::Future;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::task::{Context, Waker};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;
    use crate::aligned_buf::AlignedBufPool;

    struct XorShift64(u64);

    impl XorShift64 {
        fn new(seed: u64) -> Self {
            Self(if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            })
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock")
                .as_nanos();
            let pid = std::process::id();
            let path =
                std::env::temp_dir().join(format!("quorix_uring_{name}_{pid}_{seq}_{nanos}"));
            std::fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn child(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn require_uring_or_skip(config: ReactorConfig) -> Option<LinuxUringStorageIo> {
        match LinuxUringStorageIo::probe_and_new(config) {
            Ok(io) => Some(io),
            Err(err) if err.is_unavailable() => {
                if std::env::var("QUORIX_REQUIRE_IO_URING").as_deref() == Ok("1") {
                    panic!("QUORIX_REQUIRE_IO_URING=1 but io_uring unavailable: {err}");
                }
                eprintln!("[linux_uring] skipping live io_uring test: {err}");
                None
            }
            Err(err) => panic!("unexpected io_uring init error: {err}"),
        }
    }

    fn fill_pattern(buf: &mut AlignedBuf, block_idx: usize) {
        buf.resize(PAGE_SIZE, 0);
        let seed = (block_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95) ^ 0xA5A5_5A5A_1234_5678;
        let mut rng = XorShift64::new(seed);
        for chunk in buf.as_mut_slice().as_chunks_mut::<8>().0 {
            *chunk = rng.next_u64().to_le_bytes();
        }
    }

    fn fill_tagged_block(buf: &mut AlignedBuf, block_idx: usize) {
        buf.resize(PAGE_SIZE, 0);
        let tag = (block_idx as u64) | 0xCAFE_0000_0000_0000;
        let slice = buf.as_mut_slice();
        slice[0..8].copy_from_slice(&tag.to_le_bytes());
        let mut rng = XorShift64::new(tag ^ 0xDEAD_BEEF_1122_3344);
        for chunk in slice[8..PAGE_SIZE - 8].as_chunks_mut::<8>().0 {
            *chunk = rng.next_u64().to_le_bytes();
        }
        let checksum = slice[0..PAGE_SIZE - 8]
            .iter()
            .fold(0xCBF2_9CE4_8422_2325u64, |acc, &b| {
                (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
            });
        slice[PAGE_SIZE - 8..PAGE_SIZE].copy_from_slice(&checksum.to_le_bytes());
    }

    fn verify_tagged_or_zero(block: &[u8], block_idx: usize) {
        assert_eq!(block.len(), PAGE_SIZE);
        if block.iter().all(|&b| b == 0) {
            return;
        }
        let stored_tag = u64::from_le_bytes(block[0..8].try_into().expect("8B tag"));
        let expected_tag = (block_idx as u64) | 0xCAFE_0000_0000_0000;
        assert_eq!(stored_tag, expected_tag, "block {block_idx} tag mismatch");
        let expected_checksum = block[0..PAGE_SIZE - 8]
            .iter()
            .fold(0xCBF2_9CE4_8422_2325u64, |acc, &b| {
                (acc ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
            });
        let stored_checksum = u64::from_le_bytes(
            block[PAGE_SIZE - 8..PAGE_SIZE]
                .try_into()
                .expect("8B checksum"),
        );
        assert_eq!(
            stored_checksum, expected_checksum,
            "block {block_idx} checksum mismatch"
        );
    }

    #[test]
    fn probe_and_new_detects_available_or_seccomp_unavailable() {
        let cfg = ReactorConfig::default().with_worker_count(1);
        match LinuxUringStorageIo::probe_and_new(cfg) {
            Ok(io) => {
                eprintln!("[linux_uring] probe succeeded: {:?}", io.config());
                io.shutdown();
            }
            Err(UringInitError::Unavailable {
                raw_os_error,
                source,
            }) => {
                assert!(matches!(raw_os_error, Some(libc::EPERM | libc::ENOSYS)));
                eprintln!(
                    "[linux_uring] probe cleanly detected unavailability (errno={raw_os_error:?}): {source}"
                );
            }
            Err(err) => panic!("unexpected probe error: {err}"),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn uring_storage_io_crud_and_32_read_single_enter_and_linked_dsync() {
        let Some(io) = require_uring_or_skip(ReactorConfig::default().with_worker_count(1)) else {
            return;
        };
        let dir = TempDir::new("crud_batch");
        let pool = AlignedBufPool::with_capacity(64);
        let tmp_path = dir.child("segment.qseg.tmp");
        let final_path = dir.child("segment.qseg");

        let file = io
            .open_direct(&tmp_path, OpenFlags::create_truncate())
            .await
            .expect("open_direct");
        io.fsync_dir(&dir.path).await.expect("fsync_dir");

        const BLOCKS: usize = 64;
        let total_bytes = (BLOCKS * PAGE_SIZE) as u64;
        io.preallocate_zeroed(&file, total_bytes)
            .await
            .expect("preallocate_zeroed");
        assert_eq!(file.len().await.expect("len"), total_bytes);

        let mut expected = vec![0u8; BLOCKS * PAGE_SIZE];
        for idx in 0..BLOCKS {
            let mut wbuf = pool.acquire(PAGE_SIZE);
            fill_pattern(&mut wbuf, idx);
            expected[idx * PAGE_SIZE..(idx + 1) * PAGE_SIZE].copy_from_slice(&wbuf);
            let sync = if idx % 16 == 0 {
                SyncMode::Dsync
            } else {
                SyncMode::None
            };
            let (res, _) = file.write_at((idx * PAGE_SIZE) as u64, wbuf, sync).await;
            assert_eq!(res.expect("write_at"), PAGE_SIZE);
        }
        file.fsync().await.expect("fsync");

        // Verify 32 random 4KB reads execute in a SINGLE io_uring_enter submission call.
        let mut rng = XorShift64::new(0x1234_5678_9ABC_DEF0);
        let indices: Vec<usize> = (0..32)
            .map(|_| (rng.next_u64() as usize) % BLOCKS)
            .collect();
        let ops: Vec<(u64, usize, AlignedBuf)> = indices
            .iter()
            .map(|&idx| ((idx * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE)))
            .collect();

        let before = io.stats().snapshot();
        let batch_out = file.read_batch(ops).await;
        let after = io.stats().snapshot();

        assert_eq!(batch_out.len(), 32);
        for (i, (res, buf)) in batch_out.into_iter().enumerate() {
            assert_eq!(res.expect("batch read"), PAGE_SIZE);
            let idx = indices[i];
            assert_eq!(
                buf.as_slice(),
                &expected[idx * PAGE_SIZE..(idx + 1) * PAGE_SIZE]
            );
        }
        assert_eq!(after.enter_calls - before.enter_calls, 1);
        assert_eq!(after.batch_submissions - before.batch_submissions, 1);
        assert_eq!(after.submissions - before.submissions, 32);
        assert_eq!(after.completions - before.completions, 32);

        // Exercise open_buffered, atomic_rename, mmap_read_only, read_dir, remove_file.
        io.atomic_rename(&tmp_path, &final_path)
            .await
            .expect("atomic_rename");
        io.fsync_dir(&dir.path).await.expect("fsync_dir");

        let mapped = io
            .mmap_read_only(&final_path)
            .await
            .expect("mmap_read_only");
        assert_eq!(mapped.as_slice(), expected.as_slice());
        drop(mapped);

        let buffered_path = dir.child("buffered.dat");
        let bfile = io
            .open_buffered(&buffered_path, OpenFlags::create_truncate())
            .await
            .expect("open_buffered");
        assert!(!bfile.is_direct_io());
        let mut bbuf = pool.acquire(PAGE_SIZE);
        bbuf.write_from_slice(b"buffered-hello").expect("fits");
        let (bw, _) = bfile.write_at(0, bbuf, SyncMode::Dsync).await;
        assert_eq!(bw.expect("buffered write"), 14);
        let (br, rb) = bfile.read_at(0, 14, pool.acquire(PAGE_SIZE)).await;
        assert_eq!(br.expect("buffered read"), 14);
        assert_eq!(rb.as_slice(), b"buffered-hello");
        drop(rb);

        let entries = io.read_dir(&dir.path).await.expect("read_dir");
        assert_eq!(entries, vec![buffered_path.clone(), final_path]);
        io.remove_file(&buffered_path).await.expect("remove_file");

        io.wait_idle().await;
        assert_eq!(io.stats().inflight(), 0);
        io.shutdown();

        // Exercise IOSQE_IO_LINK (Write + Fsync(DATASYNC)) fallback path deterministically.
        let linked_io = LinuxUringStorageIo::probe_and_new_without_rwf_dsync(
            ReactorConfig::default().with_worker_count(1),
        )
        .expect("linked io_uring init");
        let linked_path = dir.child("linked.dat");
        let lfile = linked_io
            .open_direct(&linked_path, OpenFlags::create_truncate())
            .await
            .expect("open linked");
        let mut lw = pool.acquire(PAGE_SIZE);
        lw.resize(PAGE_SIZE, 0x5C);
        let (lwr, _) = lfile.write_at(0, lw, SyncMode::Dsync).await;
        assert_eq!(lwr.expect("linked write"), PAGE_SIZE);
        let (lrr, lrb) = lfile.read_at(0, PAGE_SIZE, pool.acquire(PAGE_SIZE)).await;
        assert_eq!(lrr.expect("linked read"), PAGE_SIZE);
        assert!(lrb.iter().all(|&b| b == 0x5C));
        drop(lrb);
        linked_io.wait_idle().await;
        assert_eq!(linked_io.stats().inflight(), 0);
        linked_io.shutdown();

        assert_eq!(pool.stats().checked_out, 0);
        pool.clear();
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn uring_10k_concurrent_batch_dsync_and_random_future_drops() {
        const TOTAL_OPS: usize = 10_000;
        const FIXTURE_BLOCKS: usize = 64;
        const SCRATCH_BLOCKS: usize = 128;
        const CONCURRENCY: usize = 128;

        let Some(io) = require_uring_or_skip(ReactorConfig::default()) else {
            return;
        };
        let dir = TempDir::new("stress_10k");
        let pool = AlignedBufPool::with_capacity(256);

        let fixture = io
            .open_direct(&dir.child("fixture.bin"), OpenFlags::create_truncate())
            .await
            .expect("open fixture");
        let scratch = io
            .open_direct(&dir.child("scratch.bin"), OpenFlags::create_truncate())
            .await
            .expect("open scratch");

        let mut expected_fixture = vec![0u8; FIXTURE_BLOCKS * PAGE_SIZE];
        for idx in 0..FIXTURE_BLOCKS {
            let mut buf = pool.acquire(PAGE_SIZE);
            fill_pattern(&mut buf, idx);
            expected_fixture[idx * PAGE_SIZE..(idx + 1) * PAGE_SIZE].copy_from_slice(&buf);
            let (res, _) = fixture
                .write_at((idx * PAGE_SIZE) as u64, buf, SyncMode::None)
                .await;
            assert_eq!(res.expect("fixture write"), PAGE_SIZE);
        }
        fixture.fsync().await.expect("fixture fsync");
        io.preallocate_zeroed(&scratch, (SCRATCH_BLOCKS * PAGE_SIZE) as u64)
            .await
            .expect("scratch preallocate");

        let expected_fixture = Arc::new(expected_fixture);
        let sem = Arc::new(Semaphore::new(CONCURRENCY));
        let mut join_set = tokio::task::JoinSet::new();
        let mut rng = XorShift64::new(0x2026_1218_CAFE_BABE);

        for op_idx in 0..TOTAL_OPS {
            let permit = Arc::clone(&sem).acquire_owned().await.expect("sem");
            let p = Arc::clone(&pool);
            let fix = fixture.clone();
            let scr = scratch.clone();
            let exp = Arc::clone(&expected_fixture);

            let r = rng.next_u64();
            let op_kind = (r % 100) as usize;
            let cancel_mode = ((r >> 8) % 100) as usize;
            let block_idx = ((r >> 16) as usize) % FIXTURE_BLOCKS;
            let scratch_idx = ((r >> 24) as usize) % SCRATCH_BLOCKS;

            let handle = join_set.spawn(async move {
                let _permit = permit;
                if cancel_mode < 20 {
                    let mut cx = Context::from_waker(Waker::noop());
                    match op_kind {
                        0..=39 => {
                            let mut fut = Box::pin(fix.read_at(
                                (block_idx * PAGE_SIZE) as u64,
                                PAGE_SIZE,
                                p.acquire(PAGE_SIZE),
                            ));
                            let _ = fut.as_mut().poll(&mut cx);
                        }
                        40..=69 => {
                            let ops = (0..4)
                                .map(|k| {
                                    let b = (block_idx + k) % FIXTURE_BLOCKS;
                                    ((b * PAGE_SIZE) as u64, PAGE_SIZE, p.acquire(PAGE_SIZE))
                                })
                                .collect();
                            let mut fut = Box::pin(fix.read_batch(ops));
                            let _ = fut.as_mut().poll(&mut cx);
                        }
                        _ => {
                            let mut buf = p.acquire(PAGE_SIZE);
                            fill_tagged_block(&mut buf, scratch_idx);
                            let sync = if op_idx % 8 == 0 {
                                SyncMode::Dsync
                            } else {
                                SyncMode::None
                            };
                            let mut fut =
                                Box::pin(scr.write_at((scratch_idx * PAGE_SIZE) as u64, buf, sync));
                            let _ = fut.as_mut().poll(&mut cx);
                        }
                    }
                    return;
                }

                if cancel_mode < 40 {
                    match op_kind {
                        0..=39 => {
                            let fut = fix.read_at(
                                (block_idx * PAGE_SIZE) as u64,
                                PAGE_SIZE,
                                p.acquire(PAGE_SIZE),
                            );
                            tokio::pin!(fut);
                            tokio::select! {
                                biased;
                                _ = tokio::task::yield_now() => {}
                                (res, out) = &mut fut => {
                                    assert_eq!(res.expect("read_at"), PAGE_SIZE);
                                    assert_eq!(
                                        out.as_slice(),
                                        &exp[block_idx * PAGE_SIZE..(block_idx + 1) * PAGE_SIZE]
                                    );
                                }
                            }
                        }
                        40..=69 => {
                            let ops = (0..4)
                                .map(|k| {
                                    let b = (block_idx + k) % FIXTURE_BLOCKS;
                                    ((b * PAGE_SIZE) as u64, PAGE_SIZE, p.acquire(PAGE_SIZE))
                                })
                                .collect();
                            let fut = fix.read_batch(ops);
                            tokio::pin!(fut);
                            tokio::select! {
                                biased;
                                _ = tokio::task::yield_now() => {}
                                results = &mut fut => {
                                    for (k, (res, out)) in results.into_iter().enumerate() {
                                        let b = (block_idx + k) % FIXTURE_BLOCKS;
                                        assert_eq!(res.expect("read_batch"), PAGE_SIZE);
                                        assert_eq!(
                                            out.as_slice(),
                                            &exp[b * PAGE_SIZE..(b + 1) * PAGE_SIZE]
                                        );
                                    }
                                }
                            }
                        }
                        _ => {
                            let mut buf = p.acquire(PAGE_SIZE);
                            fill_tagged_block(&mut buf, scratch_idx);
                            let fut = scr.write_at(
                                (scratch_idx * PAGE_SIZE) as u64,
                                buf,
                                SyncMode::Dsync,
                            );
                            tokio::pin!(fut);
                            tokio::select! {
                                biased;
                                _ = tokio::task::yield_now() => {}
                                (res, _) = &mut fut => {
                                    assert_eq!(res.expect("write_at dsync"), PAGE_SIZE);
                                }
                            }
                        }
                    }
                    return;
                }

                match op_kind {
                    0..=39 => {
                        let (res, out) = fix
                            .read_at(
                                (block_idx * PAGE_SIZE) as u64,
                                PAGE_SIZE,
                                p.acquire(PAGE_SIZE),
                            )
                            .await;
                        assert_eq!(res.expect("read_at"), PAGE_SIZE);
                        assert_eq!(
                            out.as_slice(),
                            &exp[block_idx * PAGE_SIZE..(block_idx + 1) * PAGE_SIZE]
                        );
                    }
                    40..=69 => {
                        let ops = (0..4)
                            .map(|k| {
                                let b = (block_idx + k) % FIXTURE_BLOCKS;
                                ((b * PAGE_SIZE) as u64, PAGE_SIZE, p.acquire(PAGE_SIZE))
                            })
                            .collect();
                        let results = fix.read_batch(ops).await;
                        for (k, (res, out)) in results.into_iter().enumerate() {
                            let b = (block_idx + k) % FIXTURE_BLOCKS;
                            assert_eq!(res.expect("read_batch"), PAGE_SIZE);
                            assert_eq!(out.as_slice(), &exp[b * PAGE_SIZE..(b + 1) * PAGE_SIZE]);
                        }
                    }
                    _ => {
                        let mut buf = p.acquire(PAGE_SIZE);
                        fill_tagged_block(&mut buf, scratch_idx);
                        let sync = if op_idx % 8 == 0 {
                            SyncMode::Dsync
                        } else {
                            SyncMode::None
                        };
                        let (res, _) = scr
                            .write_at((scratch_idx * PAGE_SIZE) as u64, buf, sync)
                            .await;
                        assert_eq!(res.expect("write_at"), PAGE_SIZE);
                    }
                }
            });

            if (40..50).contains(&cancel_mode) {
                if op_idx % 3 == 0 {
                    tokio::task::yield_now().await;
                }
                handle.abort();
            }
        }

        while let Some(res) = join_set.join_next().await {
            if let Err(err) = res {
                assert!(err.is_cancelled(), "task panicked under stress: {err}");
            }
        }

        io.wait_idle().await;
        let snap = io.stats().snapshot();
        assert_eq!(snap.inflight, 0);
        assert!(
            snap.orphan_reclaimed > 0,
            "expected orphaned AlignedBuf reclamations, got {snap:?}"
        );
        assert_eq!(pool.stats().checked_out, 0);

        for idx in 0..FIXTURE_BLOCKS {
            let (res, buf) = fixture
                .read_at((idx * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE))
                .await;
            assert_eq!(res.expect("verify fixture"), PAGE_SIZE);
            assert_eq!(
                buf.as_slice(),
                &expected_fixture[idx * PAGE_SIZE..(idx + 1) * PAGE_SIZE]
            );
        }

        for idx in 0..SCRATCH_BLOCKS {
            let (res, buf) = scratch
                .read_at((idx * PAGE_SIZE) as u64, PAGE_SIZE, pool.acquire(PAGE_SIZE))
                .await;
            assert_eq!(res.expect("verify scratch"), PAGE_SIZE);
            verify_tagged_or_zero(buf.as_slice(), idx);
        }

        io.wait_idle().await;
        io.shutdown();
        pool.clear();
        assert_eq!(pool.stats().checked_out, 0);
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
        eprintln!("[linux_uring] 10k stress stats: {snap:?}");
    }
}
