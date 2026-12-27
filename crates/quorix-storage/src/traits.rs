//! Storage I/O trait contracts and open/sync configuration types.
//!
//! Uses static RPITIT (`#[trait_variant::make(Send)]`) so hot-path callers (`io_uring`,
//! macOS `F_NOCACHE`/`F_FULLFSYNC`, Linux blocking fallback, and `SimStorageIo`) avoid
//! heap-allocated `BoxFuture` boxing per I/O operation while remaining `Send` across
//! multi-threaded Tokio executors.

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};

use quorix_common::QuorixResult;

use crate::aligned_buf::AlignedBuf;
use crate::mmap_slice::{FileAdvice, MmapSlice};

/// Write durability mode passed to [`RandomReadWrite::write_at`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncMode {
    /// Write without forcing device flush (buffered in page cache or un-fsynced WAL frame).
    #[default]
    None,
    /// Data-sync write (`RWF_DSYNC` / linked `FDATASYNC` on Linux, `F_FULLFSYNC` on macOS).
    Dsync,
}

/// File open mode flags for [`StorageIo::open_direct`] and [`StorageIo::open_buffered`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenFlags {
    /// Open file for reading.
    pub read: bool,
    /// Open file for writing.
    pub write: bool,
    /// Create the file if it does not already exist.
    pub create: bool,
    /// Atomically fail if the file already exists (ignores `create` / `truncate` per stdlib).
    pub create_new: bool,
    /// Truncate an existing file to zero bytes when opening for write.
    pub truncate: bool,
}

impl OpenFlags {
    /// Read-only flags (`read: true`).
    #[must_use]
    pub const fn read_only() -> Self {
        Self {
            read: true,
            write: false,
            create: false,
            create_new: false,
            truncate: false,
        }
    }

    /// Read-write flags for an existing file (`read: true, write: true`).
    #[must_use]
    pub const fn read_write() -> Self {
        Self {
            read: true,
            write: true,
            create: false,
            create_new: false,
            truncate: false,
        }
    }

    /// Read-write + create flags (`read: true, write: true, create: true`).
    #[must_use]
    pub const fn read_write_create() -> Self {
        Self {
            read: true,
            write: true,
            create: true,
            create_new: false,
            truncate: false,
        }
    }

    /// Canonical flags for direct-I/O WAL segments (`read: true, write: true, create: true`).
    #[must_use]
    pub const fn direct_wal_rw() -> Self {
        Self::read_write_create()
    }

    /// Exclusively creates a new read-write file (`create_new: true`).
    #[must_use]
    pub const fn create_new() -> Self {
        Self {
            read: true,
            write: true,
            create: false,
            create_new: true,
            truncate: false,
        }
    }

    /// Creates or truncates a read-write file (`create: true, truncate: true`).
    #[must_use]
    pub const fn create_truncate() -> Self {
        Self {
            read: true,
            write: true,
            create: true,
            create_new: false,
            truncate: true,
        }
    }

    /// Overrides the `read` flag.
    #[must_use]
    pub const fn with_read(mut self, read: bool) -> Self {
        self.read = read;
        self
    }

    /// Overrides the `write` flag.
    #[must_use]
    pub const fn with_write(mut self, write: bool) -> Self {
        self.write = write;
        self
    }

    /// Overrides the `create` flag.
    #[must_use]
    pub const fn with_create(mut self, create: bool) -> Self {
        self.create = create;
        self
    }

    /// Overrides the `create_new` flag.
    #[must_use]
    pub const fn with_create_new(mut self, create_new: bool) -> Self {
        self.create_new = create_new;
        self
    }

    /// Overrides the `truncate` flag.
    #[must_use]
    pub const fn with_truncate(mut self, truncate: bool) -> Self {
        self.truncate = truncate;
        self
    }

    /// Converts these flags into standard library [`std::fs::OpenOptions`].
    #[must_use]
    pub fn to_std_open_options(self) -> OpenOptions {
        let mut opts = OpenOptions::new();
        opts.read(self.read)
            .write(self.write)
            .create(self.create)
            .create_new(self.create_new)
            .truncate(self.truncate);
        opts
    }
}

/// Asynchronous random-access file handle with ownership-passing [`AlignedBuf`] semantics.
///
/// Passing ownership of [`AlignedBuf`] into async I/O methods ensures that even if a caller's
/// `Future` is cancelled mid-flight, the underlying reactor retains exclusive ownership of the
/// DMA buffer until kernel I/O completes (zero DMA Use-After-Free).
#[expect(
    clippy::len_without_is_empty,
    reason = "locks exact RandomReadWrite trait surface"
)]
#[trait_variant::make(Send)]
pub trait RandomReadWrite: Send + Sync + 'static {
    /// Reads up to `len` bytes starting at `offset` into `buf`, returning `(result, buf)`.
    async fn read_at(
        &self,
        offset: u64,
        len: usize,
        buf: AlignedBuf,
    ) -> (QuorixResult<usize>, AlignedBuf);

    /// Submits a batch of `(offset, len, buf)` read operations and returns their results in order.
    async fn read_batch(
        &self,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> Vec<(QuorixResult<usize>, AlignedBuf)>;

    /// Writes `buf.as_slice()` (`0..buf.len()`) starting at `offset` using `sync` durability mode.
    async fn write_at(
        &self,
        offset: u64,
        buf: AlignedBuf,
        sync: SyncMode,
    ) -> (QuorixResult<usize>, AlignedBuf);

    /// Flushes all buffered file data and metadata to durable storage (`fdatasync`/`F_FULLFSYNC`).
    async fn fsync(&self) -> QuorixResult<()>;

    /// Queries the current logical byte length of the file.
    async fn len(&self) -> QuorixResult<u64>;

    /// Hints to the OS how upcoming buffered reads in `[offset, offset + len)` will be accessed
    /// (`len == 0` means to EOF). No-op for direct I/O and simulation backends.
    fn advise_read(&self, _advice: FileAdvice, _offset: u64, _len: u64) -> QuorixResult<()> {
        Ok(())
    }
}

/// Abstract storage backend (`io_uring`, Linux blocking fallback, macOS `F_NOCACHE`, or `SimStorageIo`).
#[trait_variant::make(Send)]
pub trait StorageIo: Send + Sync + 'static {
    /// Concrete file handle returned by this storage backend.
    type File: RandomReadWrite;

    /// Opens a file with direct/unbuffered I/O (`O_DIRECT` on Linux, `F_NOCACHE` on macOS).
    async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File>;

    /// Opens a file using OS buffered I/O.
    async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File>;

    /// Maps an immutable file read-only (`MmapSlice::Mmap` on OS, `MmapSlice::Memory` in DST).
    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice>;

    /// Preallocates a zero-filled file of `len` bytes without unwritten-extent fragmentation.
    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()>;

    /// Flushes directory metadata (`fsync(dir_fd)`) so file creations and renames are crash-durable.
    async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()>;

    /// Atomically renames `from` to `to` within the same filesystem.
    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()>;

    /// Lists entries inside `dir`.
    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>>;

    /// Removes the file at `path`.
    async fn remove_file(&self, path: &Path) -> QuorixResult<()>;
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::future::Future;
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll, Waker};

    use quorix_common::QuorixError;

    use super::*;
    use crate::aligned_buf::{AlignedBufPool, PAGE_SIZE};

    fn block_on<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(val) => val,
            Poll::Pending => panic!("MockStorageIo futures always complete immediately"),
        }
    }

    fn assert_send<F: Future + Send>(f: F) -> F {
        f
    }

    #[derive(Clone, Default)]
    struct MockFile {
        data: Arc<Mutex<Vec<u8>>>,
        synced: Arc<Mutex<bool>>,
    }

    impl RandomReadWrite for MockFile {
        async fn read_at(
            &self,
            offset: u64,
            len: usize,
            mut buf: AlignedBuf,
        ) -> (QuorixResult<usize>, AlignedBuf) {
            if len > buf.cap() {
                buf.clear();
                return (
                    Err(QuorixError::IllegalArgument {
                        reason: "read len exceeds buffer capacity".to_owned(),
                    }),
                    buf,
                );
            }
            let guard = self.data.lock().expect("mock file mutex");
            let start = offset as usize;
            if start >= guard.len() {
                buf.clear();
                return (Ok(0), buf);
            }
            let n = len.min(guard.len() - start);
            buf.copy_from_slice(&guard[start..start + n]);
            (Ok(n), buf)
        }

        async fn read_batch(
            &self,
            ops: Vec<(u64, usize, AlignedBuf)>,
        ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
            let mut out = Vec::with_capacity(ops.len());
            for (offset, len, buf) in ops {
                out.push(self.read_at(offset, len, buf).await);
            }
            out
        }

        async fn write_at(
            &self,
            offset: u64,
            buf: AlignedBuf,
            sync: SyncMode,
        ) -> (QuorixResult<usize>, AlignedBuf) {
            {
                let mut guard = self.data.lock().expect("mock file mutex");
                let start = offset as usize;
                let end = start + buf.len();
                if end > guard.len() {
                    guard.resize(end, 0);
                }
                guard[start..end].copy_from_slice(buf.as_slice());
            }
            if sync == SyncMode::Dsync {
                *self.synced.lock().expect("synced flag") = true;
            }
            (Ok(buf.len()), buf)
        }

        async fn fsync(&self) -> QuorixResult<()> {
            *self.synced.lock().expect("synced flag") = true;
            Ok(())
        }

        async fn len(&self) -> QuorixResult<u64> {
            let guard = self.data.lock().expect("mock file mutex");
            Ok(guard.len() as u64)
        }
    }

    #[derive(Default)]
    struct MockStorageIo {
        files: Mutex<BTreeMap<PathBuf, MockFile>>,
        synced_dirs: Mutex<BTreeSet<PathBuf>>,
    }

    impl MockStorageIo {
        fn open_with_flags(&self, path: &Path, flags: OpenFlags) -> QuorixResult<MockFile> {
            let mut map = self.files.lock().expect("files mutex");
            if flags.create_new && map.contains_key(path) {
                return Err(QuorixError::Io {
                    reason: format!("file already exists: {}", path.display()),
                    caused_by: None,
                });
            }
            if let Some(existing) = map.get(path) {
                if flags.truncate && flags.write {
                    existing.data.lock().expect("data").clear();
                }
                return Ok(existing.clone());
            }
            if flags.create || flags.create_new {
                let file = MockFile::default();
                map.insert(path.to_path_buf(), file.clone());
                return Ok(file);
            }
            Err(QuorixError::Io {
                reason: format!("file not found: {}", path.display()),
                caused_by: None,
            })
        }
    }

    impl StorageIo for MockStorageIo {
        type File = MockFile;

        async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
            self.open_with_flags(path, flags)
        }

        async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
            self.open_with_flags(path, flags)
        }

        async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice> {
            let map = self.files.lock().expect("files mutex");
            let file = map.get(path).ok_or_else(|| QuorixError::Io {
                reason: format!("missing file for mmap: {}", path.display()),
                caused_by: None,
            })?;
            let bytes = file.data.lock().expect("data").clone();
            Ok(MmapSlice::from_bytes(bytes))
        }

        async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
            let mut guard = file.data.lock().expect("data");
            let target = len as usize;
            if guard.len() < target {
                guard.resize(target, 0);
            }
            Ok(())
        }

        async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
            self.synced_dirs
                .lock()
                .expect("synced dirs")
                .insert(dir.to_path_buf());
            Ok(())
        }

        async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
            let mut map = self.files.lock().expect("files mutex");
            let file = map.remove(from).ok_or_else(|| QuorixError::Io {
                reason: format!("rename source missing: {}", from.display()),
                caused_by: None,
            })?;
            map.insert(to.to_path_buf(), file);
            Ok(())
        }

        async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
            let map = self.files.lock().expect("files mutex");
            Ok(map
                .keys()
                .filter(|p| p.parent() == Some(dir))
                .cloned()
                .collect())
        }

        async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
            let mut map = self.files.lock().expect("files mutex");
            map.remove(path).ok_or_else(|| QuorixError::Io {
                reason: format!("remove target missing: {}", path.display()),
                caused_by: None,
            })?;
            Ok(())
        }
    }

    #[test]
    fn sync_mode_and_open_flags_constructors() {
        assert_eq!(SyncMode::default(), SyncMode::None);

        let ro = OpenFlags::read_only();
        assert!(ro.read && !ro.write && !ro.create && !ro.create_new && !ro.truncate);

        let rw = OpenFlags::read_write();
        assert!(rw.read && rw.write && !rw.create && !rw.create_new && !rw.truncate);

        let rwc = OpenFlags::read_write_create();
        assert!(rwc.read && rwc.write && rwc.create && !rwc.create_new && !rwc.truncate);
        assert_eq!(OpenFlags::direct_wal_rw(), rwc);

        let cn = OpenFlags::create_new();
        assert!(cn.read && cn.write && !cn.create && cn.create_new && !cn.truncate);

        let ct = OpenFlags::create_truncate();
        assert!(ct.read && ct.write && ct.create && !ct.create_new && ct.truncate);

        let custom = OpenFlags::read_only()
            .with_read(false)
            .with_write(true)
            .with_create(true)
            .with_create_new(true)
            .with_truncate(true);
        assert!(!custom.read);
        assert!(custom.write && custom.create && custom.create_new && custom.truncate);

        let _opts = OpenFlags::read_write_create().to_std_open_options();
    }

    #[test]
    fn storage_io_and_random_read_write_contract_roundtrip() {
        fn assert_storage_bounds<S: StorageIo>() {}
        assert_storage_bounds::<MockStorageIo>();

        let storage = MockStorageIo::default();
        let pool = AlignedBufPool::new();
        let dir = PathBuf::from("/shard/0");
        let tmp_path = dir.join("seg_01.qseg.tmp");
        let final_path = dir.join("seg_01.qseg");
        let wal_path = dir.join("wal_0001.qwal");

        let file = block_on(assert_send(
            storage.open_direct(&tmp_path, OpenFlags::create_new()),
        ))
        .expect("open_direct");

        let mut wbuf = pool.acquire(PAGE_SIZE);
        wbuf.write_from_slice(b"hello-quorix-storage")
            .expect("write fits");
        let (wres, wbuf_back) = block_on(assert_send(file.write_at(0, wbuf, SyncMode::Dsync)));
        assert_eq!(wres.expect("write_at"), 20);
        assert_eq!(wbuf_back.len(), 20);
        drop(wbuf_back);

        block_on(assert_send(file.fsync())).expect("fsync");
        assert_eq!(block_on(assert_send(file.len())).expect("len"), 20);

        let rbuf = pool.acquire(PAGE_SIZE);
        let (rres, rbuf_back) = block_on(assert_send(file.read_at(6, 6, rbuf)));
        assert_eq!(rres.expect("read_at"), 6);
        assert_eq!(rbuf_back.as_slice(), b"quorix");
        drop(rbuf_back);

        let batch = vec![
            (0u64, 5usize, pool.acquire(PAGE_SIZE)),
            (13u64, 7usize, pool.acquire(PAGE_SIZE)),
        ];
        let batch_out = block_on(assert_send(file.read_batch(batch)));
        assert_eq!(batch_out.len(), 2);
        assert_eq!(batch_out[0].0.as_ref().copied().expect("batch 0"), 5);
        assert_eq!(batch_out[0].1.as_slice(), b"hello");
        assert_eq!(batch_out[1].0.as_ref().copied().expect("batch 1"), 7);
        assert_eq!(batch_out[1].1.as_slice(), b"storage");
        drop(batch_out);

        block_on(assert_send(storage.atomic_rename(&tmp_path, &final_path)))
            .expect("atomic_rename");
        block_on(assert_send(storage.fsync_dir(&dir))).expect("fsync_dir");

        let mapped = block_on(assert_send(storage.mmap_read_only(&final_path))).expect("mmap");
        assert_eq!(&*mapped, b"hello-quorix-storage");

        let wal = block_on(assert_send(
            storage.open_buffered(&wal_path, OpenFlags::direct_wal_rw()),
        ))
        .expect("open_buffered");
        block_on(assert_send(storage.preallocate_zeroed(&wal, 8192))).expect("preallocate");
        assert_eq!(block_on(assert_send(wal.len())).expect("wal len"), 8192);

        let entries = block_on(assert_send(storage.read_dir(&dir))).expect("read_dir");
        assert_eq!(entries, vec![final_path.clone(), wal_path.clone()]);

        block_on(assert_send(storage.remove_file(&wal_path))).expect("remove_file");
        let entries_after = block_on(assert_send(storage.read_dir(&dir))).expect("read_dir after");
        assert_eq!(entries_after, vec![final_path]);

        assert_eq!(pool.stats().checked_out, 0);
    }
}
