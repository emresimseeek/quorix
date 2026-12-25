//! Unified native [`StorageIo`] backend with automatic Linux `seccomp` fallback.
//!
//! This module is 100% safe Rust. On Linux, [`NativeStorageIo::new`] probes `io_uring_setup` and
//! transparently falls back to [`BlockingStorageIo`] when the kernel or container `seccomp` policy
//! rejects `io_uring` with `EPERM` or `ENOSYS`, recording the raw errno and emitting a single
//! structured diagnostic line. On macOS, it selects [`BlockingStorageIo`] backed by `F_NOCACHE`
//! and `F_FULLFSYNC`.

use std::fmt;
use std::os::fd::RawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[cfg(target_os = "linux")]
use quorix_common::QuorixError;
use quorix_common::QuorixResult;

#[cfg(target_os = "linux")]
use super::UringInitError;
use super::blocking_pool::{BlockingFile, BlockingStorageIo};
#[cfg(target_os = "linux")]
use super::linux_uring::{LinuxUringFile, LinuxUringStorageIo};
use super::{ReactorConfig, ReactorStats};
use crate::aligned_buf::AlignedBuf;
use crate::mmap_slice::MmapSlice;
use crate::traits::{OpenFlags, RandomReadWrite, StorageIo, SyncMode};

/// Active native storage backend selected by [`NativeStorageIo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageBackendKind {
    /// Dedicated Linux `io_uring` reactor threads (`O_DIRECT` + `RWF_DSYNC` / `IOSQE_IO_LINK`).
    LinuxIoUring,
    /// Linux blocking `pread`/`pwrite` fallback pool (`O_DIRECT` + `fdatasync` + `fsync(dir)`).
    LinuxBlockingFallback,
    /// macOS blocking `pread`/`pwrite` pool (`F_NOCACHE` + `ftruncate` + `F_FULLFSYNC`).
    MacOsBlocking,
}

impl StorageBackendKind {
    /// Returns a stable snake_case identifier suitable for logs and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LinuxIoUring => "linux_io_uring",
            Self::LinuxBlockingFallback => "linux_blocking_fallback",
            Self::MacOsBlocking => "macos_blocking",
        }
    }
}

impl fmt::Display for StorageBackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(any(target_os = "linux", test))]
pub(crate) fn format_seccomp_fallback_diagnostic(
    errno: Option<i32>,
    reason: &str,
    config: ReactorConfig,
) -> String {
    let config = config.normalized();
    let errno_label = match errno {
        Some(code) if code == libc::EPERM => format!("EPERM({code})"),
        Some(code) if code == libc::ENOSYS => format!("ENOSYS({code})"),
        Some(code) => code.to_string(),
        None => "unknown".to_owned(),
    };
    let escaped_reason = reason.replace(['\r', '\n'], " ").replace('"', "'");
    format!(
        "level=INFO component=quorix-storage event=io_uring_fallback backend={} errno={} workers={} max_inflight={} reason=\"{}\"",
        StorageBackendKind::LinuxBlockingFallback.as_str(),
        errno_label,
        config.worker_count,
        config.max_inflight_per_reactor,
        escaped_reason,
    )
}

#[derive(Clone, Debug)]
enum NativeBackend {
    #[cfg(target_os = "linux")]
    LinuxIoUring(LinuxUringStorageIo),
    Blocking(BlockingStorageIo),
}

/// Unified native [`StorageIo`] handle selecting the best available OS backend at startup.
#[derive(Clone, Debug)]
pub struct NativeStorageIo {
    backend: NativeBackend,
    fallback_reason: Option<i32>,
}

impl NativeStorageIo {
    /// Probes the host platform and initializes the optimal native storage backend.
    ///
    /// Uses `config.worker_count` for whichever backend is selected. Call
    /// [`Self::new_with_blocking_workers`] to size the blocking pool separately when `io_uring`
    /// is unavailable or on macOS.
    pub fn new(config: ReactorConfig) -> QuorixResult<Self> {
        Self::new_with_blocking_workers(config, config.worker_count)
    }

    /// Probes the host platform and initializes the optimal native storage backend, using
    /// `blocking_worker_count` threads when [`BlockingStorageIo`] is selected.
    ///
    /// - On Linux: attempts `LinuxUringStorageIo::probe_and_new` with `config`; on `EPERM` or
    ///   `ENOSYS`, emits one structured diagnostic line to stderr and transparently falls back to
    ///   [`BlockingStorageIo`] with `blocking_worker_count` workers and [`Self::fallback_reason`]
    ///   populated.
    /// - On macOS: initializes [`BlockingStorageIo`] with `blocking_worker_count` workers using
    ///   `F_NOCACHE` and `F_FULLFSYNC`.
    pub fn new_with_blocking_workers(
        config: ReactorConfig,
        blocking_worker_count: usize,
    ) -> QuorixResult<Self> {
        #[cfg(target_os = "linux")]
        {
            match LinuxUringStorageIo::probe_and_new(config) {
                Ok(uring) => Ok(Self {
                    backend: NativeBackend::LinuxIoUring(uring),
                    fallback_reason: None,
                }),
                Err(UringInitError::Unavailable {
                    raw_os_error,
                    source,
                }) => {
                    let blocking_cfg = config.with_worker_count(blocking_worker_count);
                    let blocking = BlockingStorageIo::new(blocking_cfg)?;
                    let line = format_seccomp_fallback_diagnostic(
                        raw_os_error,
                        &source.to_string(),
                        blocking.config(),
                    );
                    eprintln!("{line}");
                    Ok(Self {
                        backend: NativeBackend::Blocking(blocking),
                        fallback_reason: raw_os_error,
                    })
                }
                Err(err) => Err(err.into_quorix_error()),
            }
        }
        #[cfg(target_os = "macos")]
        {
            let blocking_cfg = config.with_worker_count(blocking_worker_count);
            let blocking = BlockingStorageIo::new(blocking_cfg)?;
            Ok(Self {
                backend: NativeBackend::Blocking(blocking),
                fallback_reason: None,
            })
        }
    }

    /// Initializes [`NativeStorageIo`] using [`ReactorConfig::default`] and
    /// [`ReactorConfig::default_blocking_worker_count`] for blocking backends.
    pub fn default_new() -> QuorixResult<Self> {
        Self::new_with_blocking_workers(
            ReactorConfig::default(),
            ReactorConfig::default_blocking_worker_count(),
        )
    }

    /// Bypasses Linux `io_uring` probing and initializes [`BlockingStorageIo`] directly.
    ///
    /// Intended for deterministic testing of the `seccomp` fallback path alongside live
    /// `io_uring` on unrestricted kernels.
    pub fn new_forced_fallback(config: ReactorConfig) -> QuorixResult<Self> {
        let blocking = BlockingStorageIo::new(config)?;
        Ok(Self {
            backend: NativeBackend::Blocking(blocking),
            fallback_reason: None,
        })
    }

    /// Returns the active [`StorageBackendKind`].
    #[must_use]
    pub fn backend_kind(&self) -> StorageBackendKind {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(_) => StorageBackendKind::LinuxIoUring,
            NativeBackend::Blocking(_) => {
                #[cfg(target_os = "linux")]
                {
                    StorageBackendKind::LinuxBlockingFallback
                }
                #[cfg(target_os = "macos")]
                {
                    StorageBackendKind::MacOsBlocking
                }
            }
        }
    }

    /// Returns the raw OS errno that triggered automatic `io_uring` fallback, if any.
    #[must_use]
    pub fn fallback_reason(&self) -> Option<i32> {
        self.fallback_reason
    }

    /// Returns the normalized [`ReactorConfig`] active on this backend.
    #[must_use]
    pub fn config(&self) -> ReactorConfig {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => uring.config(),
            NativeBackend::Blocking(blocking) => blocking.config(),
        }
    }

    /// Returns the shared telemetry counters for the active backend.
    #[must_use]
    pub fn stats(&self) -> &Arc<ReactorStats> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => uring.stats(),
            NativeBackend::Blocking(blocking) => blocking.stats(),
        }
    }

    /// Waits asynchronously until all queued and in-flight operations have completed.
    pub async fn wait_idle(&self) {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => uring.wait_idle().await,
            NativeBackend::Blocking(blocking) => blocking.wait_idle().await,
        }
    }

    /// Gracefully drains all in-flight operations and joins all worker threads.
    pub fn shutdown(&self) {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => uring.shutdown(),
            NativeBackend::Blocking(blocking) => blocking.shutdown(),
        }
    }
}

#[derive(Clone, Debug)]
enum NativeFileInner {
    #[cfg(target_os = "linux")]
    LinuxIoUring(LinuxUringFile),
    Blocking(BlockingFile),
}

/// Cloneable file handle issued by [`NativeStorageIo`].
#[derive(Clone, Debug)]
pub struct NativeFile {
    inner: NativeFileInner,
}

impl NativeFile {
    /// Returns `true` if `O_DIRECT` (Linux) or `F_NOCACHE` (macOS) is active on this descriptor.
    #[must_use]
    pub fn is_direct_io(&self) -> bool {
        match &self.inner {
            #[cfg(target_os = "linux")]
            NativeFileInner::LinuxIoUring(file) => file.is_direct_io(),
            NativeFileInner::Blocking(file) => file.is_direct_io(),
        }
    }

    /// Returns the raw file descriptor owned by this handle.
    #[must_use]
    pub fn as_raw_fd(&self) -> RawFd {
        match &self.inner {
            #[cfg(target_os = "linux")]
            NativeFileInner::LinuxIoUring(file) => file.as_raw_fd(),
            NativeFileInner::Blocking(file) => file.as_raw_fd(),
        }
    }
}

impl RandomReadWrite for NativeFile {
    async fn read_at(
        &self,
        offset: u64,
        len: usize,
        buf: AlignedBuf,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        match &self.inner {
            #[cfg(target_os = "linux")]
            NativeFileInner::LinuxIoUring(file) => file.read_at(offset, len, buf).await,
            NativeFileInner::Blocking(file) => file.read_at(offset, len, buf).await,
        }
    }

    async fn read_batch(
        &self,
        ops: Vec<(u64, usize, AlignedBuf)>,
    ) -> Vec<(QuorixResult<usize>, AlignedBuf)> {
        match &self.inner {
            #[cfg(target_os = "linux")]
            NativeFileInner::LinuxIoUring(file) => file.read_batch(ops).await,
            NativeFileInner::Blocking(file) => file.read_batch(ops).await,
        }
    }

    async fn write_at(
        &self,
        offset: u64,
        buf: AlignedBuf,
        sync: SyncMode,
    ) -> (QuorixResult<usize>, AlignedBuf) {
        match &self.inner {
            #[cfg(target_os = "linux")]
            NativeFileInner::LinuxIoUring(file) => file.write_at(offset, buf, sync).await,
            NativeFileInner::Blocking(file) => file.write_at(offset, buf, sync).await,
        }
    }

    async fn fsync(&self) -> QuorixResult<()> {
        match &self.inner {
            #[cfg(target_os = "linux")]
            NativeFileInner::LinuxIoUring(file) => file.fsync().await,
            NativeFileInner::Blocking(file) => file.fsync().await,
        }
    }

    async fn len(&self) -> QuorixResult<u64> {
        match &self.inner {
            #[cfg(target_os = "linux")]
            NativeFileInner::LinuxIoUring(file) => file.len().await,
            NativeFileInner::Blocking(file) => file.len().await,
        }
    }
}

impl StorageIo for NativeStorageIo {
    type File = NativeFile;

    async fn open_direct(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let inner = match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => {
                NativeFileInner::LinuxIoUring(uring.open_direct(path, flags).await?)
            }
            NativeBackend::Blocking(blocking) => {
                NativeFileInner::Blocking(blocking.open_direct(path, flags).await?)
            }
        };
        Ok(NativeFile { inner })
    }

    async fn open_buffered(&self, path: &Path, flags: OpenFlags) -> QuorixResult<Self::File> {
        let inner = match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => {
                NativeFileInner::LinuxIoUring(uring.open_buffered(path, flags).await?)
            }
            NativeBackend::Blocking(blocking) => {
                NativeFileInner::Blocking(blocking.open_buffered(path, flags).await?)
            }
        };
        Ok(NativeFile { inner })
    }

    async fn mmap_read_only(&self, path: &Path) -> QuorixResult<MmapSlice> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => uring.mmap_read_only(path).await,
            NativeBackend::Blocking(blocking) => blocking.mmap_read_only(path).await,
        }
    }

    async fn preallocate_zeroed(&self, file: &Self::File, len: u64) -> QuorixResult<()> {
        match (&self.backend, &file.inner) {
            #[cfg(target_os = "linux")]
            (NativeBackend::LinuxIoUring(uring), NativeFileInner::LinuxIoUring(f)) => {
                uring.preallocate_zeroed(f, len).await
            }
            (NativeBackend::Blocking(blocking), NativeFileInner::Blocking(f)) => {
                blocking.preallocate_zeroed(f, len).await
            }
            #[cfg(target_os = "linux")]
            _ => Err(QuorixError::IllegalArgument {
                reason: "NativeFile belongs to a different storage backend".to_owned(),
            }),
        }
    }

    async fn fsync_dir(&self, dir: &Path) -> QuorixResult<()> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => uring.fsync_dir(dir).await,
            NativeBackend::Blocking(blocking) => blocking.fsync_dir(dir).await,
        }
    }

    async fn atomic_rename(&self, from: &Path, to: &Path) -> QuorixResult<()> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => uring.atomic_rename(from, to).await,
            NativeBackend::Blocking(blocking) => blocking.atomic_rename(from, to).await,
        }
    }

    async fn read_dir(&self, dir: &Path) -> QuorixResult<Vec<PathBuf>> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => uring.read_dir(dir).await,
            NativeBackend::Blocking(blocking) => blocking.read_dir(dir).await,
        }
    }

    async fn remove_file(&self, path: &Path) -> QuorixResult<()> {
        match &self.backend {
            #[cfg(target_os = "linux")]
            NativeBackend::LinuxIoUring(uring) => uring.remove_file(path).await,
            NativeBackend::Blocking(blocking) => blocking.remove_file(path).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_backend_kind_display_and_as_str() {
        assert_eq!(StorageBackendKind::LinuxIoUring.as_str(), "linux_io_uring");
        assert_eq!(
            StorageBackendKind::LinuxBlockingFallback.as_str(),
            "linux_blocking_fallback"
        );
        assert_eq!(StorageBackendKind::MacOsBlocking.as_str(), "macos_blocking");

        assert_eq!(
            StorageBackendKind::LinuxIoUring.to_string(),
            "linux_io_uring"
        );
        assert_eq!(
            StorageBackendKind::LinuxBlockingFallback.to_string(),
            "linux_blocking_fallback"
        );
        assert_eq!(
            StorageBackendKind::MacOsBlocking.to_string(),
            "macos_blocking"
        );
    }

    #[test]
    fn seccomp_fallback_diagnostic_line_is_structured() {
        let cfg = ReactorConfig::default()
            .with_worker_count(2)
            .with_max_inflight_per_reactor(2048);

        let eperm_line =
            format_seccomp_fallback_diagnostic(Some(libc::EPERM), "Operation not permitted", cfg);
        assert!(!eperm_line.contains('\n'));
        assert!(eperm_line.contains("level=INFO"));
        assert!(eperm_line.contains("component=quorix-storage"));
        assert!(eperm_line.contains("event=io_uring_fallback"));
        assert!(eperm_line.contains("backend=linux_blocking_fallback"));
        assert!(eperm_line.contains(&format!("errno=EPERM({})", libc::EPERM)));
        assert!(eperm_line.contains("workers=2"));
        assert!(eperm_line.contains("max_inflight=2048"));
        assert!(eperm_line.contains("reason=\"Operation not permitted\""));

        let enosys_line =
            format_seccomp_fallback_diagnostic(Some(libc::ENOSYS), "line1\nline2 \"quoted\"", cfg);
        assert!(!enosys_line.contains('\n'));
        assert!(enosys_line.contains(&format!("errno=ENOSYS({})", libc::ENOSYS)));
        assert!(enosys_line.contains("reason=\"line1 line2 'quoted'\""));

        let unknown_line = format_seccomp_fallback_diagnostic(None, "blocked", cfg);
        assert!(unknown_line.contains("errno=unknown"));
    }

    #[test]
    fn native_storage_io_trait_bounds() {
        fn assert_bounds<S: StorageIo + Clone + Send + Sync + 'static>() {}
        assert_bounds::<BlockingStorageIo>();
        assert_bounds::<NativeStorageIo>();
    }
}
