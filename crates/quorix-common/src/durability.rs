//! The calls that make written data survive a loss of power.
//!
//! Every file and directory sync of the server goes through here, so that dev/test builds
//! (`debug_assertions`) or builds with feature `fault-points` can see what is durable and fail a
//! sync. In release builds without `fault-points`, each function is the plain call and the
//! interception is a constant `None`, which the compiler removes.

use std::fs::File;
use std::io;
use std::os::fd::AsFd;
use std::path::Path;

/// `fsync` of `file`.
#[inline]
pub fn sync_all(file: &File) -> io::Result<()> {
    intercept_file(file).unwrap_or_else(|| file.sync_all())
}

/// `fdatasync` of `file`.
#[inline]
pub fn sync_data(file: &File) -> io::Result<()> {
    intercept_file(file).unwrap_or_else(|| file.sync_data())
}

/// Syncs the entries of the directory `dir`.
#[inline]
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    intercept_dir(dir).unwrap_or_else(|| File::open(dir)?.sync_all())
}

#[cfg(not(any(debug_assertions, feature = "fault-points")))]
mod hooks {
    use super::{AsFd, Path, io};

    /// The result of the sync of `file`, when a test does it in place of the system.
    #[inline(always)]
    pub fn intercept_file(_file: &impl AsFd) -> Option<io::Result<()>> {
        None
    }

    /// Like [`intercept_file`] for a directory.
    #[inline(always)]
    pub fn intercept_dir(_dir: &Path) -> Option<io::Result<()>> {
        None
    }

    /// Whether a test does the syncs.
    #[inline(always)]
    #[must_use]
    pub const fn intercepting() -> bool {
        false
    }

    /// The size of a new WAL file: `size`, unless a test asks for smaller ones.
    #[inline(always)]
    #[must_use]
    pub const fn wal_segment_bytes(size: u64) -> u64 {
        size
    }
}

#[cfg(any(debug_assertions, feature = "fault-points"))]
mod hooks {
    use std::fs::File;
    use std::sync::{Arc, PoisonError, RwLock};

    use super::{AsFd, Path, io};

    /// What a test sees of the syncs. The real sync is not made while one is installed.
    pub trait Observer: Send + Sync {
        /// A sync of a file; an error is what the caller gets.
        fn file_sync(&self, file: &File) -> io::Result<()>;
        /// A sync of the entries of a directory.
        fn dir_sync(&self, dir: &Path) -> io::Result<()>;
        /// The size of new WAL files.
        fn wal_segment_bytes(&self) -> u64;
    }

    static OBSERVER: RwLock<Option<Arc<dyn Observer>>> = RwLock::new(None);

    fn observer() -> Option<Arc<dyn Observer>> {
        OBSERVER
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Installs `next` for the whole process, or removes the observer.
    pub fn observe(next: Option<Arc<dyn Observer>>) {
        *OBSERVER.write().unwrap_or_else(PoisonError::into_inner) = next;
    }

    /// The result of the sync of `file`, when a test does it in place of the system.
    pub fn intercept_file(file: &impl AsFd) -> Option<io::Result<()>> {
        let observer = observer()?;
        Some(
            file.as_fd()
                .try_clone_to_owned()
                .and_then(|fd| observer.file_sync(&File::from(fd))),
        )
    }

    /// Like [`intercept_file`] for a directory.
    pub fn intercept_dir(dir: &Path) -> Option<io::Result<()>> {
        observer().map(|observer| observer.dir_sync(dir))
    }

    /// Whether a test does the syncs.
    #[must_use]
    pub fn intercepting() -> bool {
        observer().is_some()
    }

    /// The size of a new WAL file: `size`, unless a test asks for smaller ones.
    #[must_use]
    pub fn wal_segment_bytes(size: u64) -> u64 {
        observer().map_or(size, |observer| observer.wal_segment_bytes())
    }
}

pub use hooks::*;
