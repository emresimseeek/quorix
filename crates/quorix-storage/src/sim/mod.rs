//! Deterministic 2-layer in-memory [`StorageIo`](crate::traits::StorageIo) backend for DST.
//!
//! Models POSIX/Linux/NVMe crash semantics with zero OS syscalls (100% Miri-safe):
//! - **2-layer page cache:** per-inode `durable_pages` + `durable_len` vs `dirty_pages` +
//!   `dirty_len` + per-512B-sector dirty bitmaps (`u8` per 4KB page).
//! - **2-layer directory metadata:** per-directory `durable_entries` vs `dirty_entries`,
//!   requiring explicit `fsync_dir` to survive [`SimStorageIo::simulate_power_loss`].
//! - **Seeded fault injection:** deterministic `EIO` / `ENOSPC` injection via [`SimFaultRule`]
//!   and [`SimFaultConfig`], plus block reordering and 512B sub-sector torn writes on power loss.
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`).

#![deny(unsafe_code)]

use std::fmt;

use quorix_common::QuorixError;

pub mod fs;

pub use fs::{SimFile, SimStorageIo};

/// Simulated 4KB page/block size matching [`crate::aligned_buf::PAGE_SIZE`].
pub const SIM_PAGE_SIZE: usize = crate::aligned_buf::PAGE_SIZE;

/// Simulated 512-byte physical disk sector size for torn-write injection.
pub const SIM_SECTOR_SIZE: usize = 512;

/// Number of 512-byte sectors contained in each 4KB simulated page (`8`).
pub const SIM_SECTORS_PER_PAGE: usize = SIM_PAGE_SIZE / SIM_SECTOR_SIZE;

/// Parts-per-million denominator used by [`SimFaultConfig`] probabilities.
pub(crate) const PPM_SCALE: u32 = 1_000_000;

/// Stable internal identifier for a simulated inode across renames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InodeId(pub(crate) u64);

impl InodeId {
    /// Returns the raw numeric inode identifier.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Fault error class injected by [`SimStorageIo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimFaultKind {
    /// Simulates a generic storage I/O error (`EIO`).
    Io,
    /// Simulates an out-of-space error (`ENOSPC`).
    NoSpace,
}

impl SimFaultKind {
    /// Materializes a [`QuorixError::Io`] describing this fault on `op` and `path`.
    #[must_use]
    pub(crate) fn to_error(self, op: SimFaultOp, path: &str) -> QuorixError {
        let reason = match self {
            Self::Io => format!("simulated EIO during {op} on '{path}'"),
            Self::NoSpace => {
                format!("simulated ENOSPC (no space left on device) during {op} on '{path}'")
            }
        };
        QuorixError::Io {
            reason,
            caused_by: None,
        }
    }
}

/// Storage operation targeted by [`SimFaultRule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimFaultOp {
    /// [`crate::traits::RandomReadWrite::read_at`] (and individual reads in `read_batch`).
    ReadAt,
    /// [`crate::traits::RandomReadWrite::write_at`].
    WriteAt,
    /// [`crate::traits::RandomReadWrite::fsync`] (and the sync step of `SyncMode::Dsync`).
    Fsync,
    /// [`crate::traits::StorageIo::fsync_dir`].
    FsyncDir,
    /// [`crate::traits::StorageIo::atomic_rename`].
    AtomicRename,
    /// [`crate::traits::StorageIo::preallocate_zeroed`].
    PreallocateZeroed,
}

impl fmt::Display for SimFaultOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::ReadAt => "read_at",
            Self::WriteAt => "write_at",
            Self::Fsync => "fsync",
            Self::FsyncDir => "fsync_dir",
            Self::AtomicRename => "atomic_rename",
            Self::PreallocateZeroed => "preallocate_zeroed",
        };
        f.write_str(name)
    }
}

/// Targeted one-shot, counted, or persistent fault injection rule for [`SimStorageIo`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimFaultRule {
    /// Operation that triggers this rule.
    pub op: SimFaultOp,
    /// Error kind returned when triggered.
    pub kind: SimFaultKind,
    /// Optional substring matched against the target path (or either path on `atomic_rename`).
    pub path_contains: Option<String>,
    /// Remaining trigger count (`None` fires indefinitely until cleared).
    pub remaining: Option<usize>,
}

impl SimFaultRule {
    /// Creates a rule that fires exactly once.
    #[must_use]
    pub const fn one_shot(op: SimFaultOp, kind: SimFaultKind) -> Self {
        Self {
            op,
            kind,
            path_contains: None,
            remaining: Some(1),
        }
    }

    /// Creates a rule that fires on every matching operation until cleared.
    #[must_use]
    pub const fn persistent(op: SimFaultOp, kind: SimFaultKind) -> Self {
        Self {
            op,
            kind,
            path_contains: None,
            remaining: None,
        }
    }

    /// Restricts this rule to fire `count` times before expiring.
    #[must_use]
    pub const fn with_count(mut self, count: usize) -> Self {
        self.remaining = Some(count);
        self
    }

    /// Restricts this rule to paths containing `pattern`.
    #[must_use]
    pub fn with_path_filter(mut self, pattern: impl Into<String>) -> Self {
        self.path_contains = Some(pattern.into());
        self
    }
}

/// Seeded probabilistic fault injection configuration (rates in parts-per-million `0..=1_000_000`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimFaultConfig {
    /// PRNG seed driving probabilistic fault rolls.
    pub seed: u64,
    /// Probability (ppm) of `EIO` on `read_at`.
    pub read_eio_ppm: u32,
    /// Probability (ppm) of `EIO` on `write_at` / `preallocate_zeroed`.
    pub write_eio_ppm: u32,
    /// Probability (ppm) of `ENOSPC` on `write_at` / `preallocate_zeroed`.
    pub write_enospc_ppm: u32,
    /// Probability (ppm) of `EIO` on `fsync` (including `SyncMode::Dsync`).
    pub fsync_eio_ppm: u32,
    /// Probability (ppm) of `EIO` on `fsync_dir`.
    pub fsync_dir_eio_ppm: u32,
    /// Probability (ppm) of `EIO` on `atomic_rename`.
    pub rename_eio_ppm: u32,
    /// Probability (ppm) of `ENOSPC` on `atomic_rename`.
    pub rename_enospc_ppm: u32,
}

impl Default for SimFaultConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl SimFaultConfig {
    /// Returns a configuration with all probabilistic faults disabled.
    #[must_use]
    pub const fn disabled() -> Self {
        Self::new(0)
    }

    /// Creates a new configuration seeded with `seed` and all fault probabilities set to `0`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self {
            seed,
            read_eio_ppm: 0,
            write_eio_ppm: 0,
            write_enospc_ppm: 0,
            fsync_eio_ppm: 0,
            fsync_dir_eio_ppm: 0,
            rename_eio_ppm: 0,
            rename_enospc_ppm: 0,
        }
    }

    /// Sets the `read_at` `EIO` probability in ppm (clamped to `1_000_000`).
    #[must_use]
    pub const fn with_read_eio_ppm(mut self, ppm: u32) -> Self {
        self.read_eio_ppm = if ppm > PPM_SCALE { PPM_SCALE } else { ppm };
        self
    }

    /// Sets the `write_at` / `preallocate_zeroed` `EIO` probability in ppm (clamped to `1_000_000`).
    #[must_use]
    pub const fn with_write_eio_ppm(mut self, ppm: u32) -> Self {
        self.write_eio_ppm = if ppm > PPM_SCALE { PPM_SCALE } else { ppm };
        self
    }

    /// Sets the `write_at` / `preallocate_zeroed` `ENOSPC` probability in ppm (clamped to `1_000_000`).
    #[must_use]
    pub const fn with_write_enospc_ppm(mut self, ppm: u32) -> Self {
        self.write_enospc_ppm = if ppm > PPM_SCALE { PPM_SCALE } else { ppm };
        self
    }

    /// Sets the `fsync` `EIO` probability in ppm (clamped to `1_000_000`).
    #[must_use]
    pub const fn with_fsync_eio_ppm(mut self, ppm: u32) -> Self {
        self.fsync_eio_ppm = if ppm > PPM_SCALE { PPM_SCALE } else { ppm };
        self
    }

    /// Sets the `fsync_dir` `EIO` probability in ppm (clamped to `1_000_000`).
    #[must_use]
    pub const fn with_fsync_dir_eio_ppm(mut self, ppm: u32) -> Self {
        self.fsync_dir_eio_ppm = if ppm > PPM_SCALE { PPM_SCALE } else { ppm };
        self
    }

    /// Sets the `atomic_rename` `EIO` probability in ppm (clamped to `1_000_000`).
    #[must_use]
    pub const fn with_rename_eio_ppm(mut self, ppm: u32) -> Self {
        self.rename_eio_ppm = if ppm > PPM_SCALE { PPM_SCALE } else { ppm };
        self
    }

    /// Sets the `atomic_rename` `ENOSPC` probability in ppm (clamped to `1_000_000`).
    #[must_use]
    pub const fn with_rename_enospc_ppm(mut self, ppm: u32) -> Self {
        self.rename_enospc_ppm = if ppm > PPM_SCALE { PPM_SCALE } else { ppm };
        self
    }
}

/// Point-in-time I/O and fault telemetry counters reported by [`SimStorageIo::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SimStorageStats {
    /// Total `open_direct` / `open_buffered` calls.
    pub opens: u64,
    /// Total `read_at` calls (including individual reads dispatched by `read_batch`).
    pub reads: u64,
    /// Total `read_batch` calls.
    pub read_batches: u64,
    /// Total `write_at` calls.
    pub writes: u64,
    /// Total `write_at(..., SyncMode::Dsync)` calls.
    pub dsync_writes: u64,
    /// Total explicit `fsync()` calls.
    pub fsyncs: u64,
    /// Total `fsync_dir()` calls.
    pub fsync_dirs: u64,
    /// Total `preallocate_zeroed()` calls.
    pub preallocates: u64,
    /// Total `atomic_rename()` calls.
    pub renames: u64,
    /// Total `remove_file()` calls.
    pub removes: u64,
    /// Total `mmap_read_only()` calls.
    pub mmaps: u64,
    /// Total bytes successfully read.
    pub bytes_read: u64,
    /// Total bytes successfully written.
    pub bytes_written: u64,
    /// Total faults injected (both rule-based and probabilistic).
    pub faults_injected: u64,
    /// Total simulated power-loss events executed.
    pub power_losses: u64,
}

/// Summary of state mutations applied by [`SimStorageIo::simulate_power_loss`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PowerLossReport {
    /// Seed supplied to `simulate_power_loss`.
    pub seed: u64,
    /// Number of un-fsynced directory entries added, removed, or changed that reverted.
    pub reverted_dir_entries: usize,
    /// Number of unreachable inodes garbage-collected after directory reversion.
    pub dropped_unlinked_inodes: usize,
    /// Number of surviving inodes retained after directory reversion.
    pub surviving_inodes: usize,
    /// Number of surviving inodes that had dirty pages, dirty length, or dirty metadata.
    pub dirty_inodes_affected: usize,
    /// Number of dirty 4KB pages completely dropped on power loss.
    pub dropped_dirty_pages: usize,
    /// Number of dirty 4KB pages fully persisted on power loss.
    pub persisted_dirty_pages: usize,
    /// Number of dirty 4KB pages partially persisted at 512B sub-sector granularity.
    pub torn_pages: usize,
    /// Total dirty 512B sub-sectors left with prior durable bytes inside torn pages.
    pub torn_sectors: usize,
    /// Number of surviving inodes whose length reverted or only partially extended.
    pub length_reverted_inodes: usize,
}
