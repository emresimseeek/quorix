//! Page-aligned sealed executable memory slabs (W^X) with deferred `munmap`.
//!
//! On macOS `arm64`, mappings are created with `MAP_JIT` and the per-thread
//! write protection is toggled with `pthread_jit_write_protect_np` only during
//! the brief relocation window. On Linux (and other Unix targets), mappings
//! are created read/write and sealed exactly once with
//! `mprotect(PROT_READ | PROT_EXEC)`; `PROT_WRITE | PROT_EXEC` is never mapped.

#![allow(unsafe_code)]

use std::ffi::c_void;
use std::fmt;
use std::io;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use crate::error::CompileError;
use crate::vm_ctx::ScriptVmCtx;

use super::exec::invoke_main;

/// Minimum configurable slab size (64 KiB).
pub const MIN_CODESLAB_BYTES: usize = 64 * 1024;
/// Default slab size (128 KiB).
pub const DEFAULT_CODESLAB_BYTES: usize = 128 * 1024;
/// Maximum standard configurable slab size (256 KiB).
pub const MAX_CODESLAB_BYTES: usize = 256 * 1024;
/// Default global executable memory ceiling (256 MiB).
pub const DEFAULT_MAX_CODESLAB_BYTES: usize = 256 * 1024 * 1024;
/// Default dead-byte fraction that triggers relocation-safe compaction.
pub const DEFAULT_COMPACTION_THRESHOLD: f64 = 0.50;

static GLOBAL_LIVE_CODESLAB_BYTES: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_LIVE_CODESLAB_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Returns total bytes currently mapped across all live [`CodeSlab`]s in this
/// process. Decremented by [`CodeSlab`]'s `Drop` after `munmap`.
#[must_use]
pub fn global_live_codeslab_bytes() -> usize {
    GLOBAL_LIVE_CODESLAB_BYTES.load(Ordering::Acquire)
}

/// Returns the number of currently mapped [`CodeSlab`]s in this process.
#[must_use]
pub fn global_live_codeslab_count() -> usize {
    GLOBAL_LIVE_CODESLAB_COUNT.load(Ordering::Acquire)
}

/// Returns the host system page size.
#[must_use]
pub fn page_size() -> usize {
    static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        #[cfg(unix)]
        {
            // SAFETY: `sysconf` is a thread-safe libc query with no pointers.
            let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if size > 0 { size as usize } else { 4096 }
        }
        #[cfg(not(unix))]
        {
            4096
        }
    })
}

/// Rounds `len` up to a nonzero multiple of the system page size.
#[must_use]
pub fn align_to_page(len: usize) -> Option<usize> {
    let page = page_size();
    if len == 0 {
        return Some(page);
    }
    len.checked_add(page - 1)
        .map(|rounded| rounded & !(page - 1))
}

/// Errors produced by the Tier-1 sealed `CodeSlab` pipeline.
#[derive(Debug)]
pub enum CodeSlabError {
    /// Script parsing, type checking, or CLIF lowering failed.
    Compile(CompileError),
    /// `cranelift-object` failed to emit the object image.
    Object(String),
    /// The emitted object is malformed or contains an unsupported construct.
    InvalidObject(String),
    /// A relocation kind/encoding emitted by the object backend is not
    /// supported by the in-process linker.
    UnsupportedRelocation(String),
    /// `mmap`, `mprotect`, or lock acquisition failed.
    Memory(String),
    /// Mapping another slab would exceed the configured global ceiling.
    CeilingExceeded {
        /// Bytes needed for the new slab mapping.
        required: usize,
        /// Configured global executable-byte ceiling.
        max_bytes: usize,
    },
    /// The CLIF module contains no functions.
    EmptyModule,
}

impl fmt::Display for CodeSlabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compile(err) => write!(f, "{err}"),
            Self::Object(message) => write!(f, "object emission failed: {message}"),
            Self::InvalidObject(message) => write!(f, "invalid JIT object: {message}"),
            Self::UnsupportedRelocation(message) => {
                write!(f, "unsupported JIT relocation: {message}")
            }
            Self::Memory(message) => write!(f, "code slab memory error: {message}"),
            Self::CeilingExceeded {
                required,
                max_bytes,
            } => write!(
                f,
                "code slab ceiling exceeded: need {required} bytes with a {max_bytes}-byte ceiling"
            ),
            Self::EmptyModule => write!(f, "CLIF module has no functions"),
        }
    }
}

impl std::error::Error for CodeSlabError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Compile(err) => Some(err),
            _ => None,
        }
    }
}

impl From<CompileError> for CodeSlabError {
    fn from(err: CompileError) -> Self {
        Self::Compile(err)
    }
}

impl From<io::Error> for CodeSlabError {
    fn from(err: io::Error) -> Self {
        Self::Memory(err.to_string())
    }
}

/// Convenience result alias for the sealed `CodeSlab` pipeline.
pub type CodeSlabResult<T> = Result<T, CodeSlabError>;

/// Manager-scoped executable mapping telemetry shared with each [`CodeSlab`].
#[derive(Debug, Default)]
pub(crate) struct SlabAccounting {
    pub(crate) mapped_bytes: AtomicUsize,
    pub(crate) active_slabs: AtomicUsize,
    pub(crate) slabs_unmapped: AtomicU64,
}

/// A page-aligned executable memory slab that is sealed read+execute whenever
/// it is not the target of an in-progress write window.
pub struct CodeSlab {
    ptr: *mut u8,
    len: usize,
    sealed: AtomicBool,
    access: RwLock<()>,
    accounting: Option<Arc<SlabAccounting>>,
}

// SAFETY: `CodeSlab` owns an anonymous mapping that is sealed RX outside the
// `access` write window; all writes and reads are synchronized by `access`.
unsafe impl Send for CodeSlab {}

// SAFETY: Multiple threads may hold `Arc<CodeSlab>` and execute sealed code
// concurrently; `access: RwLock<()>` serializes writes against execution.
unsafe impl Sync for CodeSlab {}

impl fmt::Debug for CodeSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodeSlab")
            .field("base", &format_args!("{:#x}", self.ptr as usize))
            .field("len", &self.len)
            .field("sealed", &self.is_sealed())
            .finish_non_exhaustive()
    }
}

impl CodeSlab {
    /// Maps and seals a new anonymous slab of at least `len` bytes rounded up
    /// to the system page size.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `mmap` or sealing fails.
    pub fn map(len: usize) -> io::Result<Arc<Self>> {
        Self::map_with_accounting(len, None)
    }

    pub(crate) fn map_with_accounting(
        len: usize,
        accounting: Option<Arc<SlabAccounting>>,
    ) -> io::Result<Arc<Self>> {
        let len = align_to_page(len).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "code slab size overflows usize alignment",
            )
        })?;
        let raw = map_raw(len)?;
        let ptr = raw.cast::<u8>();
        if let Err(err) = seal_raw(ptr, len) {
            // SAFETY: `raw` is the freshly mapped region from `map_raw` and has
            // not escaped; unmapping it releases the partial allocation.
            let _ = unsafe { libc::munmap(raw, len) };
            return Err(err);
        }
        GLOBAL_LIVE_CODESLAB_BYTES.fetch_add(len, Ordering::AcqRel);
        GLOBAL_LIVE_CODESLAB_COUNT.fetch_add(1, Ordering::AcqRel);
        if let Some(accounting) = &accounting {
            accounting.mapped_bytes.fetch_add(len, Ordering::AcqRel);
            accounting.active_slabs.fetch_add(1, Ordering::AcqRel);
        }
        Ok(Arc::new(Self {
            ptr,
            len,
            sealed: AtomicBool::new(true),
            access: RwLock::new(()),
            accounting,
        }))
    }

    /// Returns the mapped byte length of this slab.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the mapped byte length is zero (never true for
    /// mapped slabs).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the base address of the mapping.
    #[must_use]
    pub fn base_address(&self) -> usize {
        self.ptr as usize
    }

    /// Returns `true` when the slab is currently sealed executable.
    #[must_use]
    pub fn is_sealed(&self) -> bool {
        self.sealed.load(Ordering::Acquire)
    }

    /// Runs `write` against a temporarily writable window `[offset, offset+len)`
    /// of the slab and reseals the mapping before returning (or unwinding).
    pub(crate) fn with_writable_region<T>(
        &self,
        offset: usize,
        len: usize,
        write: impl FnOnce(&mut [u8], usize) -> CodeSlabResult<T>,
    ) -> CodeSlabResult<T> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| CodeSlabError::Memory("code slab window overflow".to_owned()))?;
        if end > self.len {
            return Err(CodeSlabError::Memory(format!(
                "code slab window {offset}..{end} exceeds slab length {}",
                self.len
            )));
        }
        let _guard = self
            .access
            .write()
            .map_err(|_| CodeSlabError::Memory("code slab lock poisoned".to_owned()))?;
        self.unseal_mapping()?;
        let mut reseal = ResealOnDrop {
            slab: self,
            armed: true,
        };
        let base = self.base_address() + offset;
        // SAFETY: `offset..offset+len` is bounds-checked above and `self.ptr`
        // points to the live slab mapping.
        let region = unsafe { self.ptr.add(offset) };
        // SAFETY: the exclusive `access` write guard excludes concurrent
        // execution of this slab and the mapping is unsealed writable for the
        // lifetime of `slice`.
        let slice = unsafe { std::slice::from_raw_parts_mut(region, len) };
        let result = write(slice, base);
        match self.seal_mapping() {
            Ok(()) => {
                reseal.armed = false;
                result
            }
            Err(err) => Err(CodeSlabError::Memory(err.to_string())),
        }
    }

    pub(crate) fn execute_at(&self, entry_offset: usize, ctx: *mut ScriptVmCtx) -> i32 {
        let _guard = self
            .access
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = self.base_address() + entry_offset;
        invoke_main(entry as *const u8, ctx)
    }

    fn unseal_mapping(&self) -> io::Result<()> {
        unseal_raw(self.ptr, self.len)?;
        self.sealed.store(false, Ordering::Release);
        Ok(())
    }

    fn seal_mapping(&self) -> io::Result<()> {
        seal_raw(self.ptr, self.len)?;
        self.sealed.store(true, Ordering::Release);
        Ok(())
    }
}

struct ResealOnDrop<'a> {
    slab: &'a CodeSlab,
    armed: bool,
}

impl Drop for ResealOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.slab.seal_mapping();
        }
    }
}

impl Drop for CodeSlab {
    fn drop(&mut self) {
        if self.ptr.is_null() || self.len == 0 {
            return;
        }
        // SAFETY: `ptr`/`len` are the exact base and length returned by `mmap`
        // in `map_with_accounting`; no handle to the mapping remains because
        // this runs when the last `Arc<CodeSlab>` drops.
        let _ = unsafe { libc::munmap(self.ptr.cast::<c_void>(), self.len) };
        GLOBAL_LIVE_CODESLAB_BYTES.fetch_sub(self.len, Ordering::AcqRel);
        GLOBAL_LIVE_CODESLAB_COUNT.fetch_sub(1, Ordering::AcqRel);
        if let Some(accounting) = &self.accounting {
            accounting
                .mapped_bytes
                .fetch_sub(self.len, Ordering::AcqRel);
            accounting.active_slabs.fetch_sub(1, Ordering::AcqRel);
            accounting.slabs_unmapped.fetch_add(1, Ordering::AcqRel);
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe extern "C" {
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn map_raw(len: usize) -> io::Result<*mut c_void> {
    // SAFETY: anonymous private MAP_JIT mapping; Apple Silicon enforces W^X
    // per-thread through `pthread_jit_write_protect_np`, which starts sealed.
    let raw = unsafe {
        libc::mmap(
            ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        Err(io::Error::last_os_error())
    } else {
        Ok(raw)
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn seal_raw(ptr: *mut u8, len: usize) -> io::Result<()> {
    // SAFETY: `pthread_jit_write_protect_np` is a libSystem function with no
    // pointer arguments; `1` re-enables per-thread JIT write protection.
    unsafe { libc::pthread_jit_write_protect_np(1) };
    // SAFETY: `sys_icache_invalidate` is a libSystem function; `ptr..ptr+len`
    // is this slab's live mapping.
    unsafe { sys_icache_invalidate(ptr.cast::<c_void>(), len) };
    Ok(())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn unseal_raw(_ptr: *mut u8, _len: usize) -> io::Result<()> {
    // SAFETY: `pthread_jit_write_protect_np` is a libSystem function with no
    // pointer arguments; `0` temporarily allows writes on this thread only.
    unsafe { libc::pthread_jit_write_protect_np(0) };
    Ok(())
}

#[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
fn map_raw(len: usize) -> io::Result<*mut c_void> {
    // SAFETY: anonymous private mapping created without PROT_EXEC; it is
    // sealed read+execute by `seal_raw` after the initial write window.
    let raw = unsafe {
        libc::mmap(
            ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        Err(io::Error::last_os_error())
    } else {
        Ok(raw)
    }
}

#[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
fn seal_raw(ptr: *mut u8, len: usize) -> io::Result<()> {
    // SAFETY: `ptr..ptr+len` is this slab's page-aligned mapping; switching it
    // to read+execute never grants simultaneous write+execute permissions.
    let rc =
        unsafe { libc::mprotect(ptr.cast::<c_void>(), len, libc::PROT_READ | libc::PROT_EXEC) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    flush_icache(ptr, len);
    Ok(())
}

#[cfg(all(unix, not(all(target_os = "macos", target_arch = "aarch64"))))]
fn unseal_raw(ptr: *mut u8, len: usize) -> io::Result<()> {
    // SAFETY: callers hold the exclusive `access` write guard, so no thread is
    // executing this slab while it is temporarily mapped read+write only.
    let rc = unsafe {
        libc::mprotect(
            ptr.cast::<c_void>(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn flush_icache(ptr: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    let start = ptr as usize as u64;
    let end = start.saturating_add(len as u64);
    let mut ctr: u64;
    // SAFETY: reading `ctr_el0` is permitted in EL0 on Linux aarch64 and has
    // no memory side effects.
    unsafe {
        std::arch::asm!(
            "mrs {}, ctr_el0",
            out(reg) ctr,
            options(nomem, nostack, preserves_flags)
        );
    }
    let idc = ctr & (1 << 28) != 0;
    let dic = ctr & (1 << 29) != 0;
    let dmin = 4u64 << ((ctr >> 16) & 15);
    let imin = 4u64 << (ctr & 15);
    if !idc {
        let mut addr = start - start % dmin;
        while addr < end {
            // SAFETY: `dc cvau` cleans the data cache line for an address
            // inside this live slab mapping.
            unsafe {
                std::arch::asm!(
                    "dc cvau, {}",
                    in(reg) addr,
                    options(nostack, preserves_flags)
                );
            }
            addr += dmin;
        }
    }
    // SAFETY: `dsb ish` is a barrier with no memory operands.
    unsafe {
        std::arch::asm!("dsb ish", options(nostack, preserves_flags));
    }
    if !dic {
        let mut addr = start - start % imin;
        while addr < end {
            // SAFETY: `ic ivau` invalidates the instruction cache line for an
            // address inside this live slab mapping.
            unsafe {
                std::arch::asm!(
                    "ic ivau, {}",
                    in(reg) addr,
                    options(nostack, preserves_flags)
                );
            }
            addr += imin;
        }
        // SAFETY: `dsb ish` is a barrier with no memory operands.
        unsafe {
            std::arch::asm!("dsb ish", options(nostack, preserves_flags));
        }
    }
    // SAFETY: `isb` is a barrier with no memory operands.
    unsafe {
        std::arch::asm!("isb", options(nostack, preserves_flags));
    }
}

#[cfg(all(
    not(all(target_arch = "aarch64", target_os = "linux")),
    not(all(target_os = "macos", target_arch = "aarch64"))
))]
const fn flush_icache(_ptr: *mut u8, _len: usize) {}

#[cfg(not(unix))]
fn map_raw(_len: usize) -> io::Result<*mut c_void> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "CodeSlab is only supported on Unix targets",
    ))
}

#[cfg(not(unix))]
fn seal_raw(_ptr: *mut u8, _len: usize) -> io::Result<()> {
    Ok(())
}

#[cfg(not(unix))]
fn unseal_raw(_ptr: *mut u8, _len: usize) -> io::Result<()> {
    Ok(())
}
