#![allow(unsafe_code)]

//! 4KB-aligned owned DMA/I/O buffers and a lock-free 5-class slab pool.
//!
//! [`AlignedBuf`] guarantees `4096`-byte alignment required for `O_DIRECT`, macOS `F_NOCACHE`,
//! and 4KB sector-aligned WAL frames. All `0..cap()` bytes are zero-initialized on allocation,
//! and safe slice/deref accessors only expose `0..len()` unless full-buffer views are explicitly
//! requested.

use std::alloc::Layout;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crossbeam_queue::ArrayQueue;
use quorix_common::{QuorixError, QuorixResult};

/// Sector/page alignment in bytes (`4096`) required for `O_DIRECT`, `F_NOCACHE`, and WAL frames.
pub const PAGE_SIZE: usize = 4096;

/// Lock-free pool size classes: `4 KiB`, `16 KiB`, `64 KiB`, `256 KiB`, and `1 MiB`.
pub const SIZE_CLASSES: [usize; 5] = [4 * 1024, 16 * 1024, 64 * 1024, 256 * 1024, 1024 * 1024];

/// Default per-class queue capacity for [`AlignedBufPool::new`].
pub const DEFAULT_PER_CLASS_CAPACITY: usize = 128;

const MAX_ALLOC_BYTES: usize = (isize::MAX as usize) - (PAGE_SIZE - 1);

#[derive(Debug)]
struct RawAlignedBlock {
    ptr: NonNull<u8>,
    cap: usize,
}

// SAFETY: `RawAlignedBlock` owns a unique heap allocation obtained from the global
// allocator. While stored inside `ArrayQueue`, no thread reads or writes its memory until
// a single consumer pops it and transfers exclusive ownership into an `AlignedBuf`.
unsafe impl Send for RawAlignedBlock {}

/// Point-in-time snapshot of [`AlignedBufPool`] allocation, reuse, and live-buffer counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    /// Total buffers freshly allocated from the global allocator.
    pub allocated: u64,
    /// Total buffers reused from a size-class queue.
    pub recycled: u64,
    /// Total buffers returned to a size-class queue on drop.
    pub returned: u64,
    /// Total buffers deallocated back to the global allocator.
    pub deallocated: u64,
    /// Number of buffers currently checked out by callers.
    pub checked_out: usize,
    /// Number of buffers currently cached across all size-class queues.
    pub pooled: usize,
}

/// Lock-free `4096`-byte aligned buffer pool partitioned into 5 power-of-4 size classes.
pub struct AlignedBufPool {
    queues: [Option<ArrayQueue<RawAlignedBlock>>; 5],
    per_class_capacity: usize,
    allocated: AtomicU64,
    recycled: AtomicU64,
    returned: AtomicU64,
    deallocated: AtomicU64,
    checked_out: AtomicUsize,
}

impl fmt::Debug for AlignedBufPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBufPool")
            .field("per_class_capacity", &self.per_class_capacity)
            .field("stats", &self.stats())
            .finish()
    }
}

impl AlignedBufPool {
    /// Creates a pool using [`DEFAULT_PER_CLASS_CAPACITY`] cached slots per size class.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Self::with_capacity(DEFAULT_PER_CLASS_CAPACITY)
    }

    /// Creates a pool caching up to `per_class_capacity` buffers per size class.
    ///
    /// Passing `0` disables caching while preserving allocation and leak accounting.
    #[must_use]
    pub fn with_capacity(per_class_capacity: usize) -> Arc<Self> {
        let make_queue = || {
            if per_class_capacity == 0 {
                None
            } else {
                Some(ArrayQueue::new(per_class_capacity))
            }
        };

        Arc::new(Self {
            queues: [
                make_queue(),
                make_queue(),
                make_queue(),
                make_queue(),
                make_queue(),
            ],
            per_class_capacity,
            allocated: AtomicU64::new(0),
            recycled: AtomicU64::new(0),
            returned: AtomicU64::new(0),
            deallocated: AtomicU64::new(0),
            checked_out: AtomicUsize::new(0),
        })
    }

    /// Acquires a 4KB-aligned buffer with `cap() >= min_cap.max(PAGE_SIZE)` and `len() == 0`.
    #[must_use]
    pub fn acquire(self: &Arc<Self>, min_cap: usize) -> AlignedBuf {
        let (class_idx, cap) = resolve_capacity(min_cap);

        if let Some(idx) = class_idx
            && let Some(queue) = &self.queues[idx]
            && let Some(block) = queue.pop()
        {
            debug_assert_eq!(block.cap, cap);
            self.recycled.fetch_add(1, Ordering::Relaxed);
            self.checked_out.fetch_add(1, Ordering::Relaxed);
            return AlignedBuf {
                ptr: block.ptr,
                len: 0,
                cap: block.cap,
                pool: Some(Arc::clone(self)),
            };
        }

        let ptr = alloc_aligned(cap);
        self.allocated.fetch_add(1, Ordering::Relaxed);
        self.checked_out.fetch_add(1, Ordering::Relaxed);
        AlignedBuf {
            ptr,
            len: 0,
            cap,
            pool: Some(Arc::clone(self)),
        }
    }

    /// Returns a point-in-time snapshot of pool counters.
    #[must_use]
    pub fn stats(&self) -> PoolStats {
        let pooled: usize = self.queues.iter().flatten().map(ArrayQueue::len).sum();
        PoolStats {
            allocated: self.allocated.load(Ordering::Relaxed),
            recycled: self.recycled.load(Ordering::Relaxed),
            returned: self.returned.load(Ordering::Relaxed),
            deallocated: self.deallocated.load(Ordering::Relaxed),
            checked_out: self.checked_out.load(Ordering::Relaxed),
            pooled,
        }
    }

    /// Returns the configured maximum cached buffer count per size class.
    #[must_use]
    pub fn per_class_capacity(&self) -> usize {
        self.per_class_capacity
    }

    /// Drains and deallocates all cached buffers currently held in the pool queues.
    pub fn clear(&self) {
        for queue in self.queues.iter().flatten() {
            while let Some(block) = queue.pop() {
                dealloc_aligned(block.ptr, block.cap);
                self.deallocated.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn return_or_dealloc(&self, ptr: NonNull<u8>, cap: usize) {
        self.checked_out.fetch_sub(1, Ordering::Relaxed);

        if let Some(idx) = exact_class_index(cap)
            && let Some(queue) = &self.queues[idx]
        {
            let block = RawAlignedBlock { ptr, cap };
            match queue.push(block) {
                Ok(()) => {
                    self.returned.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(rejected) => {
                    dealloc_aligned(rejected.ptr, rejected.cap);
                    self.deallocated.fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
        }

        dealloc_aligned(ptr, cap);
        self.deallocated.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for AlignedBufPool {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Owned `4096`-byte aligned buffer for direct I/O, `io_uring`, and WAL operations.
///
/// All `0..cap()` bytes are initialized on allocation (`alloc_zeroed`) and maintained across
/// mutations, while [`Self::as_slice`], [`Self::as_mut_slice`], [`Deref`], and [`DerefMut`]
/// only expose `0..len()` so unused tail bytes never leak to readers.
pub struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    cap: usize,
    pool: Option<Arc<AlignedBufPool>>,
}

// SAFETY: `AlignedBuf` holds exclusive ownership of its heap allocation (never aliased
// across instances) and `Option<Arc<AlignedBufPool>>` is `Send + Sync`.
unsafe impl Send for AlignedBuf {}

// SAFETY: Shared references `&AlignedBuf` expose only immutable slices over `0..len`
// or `0..cap` with no interior mutability, and `ptr` is never mutated through `&self`.
unsafe impl Sync for AlignedBuf {}

impl fmt::Debug for AlignedBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBuf")
            .field("ptr", &self.ptr)
            .field("len", &self.len)
            .field("cap", &self.cap)
            .field("pooled", &self.pool.is_some())
            .finish()
    }
}

impl AlignedBuf {
    /// Allocates a standalone (unpooled) 4KB-aligned zeroed buffer with capacity rounded
    /// up to a multiple of [`PAGE_SIZE`] (minimum [`PAGE_SIZE`] bytes).
    ///
    /// # Panics
    /// Panics if the rounded allocation size exceeds [`isize::MAX`].
    #[must_use]
    pub fn new_unpooled(min_cap: usize) -> Self {
        let needed = min_cap.max(PAGE_SIZE);
        assert!(
            needed <= MAX_ALLOC_BYTES,
            "requested buffer size ({needed}) exceeds maximum alignable size ({MAX_ALLOC_BYTES})"
        );
        let cap = needed.next_multiple_of(PAGE_SIZE);
        let ptr = alloc_aligned(cap);
        Self {
            ptr,
            len: 0,
            cap,
            pool: None,
        }
    }

    /// Returns the valid byte count (`0..=self.cap()`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when `self.len() == 0`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the allocated capacity in bytes (always a positive multiple of [`PAGE_SIZE`]).
    #[must_use]
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Alias for [`Self::cap`] returning the allocated capacity in bytes.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns the raw immutable base pointer to the 4KB-aligned allocation.
    #[must_use]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Returns the raw mutable base pointer to the 4KB-aligned allocation.
    #[must_use]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Returns an immutable slice over the valid `0..len()` prefix.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        let len = self.len;
        // SAFETY: `self.ptr` points to a uniquely owned `self.cap`-byte allocation
        // initialized via `alloc_zeroed`, and `len <= self.cap` is always maintained.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }

    /// Returns a mutable slice over the valid `0..len()` prefix.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = self.len;
        // SAFETY: `&mut self` grants exclusive access to the initialized `self.cap`-byte
        // allocation at `self.ptr`, and `len <= self.cap` is always maintained.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
    }

    /// Returns an immutable slice over the entire `0..cap()` allocation.
    #[must_use]
    pub fn as_full_slice(&self) -> &[u8] {
        let cap = self.cap;
        // SAFETY: `self.ptr` points to a uniquely owned `self.cap`-byte allocation whose
        // bytes are always initialized (zeroed on allocation and never uninitialized).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), cap) }
    }

    /// Returns a mutable slice over the entire `0..cap()` allocation.
    #[must_use]
    pub fn as_full_mut_slice(&mut self) -> &mut [u8] {
        let cap = self.cap;
        // SAFETY: `&mut self` grants exclusive access to the full `self.cap`-byte
        // allocation, all bytes of which were zero-initialized on allocation and kept
        // initialized across all mutations.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), cap) }
    }

    /// Returns a mutable slice over the unused `len()..cap()` tail for staging writes.
    #[must_use]
    pub fn spare_capacity_mut(&mut self) -> &mut [u8] {
        let len = self.len;
        &mut self.as_full_mut_slice()[len..]
    }

    /// Sets `len` to `new_len` after DMA/direct-I/O writes into [`Self::as_full_mut_slice`].
    ///
    /// # Panics
    /// Panics if `new_len > self.cap()`.
    pub fn set_len(&mut self, new_len: usize) {
        assert!(
            new_len <= self.cap,
            "new_len ({new_len}) exceeds AlignedBuf capacity ({})",
            self.cap
        );
        self.len = new_len;
    }

    /// Resets `len` to `0` without deallocating or returning the buffer to its pool.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Resizes `len` to `new_len`, filling newly exposed bytes with `value` when growing.
    ///
    /// # Panics
    /// Panics if `new_len > self.cap()`.
    pub fn resize(&mut self, new_len: usize, value: u8) {
        assert!(
            new_len <= self.cap,
            "resize ({new_len}) exceeds AlignedBuf capacity ({})",
            self.cap
        );
        if new_len > self.len {
            let start = self.len;
            self.as_full_mut_slice()[start..new_len].fill(value);
        }
        self.len = new_len;
    }

    /// Overwrites bytes `0..data.len()` from `data` and updates `len = data.len()`.
    ///
    /// Returns [`QuorixError::IllegalArgument`] without mutating the buffer if
    /// `data.len() > self.cap()`.
    pub fn write_from_slice(&mut self, data: &[u8]) -> QuorixResult<()> {
        if data.len() > self.cap {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "write_from_slice ({} bytes) exceeds AlignedBuf capacity ({})",
                    data.len(),
                    self.cap
                ),
            });
        }
        self.as_full_mut_slice()[..data.len()].copy_from_slice(data);
        self.len = data.len();
        Ok(())
    }

    /// Overwrites bytes `0..data.len()` from `data` and sets `len = data.len()`.
    ///
    /// # Panics
    /// Panics if `data.len() > self.cap()`.
    pub fn copy_from_slice(&mut self, data: &[u8]) {
        assert!(
            data.len() <= self.cap,
            "copy_from_slice ({} bytes) exceeds AlignedBuf capacity ({})",
            data.len(),
            self.cap
        );
        self.as_full_mut_slice()[..data.len()].copy_from_slice(data);
        self.len = data.len();
    }

    /// Appends `data` to the valid `0..len()` prefix.
    ///
    /// # Panics
    /// Panics if `self.len() + data.len() > self.cap()`.
    pub fn extend_from_slice(&mut self, data: &[u8]) {
        let end = self
            .len
            .checked_add(data.len())
            .expect("AlignedBuf length overflow");
        assert!(
            end <= self.cap,
            "extend_from_slice ({end} bytes) exceeds AlignedBuf capacity ({})",
            self.cap
        );
        let start = self.len;
        self.as_full_mut_slice()[start..end].copy_from_slice(data);
        self.len = end;
    }

    /// Zeroes unused tail bytes in `len()..cap()` so sector-aligned writes never emit stale data.
    pub fn zero_tail(&mut self) {
        let len = self.len;
        self.as_full_mut_slice()[len..].fill(0);
    }

    /// Zeroes all `0..cap()` bytes and resets `len` to `0`.
    pub fn zero_all(&mut self) {
        self.as_full_mut_slice().fill(0);
        self.len = 0;
    }

    /// Pads `len` up to the next multiple of `block_align` with zero bytes.
    ///
    /// # Panics
    /// Panics if `block_align == 0` or the padded length exceeds `self.cap()`.
    pub fn pad_to_block(&mut self, block_align: usize) {
        assert!(block_align > 0, "block_align must be positive");
        let aligned_len = self.len.next_multiple_of(block_align);
        assert!(
            aligned_len <= self.cap,
            "padded len ({aligned_len}) exceeds AlignedBuf capacity ({})",
            self.cap
        );
        if aligned_len > self.len {
            let start = self.len;
            self.as_full_mut_slice()[start..aligned_len].fill(0);
            self.len = aligned_len;
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl DerefMut for AlignedBuf {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_slice()
    }
}

impl AsRef<[u8]> for AlignedBuf {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsMut<[u8]> for AlignedBuf {
    fn as_mut(&mut self) -> &mut [u8] {
        self.as_mut_slice()
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        self.len = 0;
        if let Some(pool) = self.pool.take() {
            pool.return_or_dealloc(self.ptr, self.cap);
        } else {
            dealloc_aligned(self.ptr, self.cap);
        }
    }
}

fn exact_class_index(cap: usize) -> Option<usize> {
    SIZE_CLASSES.iter().position(|&c| c == cap)
}

fn resolve_capacity(min_cap: usize) -> (Option<usize>, usize) {
    let needed = min_cap.max(PAGE_SIZE);
    for (idx, &class_cap) in SIZE_CLASSES.iter().enumerate() {
        if needed <= class_cap {
            return (Some(idx), class_cap);
        }
    }
    assert!(
        needed <= MAX_ALLOC_BYTES,
        "requested buffer size ({needed}) exceeds maximum alignable size ({MAX_ALLOC_BYTES})"
    );
    (None, needed.next_multiple_of(PAGE_SIZE))
}

fn alloc_aligned(cap: usize) -> NonNull<u8> {
    assert!(
        cap >= PAGE_SIZE && cap.is_multiple_of(PAGE_SIZE),
        "AlignedBuf capacity ({cap}) must be a positive multiple of {PAGE_SIZE}"
    );
    let layout = Layout::from_size_align(cap, PAGE_SIZE).expect("valid 4KB-aligned layout");
    // SAFETY: `cap >= PAGE_SIZE` (non-zero), `PAGE_SIZE` is a power of two, and
    // `Layout::from_size_align` validated the layout bounds.
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    NonNull::new(raw).unwrap_or_else(|| std::alloc::handle_alloc_error(layout))
}

fn dealloc_aligned(ptr: NonNull<u8>, cap: usize) {
    let layout = Layout::from_size_align(cap, PAGE_SIZE).expect("valid 4KB-aligned layout");
    // SAFETY: `ptr` was allocated with the global allocator using `alloc_zeroed` and the
    // exact same `Layout::from_size_align(cap, PAGE_SIZE)`, and is freed exactly once here.
    unsafe { std::alloc::dealloc(ptr.as_ptr(), layout) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alignment_and_all_size_classes_plus_custom_multipage() {
        let pool = AlignedBufPool::with_capacity(4);
        assert_eq!(pool.per_class_capacity(), 4);

        let requests = [
            (0, 4 * 1024),
            (1, 4 * 1024),
            (4096, 4 * 1024),
            (4097, 16 * 1024),
            (16 * 1024, 16 * 1024),
            (16 * 1024 + 1, 64 * 1024),
            (64 * 1024, 64 * 1024),
            (64 * 1024 + 1, 256 * 1024),
            (256 * 1024, 256 * 1024),
            (256 * 1024 + 1, 1024 * 1024),
            (1024 * 1024, 1024 * 1024),
            (1024 * 1024 + 1, 1024 * 1024 + PAGE_SIZE),
            (2 * 1024 * 1024, 2 * 1024 * 1024),
        ];

        for (req, expected_cap) in requests {
            let mut buf = pool.acquire(req);
            assert_eq!(buf.cap(), expected_cap);
            assert_eq!(buf.capacity(), expected_cap);
            assert_eq!(buf.len(), 0);
            assert!(buf.is_empty());
            assert!(buf.as_ptr().addr().is_multiple_of(PAGE_SIZE));
            assert_eq!(buf.as_mut_ptr(), buf.as_ptr().cast_mut());
            assert!(buf.as_slice().is_empty());
            assert_eq!(buf.as_full_slice().len(), expected_cap);
        }

        let stats = pool.stats();
        assert_eq!(stats.checked_out, 0);
        // 5 pooled size classes each allocate 1 and recycle on repeats (6 recycles across 11 pooled requests),
        // plus 2 custom multi-page allocations (> 1 MiB) that are never pooled -> 7 allocated, 6 recycled.
        assert_eq!(stats.allocated, 7);
        assert_eq!(stats.recycled, 6);
        assert_eq!(stats.deallocated, 2);
        assert_eq!(stats.pooled, 5);
        assert_eq!(stats.allocated, stats.deallocated + stats.pooled as u64);

        pool.clear();
        let after = pool.stats();
        assert_eq!(after.pooled, 0);
        assert_eq!(after.allocated, after.deallocated);
    }

    #[test]
    fn write_copy_resize_set_len_clear_and_zero_tail() {
        let mut buf = AlignedBuf::new_unpooled(PAGE_SIZE);
        assert_eq!(buf.cap(), PAGE_SIZE);
        assert!(buf.as_ptr().addr().is_multiple_of(PAGE_SIZE));

        buf.write_from_slice(b"quorix-wal").expect("fits in page");
        assert_eq!(buf.as_slice(), b"quorix-wal");
        assert_eq!(&*buf, b"quorix-wal");
        assert_eq!(buf.as_ref(), b"quorix-wal");

        // Failing `write_from_slice` leaves prior contents and `len` untouched.
        let oversized = vec![0xFFu8; PAGE_SIZE + 1];
        let err = buf
            .write_from_slice(&oversized)
            .expect_err("oversized write must fail");
        assert!(matches!(err, QuorixError::IllegalArgument { .. }));
        assert_eq!(buf.as_slice(), b"quorix-wal");

        // Dirty full buffer tail, then test `copy_from_slice`, `resize`, `set_len`, `zero_tail`, `clear`.
        buf.as_full_mut_slice().fill(0xAA);
        buf.copy_from_slice(b"abc");
        assert_eq!(buf.len(), 3);
        assert_eq!(buf.as_slice(), b"abc");
        // Tail currently has stale 0xAA bytes in full slice, never exposed via `Deref`.
        assert_eq!(buf.as_full_slice()[3], 0xAA);

        buf.zero_tail();
        assert_eq!(buf.as_slice(), b"abc");
        assert!(buf.as_full_slice()[3..].iter().all(|&b| b == 0));

        buf.resize(8, 0x55);
        assert_eq!(&buf[..3], b"abc");
        assert_eq!(&buf[3..8], &[0x55; 5]);

        buf.resize(2, 0x00);
        assert_eq!(buf.as_slice(), b"ab");

        buf.as_full_mut_slice()[2..6].copy_from_slice(b"cdef");
        buf.set_len(6);
        assert_eq!(buf.as_slice(), b"abcdef");

        buf.pad_to_block(16);
        assert_eq!(buf.len(), 16);
        assert_eq!(&buf[..6], b"abcdef");
        assert!(buf[6..16].iter().all(|&b| b == 0));

        buf.as_mut()[0] = b'A';
        assert_eq!(buf[0], b'A');

        buf.clear();
        assert_eq!(buf.len(), 0);
        assert!(buf.is_empty());

        buf.zero_all();
        assert_eq!(buf.len(), 0);
        assert!(buf.as_full_slice().iter().all(|&b| b == 0));
    }

    #[test]
    #[should_panic(expected = "exceeds AlignedBuf capacity")]
    fn resize_past_capacity_panics() {
        let mut buf = AlignedBuf::new_unpooled(PAGE_SIZE);
        buf.resize(PAGE_SIZE + 1, 0);
    }

    #[test]
    #[should_panic(expected = "exceeds AlignedBuf capacity")]
    fn set_len_past_capacity_panics() {
        let mut buf = AlignedBuf::new_unpooled(PAGE_SIZE);
        buf.set_len(PAGE_SIZE + 1);
    }

    #[test]
    #[should_panic(expected = "exceeds AlignedBuf capacity")]
    fn copy_from_slice_past_capacity_panics() {
        let mut buf = AlignedBuf::new_unpooled(PAGE_SIZE);
        let oversized = vec![1u8; PAGE_SIZE + 1];
        buf.copy_from_slice(&oversized);
    }

    #[test]
    fn recycling_resets_len_and_prevents_tail_leakage() {
        let pool = AlignedBufPool::with_capacity(2);
        {
            let mut buf = pool.acquire(PAGE_SIZE);
            buf.extend_from_slice(b"secret-payload");
            assert_eq!(&*buf, b"secret-payload");
            assert_eq!(buf.len(), 14);
        }

        let s1 = pool.stats();
        assert_eq!(s1.allocated, 1);
        assert_eq!(s1.returned, 1);
        assert_eq!(s1.pooled, 1);
        assert_eq!(s1.checked_out, 0);

        {
            let mut buf2 = pool.acquire(PAGE_SIZE);
            assert_eq!(buf2.len(), 0);
            assert!(buf2.is_empty());
            assert!(buf2.as_slice().is_empty());
            buf2.extend_from_slice(b"new");
            buf2.zero_tail();
            assert_eq!(&buf2[..], b"new");
            assert!(buf2.spare_capacity_mut().iter().all(|&b| b == 0));
        }

        let s2 = pool.stats();
        assert_eq!(s2.allocated, 1);
        assert_eq!(s2.recycled, 1);
        assert_eq!(s2.returned, 2);
        assert_eq!(s2.deallocated, 0);
        assert_eq!(s2.pooled, 1);
    }

    #[test]
    fn pool_exhaustion_deallocates_excess_without_leaks() {
        let pool = AlignedBufPool::with_capacity(2);
        let mut held = Vec::with_capacity(8);
        for i in 0..8u8 {
            let mut b = pool.acquire(PAGE_SIZE);
            b.extend_from_slice(&[i; 64]);
            held.push(b);
        }
        assert_eq!(pool.stats().checked_out, 8);
        drop(held);

        let stats = pool.stats();
        assert_eq!(stats.allocated, 8);
        assert_eq!(stats.checked_out, 0);
        assert_eq!(stats.pooled, 2);
        assert_eq!(stats.returned, 2);
        assert_eq!(stats.deallocated, 6);
        assert_eq!(stats.allocated, stats.deallocated + stats.pooled as u64);

        pool.clear();
        assert_eq!(pool.stats().allocated, pool.stats().deallocated);
    }

    #[test]
    fn zero_capacity_pool_works_without_panic() {
        let pool = AlignedBufPool::with_capacity(0);
        {
            let mut b = pool.acquire(PAGE_SIZE);
            b.resize(128, 0xAB);
            assert_eq!(b.len(), 128);
            assert!(b.as_slice().iter().all(|&x| x == 0xAB));
        }
        let stats = pool.stats();
        assert_eq!(stats.allocated, 1);
        assert_eq!(stats.deallocated, 1);
        assert_eq!(stats.recycled, 0);
        assert_eq!(stats.pooled, 0);
        assert_eq!(stats.checked_out, 0);
    }

    #[test]
    fn dropping_pool_before_last_buffer_frees_cleanly() {
        let pool = AlignedBufPool::with_capacity(2);
        let mut buf = pool.acquire(16 * 1024);
        buf.write_from_slice(b"outlives-pool-handle")
            .expect("write fits");
        drop(pool);
        assert_eq!(buf.as_slice(), b"outlives-pool-handle");
        drop(buf);
    }

    #[test]
    fn multithreaded_send_sync_and_drop_no_leaks() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<AlignedBuf>();
        assert_send_sync::<AlignedBufPool>();

        let shared = Arc::new({
            let mut b = AlignedBuf::new_unpooled(PAGE_SIZE);
            b.write_from_slice(b"shared-immutable-read")
                .expect("write fits");
            b
        });
        let reader_handles: Vec<_> = (0..4)
            .map(|_| {
                let s = Arc::clone(&shared);
                std::thread::spawn(move || {
                    assert_eq!(s.as_slice(), b"shared-immutable-read");
                })
            })
            .collect();
        for h in reader_handles {
            h.join().expect("reader thread panicked");
        }
        drop(shared);

        let pool = AlignedBufPool::with_capacity(16);
        let threads = if cfg!(miri) { 4 } else { 8 };
        let iters = if cfg!(miri) { 12 } else { 400 };

        let mut handles = Vec::new();
        for tid in 0..threads {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                let (tx, rx) = std::sync::mpsc::channel::<AlignedBuf>();
                let worker_p = Arc::clone(&p);
                let consumer = std::thread::spawn(move || {
                    let mut count = 0usize;
                    while let Ok(mut buf) = rx.recv() {
                        assert!(!buf.is_empty());
                        buf.as_mut_slice()[0] ^= 0x55;
                        count += 1;
                    }
                    count
                });

                for i in 0..iters {
                    let req = SIZE_CLASSES[(tid + i) % SIZE_CLASSES.len()];
                    let mut buf = worker_p.acquire(req);
                    buf.extend_from_slice(&[(tid as u8).wrapping_add(i as u8); 32]);
                    tx.send(buf).expect("consumer active");
                }
                drop(tx);
                assert_eq!(consumer.join().expect("consumer panicked"), iters);
            }));
        }

        for h in handles {
            h.join().expect("producer panicked");
        }

        let stats = pool.stats();
        assert_eq!(stats.checked_out, 0);
        assert_eq!(stats.allocated, stats.deallocated + stats.pooled as u64);
        pool.clear();
        let after = pool.stats();
        assert_eq!(after.pooled, 0);
        assert_eq!(after.allocated, after.deallocated);
    }
}
