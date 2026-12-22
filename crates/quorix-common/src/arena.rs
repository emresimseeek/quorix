#![allow(unsafe_code)]

//! Bounded 64-byte cache-line-aligned per-query [`bumpalo::Bump`] arena.
//!
//! Every allocation reserves its padded byte delta against [`BreakerKind::Request`] (and therefore
//! [`BreakerKind::Parent`]) inside [`CircuitBreakerRegistry`] **before** allocating from `Bump`,
//! returning HTTP `429 circuit_breaking_exception` on cap breach and releasing all reserved bytes
//! on [`BoundedQueryArena::reset`] or `Drop`.
//!
//! # Audit & Miri Strict Provenance Boundary
//! - `#![allow(unsafe_code)]` is scoped exclusively to this module.
//! - Every `unsafe` block contains at most one unsafe operation and carries a `// SAFETY:` proof.
//! - Allocations request explicit `Layout::from_size_align(byte_len, align)` directly from
//!   `bumpalo::Bump::try_alloc_layout` (never `ptr::align_offset` on align-1 slices).
//! - Zero-length and zero-sized slices use `std::ptr::without_provenance_mut` so Miri
//!   `-Zmiri-strict-provenance` passes cleanly with zero integer-to-pointer casts.

use std::alloc::Layout;
use std::fmt;
use std::mem::{self, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Arc;

use bumpalo::Bump;

use crate::error::{QuorixError, QuorixResult};
use crate::memory::{BreakerKind, CircuitBreakerRegistry, MemoryReservation};

/// Cache-line alignment in bytes (`64`) enforced for SIMD-friendly query arena allocations.
pub const CACHE_LINE_ALIGN: usize = 64;

/// 64-byte cache-line-aligned wrapper for values stored inside query arenas or stack frames.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Aligned64<T>(pub T);

impl<T> Aligned64<T> {
    /// Wraps `value` in a 64-byte-aligned container.
    #[must_use]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    /// Consumes the wrapper and returns the inner value.
    #[must_use]
    pub fn into_inner(self) -> T {
        self.0
    }
}

impl<T> Deref for Aligned64<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for Aligned64<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<T> AsRef<T> for Aligned64<T> {
    fn as_ref(&self) -> &T {
        &self.0
    }
}

impl<T> AsMut<T> for Aligned64<T> {
    fn as_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T> From<T> for Aligned64<T> {
    fn from(value: T) -> Self {
        Self(value)
    }
}

/// Per-query `bumpalo` arena bounded by a [`CircuitBreakerRegistry`] `Request` reservation.
///
/// Accounting invariant: `self.reserved_bytes() >= self.allocated_bytes() as u64` holds at all
/// times, and every non-zero byte allocation grows the breaker reservation *before* calling into
/// `bumpalo::Bump`.
///
/// # Examples
/// ```
/// use std::sync::Arc;
/// use quorix_common::{BoundedQueryArena, BreakerKind, CircuitBreakerRegistry, MemoryBudget, MemoryProfile};
///
/// let budget = MemoryBudget::from_total_bytes(32 * 1024 * 1024, MemoryProfile::Balanced);
/// let registry = Arc::new(CircuitBreakerRegistry::from_budget(&budget));
/// let mut arena = BoundedQueryArena::new(Arc::clone(&registry)).expect("create arena");
///
/// let buf = arena.alloc_aligned64_slice_fill::<f32>(16, 1.5).expect("allocate aligned slice");
/// assert_eq!(buf.as_ptr().addr() % quorix_common::CACHE_LINE_ALIGN, 0);
/// assert_eq!(buf[0], 1.5);
///
/// arena.reset();
/// assert_eq!(arena.allocated_bytes(), 0);
/// assert_eq!(arena.reserved_bytes(), 0);
/// drop(arena);
/// registry.flush_thread_local();
/// assert_eq!(registry.estimated_bytes(BreakerKind::Request), 0);
/// ```
pub struct BoundedQueryArena {
    bump: Bump,
    registry: Arc<CircuitBreakerRegistry>,
    reservation: MemoryReservation,
    allocated_bytes: usize,
}

impl fmt::Debug for BoundedQueryArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoundedQueryArena")
            .field("reserved_bytes", &self.reservation.bytes())
            .field("allocated_bytes", &self.allocated_bytes)
            .field("chunk_allocated_bytes", &self.bump.allocated_bytes())
            .finish()
    }
}

impl BoundedQueryArena {
    /// Creates an empty [`BoundedQueryArena`] billed to [`BreakerKind::Request`].
    pub fn new(registry: Arc<CircuitBreakerRegistry>) -> QuorixResult<Self> {
        let reservation = registry.reserve(BreakerKind::Request, 0)?;
        Ok(Self {
            bump: Bump::new(),
            registry,
            reservation,
            allocated_bytes: 0,
        })
    }

    /// Creates a [`BoundedQueryArena`] pre-reserving and pre-allocating `capacity` bytes.
    ///
    /// Returns HTTP `429 circuit_breaking_exception` if `capacity` exceeds the `Request` or
    /// `Parent` circuit breaker limit.
    pub fn with_capacity(
        registry: Arc<CircuitBreakerRegistry>,
        capacity: usize,
    ) -> QuorixResult<Self> {
        if capacity == 0 {
            return Self::new(registry);
        }

        let capacity_u64 = u64::try_from(capacity).map_err(|_| QuorixError::CircuitBreaking {
            reason: "[request] Data too large, requested query arena capacity overflowed u64"
                .to_owned(),
            bytes_wanted: u64::MAX,
            bytes_limit: registry.limit_bytes(BreakerKind::Request),
            durability: Some(BreakerKind::Request.durability().to_owned()),
        })?;

        let reservation = registry.reserve(BreakerKind::Request, capacity_u64)?;
        let bump = Bump::try_with_capacity(capacity).map_err(|_| QuorixError::Internal {
            reason: format!(
                "failed to allocate initial query arena chunk of {capacity} bytes from host allocator"
            ),
            caused_by: None,
        })?;

        Ok(Self {
            bump,
            registry,
            reservation,
            allocated_bytes: 0,
        })
    }

    /// Returns the total bytes currently reserved in [`BreakerKind::Request`] for this arena.
    #[must_use]
    pub const fn reserved_bytes(&self) -> u64 {
        self.reservation.bytes()
    }

    /// Returns the cumulative padded bytes allocated through this arena since the last reset.
    #[must_use]
    pub const fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    /// Returns the underlying `bumpalo::Bump::allocated_bytes` chunk capacity (excluding metadata).
    #[must_use]
    pub fn chunk_allocated_bytes(&self) -> usize {
        self.bump.allocated_bytes()
    }

    /// Returns a reference to the backing [`CircuitBreakerRegistry`].
    #[must_use]
    pub fn registry(&self) -> &Arc<CircuitBreakerRegistry> {
        &self.registry
    }

    /// Allocates `val` wrapped in [`Aligned64<T>`] after reserving its padded size.
    pub fn alloc_aligned64<T>(&mut self, val: T) -> QuorixResult<&mut Aligned64<T>> {
        let layout = Layout::new::<Aligned64<T>>();
        let charge = layout.pad_to_align().size();
        let (new_allocated, delta) = self.reserve_for_charge(charge)?;

        match self.bump.try_alloc(Aligned64(val)) {
            Ok(slot) => {
                self.allocated_bytes = new_allocated;
                Ok(slot)
            }
            Err(_) => {
                self.reservation.shrink(delta);
                Err(QuorixError::Internal {
                    reason: format!(
                        "query arena failed to allocate {} bytes (align {}) from bumpalo",
                        layout.size(),
                        layout.align()
                    ),
                    caused_by: None,
                })
            }
        }
    }

    /// Allocates a zero-initialized byte slice aligned to [`CACHE_LINE_ALIGN`] (`64` bytes).
    pub fn alloc_aligned64_bytes_zeroed(&mut self, len: usize) -> QuorixResult<&mut [u8]> {
        if len == 0 {
            return Ok(empty_aligned_slice_mut::<u8>(CACHE_LINE_ALIGN, 0));
        }

        let layout = make_aligned_layout(len, CACHE_LINE_ALIGN)?;
        let raw = self.alloc_raw_layout(layout)?;
        let ptr = raw.as_ptr();

        // SAFETY: `raw` is a unique, live, writable allocation from `self.bump` covering at least
        // `len` bytes with alignment `CACHE_LINE_ALIGN`. Writing zeros to `u8` initializes all bytes.
        unsafe {
            ptr::write_bytes(ptr, 0, len);
        }

        // SAFETY: `ptr` is non-null, aligned to `CACHE_LINE_ALIGN` (a multiple of `align_of::<u8>()`),
        // uniquely owned for the returned `&mut self` borrow lifetime, and all `len` bytes were just
        // zero-initialized above. `len <= isize::MAX` is enforced by `Layout::from_size_align`.
        let slice = unsafe { slice::from_raw_parts_mut(ptr, len) };
        Ok(slice)
    }

    /// Allocates a slice of `len` copies of `val`, aligned to `max(align_of::<T>(), 64)`.
    pub fn alloc_aligned64_slice_fill<T: Copy>(
        &mut self,
        len: usize,
        val: T,
    ) -> QuorixResult<&mut [T]> {
        let align = mem::align_of::<T>().max(CACHE_LINE_ALIGN);
        let elem_size = mem::size_of::<T>();

        if len == 0 || elem_size == 0 {
            if len > isize::MAX as usize {
                return Err(QuorixError::IllegalArgument {
                    reason: format!("query arena slice length {len} exceeds isize::MAX"),
                });
            }
            return Ok(empty_aligned_slice_mut::<T>(align, len));
        }

        let byte_len = checked_slice_byte_len(len, elem_size)?;
        let layout = make_aligned_layout(byte_len, align)?;
        let raw = self.alloc_raw_layout(layout)?;
        let uninit_ptr = raw.as_ptr().cast::<MaybeUninit<T>>();

        // SAFETY: `raw` is a unique allocation of at least `len * size_of::<T>()` bytes aligned to
        // `align >= align_of::<T>()`, valid for `len` contiguous `MaybeUninit<T>` elements for
        // the lifetime of `&mut self`. `byte_len <= isize::MAX` is guaranteed by `Layout`.
        let uninit = unsafe { slice::from_raw_parts_mut(uninit_ptr, len) };
        uninit.fill(MaybeUninit::new(val));

        // Derive the initialized pointer from `uninit` to preserve Stacked/Tree Borrows provenance.
        let init_ptr = uninit.as_mut_ptr().cast::<T>();

        // SAFETY: Every element of `uninit[..len]` was just initialized via `MaybeUninit::new(val)`.
        // `init_ptr` inherits unique mutable provenance for the full `len * size_of::<T>()` range
        // and stays aligned to `align >= align_of::<T>()`.
        let slice = unsafe { slice::from_raw_parts_mut(init_ptr, len) };
        Ok(slice)
    }

    /// Allocates a copy of `src` aligned to `max(align_of::<T>(), 64)`.
    pub fn alloc_aligned64_slice_copy<T: Copy>(&mut self, src: &[T]) -> QuorixResult<&mut [T]> {
        let align = mem::align_of::<T>().max(CACHE_LINE_ALIGN);
        let elem_size = mem::size_of::<T>();
        let len = src.len();

        if len == 0 || elem_size == 0 {
            return Ok(empty_aligned_slice_mut::<T>(align, len));
        }

        let byte_len = checked_slice_byte_len(len, elem_size)?;
        let layout = make_aligned_layout(byte_len, align)?;
        let raw = self.alloc_raw_layout(layout)?;
        let dst_ptr = raw.as_ptr().cast::<T>();

        // SAFETY: `src.as_ptr()` is valid for reading `len` initialized `T` elements, `dst_ptr` is
        // valid for writing `len` `T` elements with alignment `align >= align_of::<T>()`, and the
        // fresh arena allocation cannot overlap `src`. `T: Copy` requires no drop glue on overwrite.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, len);
        }

        // SAFETY: All `len` elements at `dst_ptr` were initialized by `copy_nonoverlapping` above,
        // `dst_ptr` is uniquely owned for the lifetime of `&mut self`, aligned to
        // `align >= align_of::<T>()`, and `byte_len <= isize::MAX` is guaranteed by `Layout`.
        let slice = unsafe { slice::from_raw_parts_mut(dst_ptr, len) };
        Ok(slice)
    }

    /// Resets the underlying `bumpalo::Bump`, clears allocation accounting, and releases all
    /// reserved bytes back to [`BreakerKind::Request`] (and [`BreakerKind::Parent`]).
    pub fn reset(&mut self) {
        self.bump.reset();
        self.allocated_bytes = 0;
        let held = self.reservation.bytes();
        self.reservation.shrink(held);
    }

    fn reserve_for_charge(&mut self, charge: usize) -> QuorixResult<(usize, u64)> {
        let new_allocated = self.allocated_bytes.checked_add(charge).ok_or_else(|| {
            QuorixError::CircuitBreaking {
                reason: "[request] Data too large, query arena byte counter overflowed usize"
                    .to_owned(),
                bytes_wanted: u64::MAX,
                bytes_limit: self.registry.limit_bytes(BreakerKind::Request),
                durability: Some(BreakerKind::Request.durability().to_owned()),
            }
        })?;

        let new_allocated_u64 =
            u64::try_from(new_allocated).map_err(|_| QuorixError::CircuitBreaking {
                reason: "[request] Data too large, query arena byte counter overflowed u64"
                    .to_owned(),
                bytes_wanted: u64::MAX,
                bytes_limit: self.registry.limit_bytes(BreakerKind::Request),
                durability: Some(BreakerKind::Request.durability().to_owned()),
            })?;

        let delta = new_allocated_u64.saturating_sub(self.reservation.bytes());
        if delta > 0 {
            self.reservation.grow(delta)?;
        }

        Ok((new_allocated, delta))
    }

    fn alloc_raw_layout(&mut self, layout: Layout) -> QuorixResult<NonNull<u8>> {
        let charge = layout.pad_to_align().size();
        let (new_allocated, delta) = self.reserve_for_charge(charge)?;

        match self.bump.try_alloc_layout(layout) {
            Ok(ptr) => {
                self.allocated_bytes = new_allocated;
                Ok(ptr)
            }
            Err(_) => {
                self.reservation.shrink(delta);
                Err(QuorixError::Internal {
                    reason: format!(
                        "query arena failed to allocate {} bytes (align {}) from bumpalo",
                        layout.size(),
                        layout.align()
                    ),
                    caused_by: None,
                })
            }
        }
    }
}

fn checked_slice_byte_len(len: usize, elem_size: usize) -> QuorixResult<usize> {
    len.checked_mul(elem_size)
        .ok_or_else(|| QuorixError::IllegalArgument {
            reason: format!(
                "query arena slice byte length overflowed usize: len={len}, elem_size={elem_size}"
            ),
        })
}

fn make_aligned_layout(byte_len: usize, align: usize) -> QuorixResult<Layout> {
    Layout::from_size_align(byte_len, align).map_err(|err| QuorixError::IllegalArgument {
        reason: format!("invalid query arena layout (size={byte_len}, align={align}): {err}"),
    })
}

/// Returns a dangling slice of `len` elements aligned to `align` without integer-to-pointer casts.
///
/// Callers must pass `len == 0` OR ensure `size_of::<T>() == 0` and `len <= isize::MAX as usize`.
fn empty_aligned_slice_mut<'a, T>(align: usize, len: usize) -> &'a mut [T] {
    debug_assert!(align.is_power_of_two());
    debug_assert!(align >= mem::align_of::<T>());
    debug_assert!(len == 0 || mem::size_of::<T>() == 0);
    debug_assert!(len <= isize::MAX as usize);

    let ptr = ptr::without_provenance_mut::<T>(align);
    // SAFETY: `align` is a non-zero power of two `>= align_of::<T>()`, so `ptr` is non-null and
    // properly aligned for `T`. Either `len == 0` or `size_of::<T>() == 0`, so the slice spans
    // zero bytes in memory, requires no allocation provenance under Strict Provenance, and
    // `len <= isize::MAX` holds by caller invariant.
    unsafe { slice::from_raw_parts_mut(ptr, len) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::BreakerLimits;

    #[repr(C, align(128))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct OverAligned128 {
        tag: u64,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct ZstMarker;

    fn test_registry(request_limit: u64, parent_limit: u64) -> Arc<CircuitBreakerRegistry> {
        let limits = BreakerLimits {
            parent: parent_limit,
            request: request_limit,
            in_flight_requests: parent_limit,
            fielddata: parent_limit,
            knn: parent_limit,
            script: parent_limit,
        };
        Arc::new(CircuitBreakerRegistry::with_batch_size(limits, 0))
    }

    #[test]
    fn aligned64_wrapper_size_align_and_traits() {
        assert_eq!(mem::align_of::<Aligned64<u8>>(), CACHE_LINE_ALIGN);
        assert_eq!(mem::size_of::<Aligned64<u8>>(), CACHE_LINE_ALIGN);
        assert_eq!(mem::align_of::<Aligned64<[f32; 16]>>(), CACHE_LINE_ALIGN);
        assert_eq!(mem::size_of::<Aligned64<[f32; 16]>>(), CACHE_LINE_ALIGN);

        let mut wrapped = Aligned64::new(7u32);
        assert_eq!(*wrapped, 7);
        assert_eq!(*wrapped.as_ref(), 7);
        *wrapped = 19;
        *wrapped.as_mut() += 3;
        assert_eq!(wrapped.into_inner(), 22);
        assert_eq!(Aligned64::from(42u64).into_inner(), 42);
    }

    #[test]
    fn interleaved_types_and_odd_lengths_stay_64b_aligned() {
        let registry = test_registry(4 * 1024 * 1024, 8 * 1024 * 1024);
        let mut arena = BoundedQueryArena::new(Arc::clone(&registry)).expect("arena");

        for odd_len in [1usize, 3, 7, 13, 63, 65, 129] {
            let bytes = arena
                .alloc_aligned64_bytes_zeroed(odd_len)
                .expect("odd zeroed bytes");
            assert_eq!(bytes.len(), odd_len);
            assert_eq!(bytes.as_ptr().addr() % CACHE_LINE_ALIGN, 0);
            assert!(bytes.iter().all(|&b| b == 0));
            bytes[0] = 0xAB;
            bytes[odd_len - 1] = 0xCD;
        }

        let s_u8 = arena.alloc_aligned64_slice_fill::<u8>(17, 5).expect("u8");
        assert_eq!(s_u8.as_ptr().addr() % CACHE_LINE_ALIGN, 0);
        assert!(s_u8.iter().all(|&v| v == 5));

        let s_u16 = arena
            .alloc_aligned64_slice_fill::<u16>(19, 0x1234)
            .expect("u16");
        assert_eq!(s_u16.as_ptr().addr() % CACHE_LINE_ALIGN, 0);
        assert!(s_u16.iter().all(|&v| v == 0x1234));

        let s_u32 = arena
            .alloc_aligned64_slice_fill::<u32>(33, 99)
            .expect("u32");
        assert_eq!(s_u32.as_ptr().addr() % CACHE_LINE_ALIGN, 0);
        assert!(s_u32.iter().all(|&v| v == 99));

        let src_f32 = [1.25f32, -2.5, 3.75, 4.0, 5.5];
        let s_f32 = arena.alloc_aligned64_slice_copy(&src_f32).expect("f32");
        assert_eq!(s_f32.as_ptr().addr() % CACHE_LINE_ALIGN, 0);
        assert_eq!(s_f32, &src_f32);

        let src_u64 = [10u64, 20, 30, 40, 50, 60, 70];
        let s_u64 = arena.alloc_aligned64_slice_copy(&src_u64).expect("u64");
        assert_eq!(s_u64.as_ptr().addr() % CACHE_LINE_ALIGN, 0);
        assert_eq!(s_u64, &src_u64);

        let s_u128 = arena
            .alloc_aligned64_slice_fill::<u128>(5, 0xDEAD_BEEF_CAFE_BABE)
            .expect("u128");
        assert_eq!(s_u128.as_ptr().addr() % CACHE_LINE_ALIGN, 0);
        assert!(s_u128.iter().all(|&v| v == 0xDEAD_BEEF_CAFE_BABE));

        let over = arena
            .alloc_aligned64_slice_fill(3, OverAligned128 { tag: 77 })
            .expect("over-aligned");
        assert_eq!(over.as_ptr().addr() % 128, 0);
        assert_eq!(over[2].tag, 77);

        let boxed_val = arena.alloc_aligned64([3.0f32; 64]).expect("aligned array");
        assert_eq!((boxed_val as *const Aligned64<[f32; 64]>).addr() % 64, 0);
        assert_eq!(boxed_val[63], 3.0);

        let boxed_over = arena
            .alloc_aligned64(OverAligned128 { tag: 123 })
            .expect("aligned128 value");
        assert_eq!(
            (boxed_over as *const Aligned64<OverAligned128>).addr() % 128,
            0
        );
        assert_eq!(boxed_over.tag, 123);

        assert!(arena.reserved_bytes() >= arena.allocated_bytes() as u64);
        assert!(arena.chunk_allocated_bytes() > 0);
        assert!(!format!("{arena:?}").is_empty());
    }

    #[test]
    fn zero_len_and_zst_allocations_are_aligned_and_free() {
        let registry = test_registry(256, 512);
        let mut arena = BoundedQueryArena::new(Arc::clone(&registry)).expect("arena");

        let empty_bytes = arena.alloc_aligned64_bytes_zeroed(0).expect("empty bytes");
        assert!(empty_bytes.is_empty());
        assert_eq!(empty_bytes.as_ptr().addr() % CACHE_LINE_ALIGN, 0);

        let empty_fill = arena
            .alloc_aligned64_slice_fill::<u64>(0, 42)
            .expect("empty fill");
        assert!(empty_fill.is_empty());
        assert_eq!(empty_fill.as_ptr().addr() % CACHE_LINE_ALIGN, 0);

        let empty_copy = arena
            .alloc_aligned64_slice_copy::<f32>(&[])
            .expect("empty copy");
        assert!(empty_copy.is_empty());
        assert_eq!(empty_copy.as_ptr().addr() % CACHE_LINE_ALIGN, 0);

        let zst_unit = arena
            .alloc_aligned64_slice_fill::<()>(256, ())
            .expect("zst unit slice");
        assert_eq!(zst_unit.len(), 256);
        assert_eq!(zst_unit.as_ptr().addr() % CACHE_LINE_ALIGN, 0);

        let zst_marker_src = [ZstMarker; 64];
        let zst_copy = arena
            .alloc_aligned64_slice_copy(&zst_marker_src)
            .expect("zst copy");
        assert_eq!(zst_copy.len(), 64);
        assert_eq!(zst_copy.as_ptr().addr() % CACHE_LINE_ALIGN, 0);

        let zst_val = arena.alloc_aligned64(ZstMarker).expect("zst value");
        assert_eq!((zst_val as *const Aligned64<ZstMarker>).addr() % 64, 0);
        assert_eq!(**zst_val, ZstMarker);

        assert_eq!(arena.allocated_bytes(), 0);
        assert_eq!(arena.reserved_bytes(), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 0);
    }

    #[test]
    fn large_multi_chunk_allocations_preserve_values_and_alignment() {
        let registry = test_registry(1024 * 1024, 2 * 1024 * 1024);
        let mut arena =
            BoundedQueryArena::with_capacity(Arc::clone(&registry), 128).expect("arena");

        // Force multiple bumpalo chunks across 16 KiB and 64 KiB allocations.
        let chunk_a = arena
            .alloc_aligned64_bytes_zeroed(16 * 1024)
            .expect("16 KiB chunk");
        assert_eq!(chunk_a.as_ptr().addr() % CACHE_LINE_ALIGN, 0);
        chunk_a[0] = 1;
        chunk_a[16 * 1024 - 1] = 254;
        assert_eq!(chunk_a[0], 1);
        assert_eq!(chunk_a[16 * 1024 - 1], 254);

        let chunk_b = arena
            .alloc_aligned64_slice_fill::<u32>(16 * 1024, 0xA5A5_5A5A)
            .expect("64 KiB u32 chunk");
        assert_eq!(chunk_b.as_ptr().addr() % CACHE_LINE_ALIGN, 0);
        assert_eq!(chunk_b[0], 0xA5A5_5A5A);
        assert_eq!(chunk_b[chunk_b.len() - 1], 0xA5A5_5A5A);
        chunk_b[4096] = 42;
        assert_eq!(chunk_b[4096], 42);

        let expected = (16 * 1024) + (16 * 1024 * mem::size_of::<u32>());
        assert_eq!(arena.allocated_bytes(), expected);
        assert_eq!(arena.reserved_bytes(), expected as u64);
    }

    #[test]
    fn circuit_breaker_enforces_request_and_parent_limits_and_releases_on_reset_or_drop() {
        let registry = test_registry(256, 320);

        // `with_capacity` exceeding Request limit must fail cleanly with 429 and zero leakage.
        let err = BoundedQueryArena::with_capacity(Arc::clone(&registry), 300)
            .expect_err("over-limit capacity must trip request breaker");
        assert_eq!(err.status_code(), 429);
        assert_eq!(err.error_type(), "circuit_breaking_exception");
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 0);

        let mut arena =
            BoundedQueryArena::with_capacity(Arc::clone(&registry), 128).expect("arena");
        assert_eq!(arena.reserved_bytes(), 128);
        assert_eq!(arena.allocated_bytes(), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 128);

        // First 64B allocation fits inside the 128B pre-reservation without growing breaker.
        let first = arena
            .alloc_aligned64_bytes_zeroed(10)
            .expect("first 10B padded to 64B");
        first[0] = 77;
        assert_eq!(arena.allocated_bytes(), 64);
        assert_eq!(arena.reserved_bytes(), 128);

        // Second 128B allocation grows total to 192B (still <= 256B).
        let _second = arena
            .alloc_aligned64_bytes_zeroed(128)
            .expect("second 128B");
        assert_eq!(arena.allocated_bytes(), 192);
        assert_eq!(arena.reserved_bytes(), 192);
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 192);

        // Third 128B allocation would reach 320B > 256B Request limit: must reject before Bump.
        let err = arena
            .alloc_aligned64_bytes_zeroed(128)
            .expect_err("request limit breach");
        assert_eq!(err.status_code(), 429);
        assert_eq!(err.error_type(), "circuit_breaking_exception");
        assert_eq!(arena.allocated_bytes(), 192);
        assert_eq!(arena.reserved_bytes(), 192);
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 192);

        // Reset releases all reserved bytes and allows full reuse across cycles.
        arena.reset();
        assert_eq!(arena.allocated_bytes(), 0);
        assert_eq!(arena.reserved_bytes(), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 0);

        let full = arena
            .alloc_aligned64_bytes_zeroed(256)
            .expect("full limit reusable after reset");
        full[255] = 99;
        assert_eq!(arena.allocated_bytes(), 256);
        assert_eq!(arena.reserved_bytes(), 256);

        // Dropping arena without reset releases all bytes automatically.
        drop(arena);
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 0);

        // Parent breaker trip: another child holds 200B out of 320B Parent, leaving only 120B.
        let _other = registry
            .reserve(BreakerKind::Knn, 200)
            .expect("reserve knn");
        let mut parent_limited =
            BoundedQueryArena::new(Arc::clone(&registry)).expect("parent-limited arena");
        let err = parent_limited
            .alloc_aligned64_bytes_zeroed(128)
            .expect_err("parent breaker breach");
        assert_eq!(err.status_code(), 429);
        assert_eq!(err.error_type(), "circuit_breaking_exception");
        assert_eq!(parent_limited.allocated_bytes(), 0);
        assert_eq!(parent_limited.reserved_bytes(), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Request), 0);
        assert_eq!(registry.estimated_bytes(BreakerKind::Parent), 200);
    }

    #[test]
    fn overflow_and_invalid_layouts_return_illegal_argument() {
        let registry = test_registry(1024, 2048);
        let mut arena = BoundedQueryArena::new(Arc::clone(&registry)).expect("arena");

        let err = arena
            .alloc_aligned64_bytes_zeroed(usize::MAX)
            .expect_err("usize::MAX bytes");
        assert!(matches!(err, QuorixError::IllegalArgument { .. }));

        let err = arena
            .alloc_aligned64_slice_fill::<u64>(usize::MAX, 1)
            .expect_err("usize::MAX u64 slice");
        assert!(matches!(err, QuorixError::IllegalArgument { .. }));

        let err = arena
            .alloc_aligned64_slice_fill::<()>(usize::MAX, ())
            .expect_err("usize::MAX zst slice");
        assert!(matches!(err, QuorixError::IllegalArgument { .. }));

        assert_eq!(arena.allocated_bytes(), 0);
        assert_eq!(arena.reserved_bytes(), 0);
    }
}
