#![allow(unsafe_code)]

//! SIMD kernels for 2-bit/4-bit packed RaBitQ and SQ8 integer dot products.
//!
//! All backends (`AVX-512 VNNI`, `AVX2 VPMADDUBSW`, `NEON UDOT`, `NEON` baseline, and scalar)
//! produce **bit-identical** exact integer sums across every dimension including unaligned and
//! tail lengths. `AVX-512 VNNI` is gated independently from `AVX-512F` via
//! [`quorix_common::SimdCaps::supports_avx512_vnni`]; `NEON UDOT` is gated independently via
//! [`quorix_common::SimdCaps::supports_neon_dotprod`]. Under Miri, only the scalar path runs.

use std::fmt;

use quorix_common::SimdCaps;

/// Selectable backend for 2-bit, 4-bit, and SQ8 integer dot-product kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdDotBackend {
    /// x86-64 AVX-512F + AVX-512 VNNI (`_mm512_dpbusd_epi32`).
    Avx512Vnni,
    /// x86-64 AVX2 non-saturating `VPMADDUBSW` (`_mm256_maddubs_epi16`).
    Avx2Vpmaddubsw,
    /// AArch64 NEON + DotProd (`vdotq_u32` / `UDOT`).
    NeonUdot,
    /// AArch64 baseline NEON (`vmull_u8` / `vmull_high_u8`).
    NeonBaseline,
    /// Portable scalar fallback (also used unconditionally under Miri).
    Scalar,
}

impl SimdDotBackend {
    /// Resolves the best integer dot-product backend permitted by `caps`.
    #[must_use]
    pub const fn resolve(caps: SimdCaps) -> Self {
        if caps.supports_avx512_vnni() {
            Self::Avx512Vnni
        } else if caps.avx2 {
            Self::Avx2Vpmaddubsw
        } else if caps.supports_neon_dotprod() {
            Self::NeonUdot
        } else if caps.neon {
            Self::NeonBaseline
        } else {
            Self::Scalar
        }
    }

    /// Detects the best executable integer dot-product backend on the host CPU.
    ///
    /// Under Miri (`#[cfg(miri)]`), unconditionally returns [`Self::Scalar`].
    #[must_use]
    pub fn detect() -> Self {
        Self::resolve(SimdCaps::detect())
    }

    /// Returns whether this backend's instructions can safely execute on the current host.
    #[must_use]
    pub fn is_executable_on_host(self) -> bool {
        #[cfg(miri)]
        {
            matches!(self, Self::Scalar)
        }

        #[cfg(all(not(miri), target_arch = "x86_64"))]
        {
            match self {
                Self::Avx512Vnni => {
                    std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512vnni")
                }
                Self::Avx2Vpmaddubsw => std::arch::is_x86_feature_detected!("avx2"),
                Self::NeonUdot | Self::NeonBaseline => false,
                Self::Scalar => true,
            }
        }

        #[cfg(all(not(miri), target_arch = "aarch64"))]
        {
            match self {
                Self::NeonUdot => {
                    std::arch::is_aarch64_feature_detected!("neon")
                        && std::arch::is_aarch64_feature_detected!("dotprod")
                }
                Self::NeonBaseline => std::arch::is_aarch64_feature_detected!("neon"),
                Self::Avx512Vnni | Self::Avx2Vpmaddubsw => false,
                Self::Scalar => true,
            }
        }

        #[cfg(all(not(miri), not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
        {
            matches!(self, Self::Scalar)
        }
    }

    /// Resolves the best backend that is both allowed by `caps` and executable on this host.
    #[must_use]
    pub fn effective_for_caps(caps: SimdCaps) -> Self {
        let preferred = Self::resolve(caps);
        if preferred.is_executable_on_host() {
            return preferred;
        }
        if matches!(preferred, Self::Avx512Vnni)
            && caps.avx2
            && Self::Avx2Vpmaddubsw.is_executable_on_host()
        {
            return Self::Avx2Vpmaddubsw;
        }
        if matches!(preferred, Self::NeonUdot)
            && caps.neon
            && Self::NeonBaseline.is_executable_on_host()
        {
            return Self::NeonBaseline;
        }
        Self::Scalar
    }

    /// Canonical lowercase identifier for diagnostics and benchmarks.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512Vnni => "avx512_vnni",
            Self::Avx2Vpmaddubsw => "avx2_vpmaddubsw",
            Self::NeonUdot => "neon_udot",
            Self::NeonBaseline => "neon_baseline",
            Self::Scalar => "scalar",
        }
    }
}

impl fmt::Display for SimdDotBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Exact integer result of a single-pass quantized dot product and code sum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantDotAccum {
    /// Exact unsigned inner product `sum_j a[j] * b[j]`.
    pub dot: u64,
    /// Exact sum of the code coordinates `sum_j a[j]`.
    pub sum_a: u64,
}

/// Computes the exact unsigned dot product `sum_j a[j] * b[j]`.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot_u8_u8(a: &[u8], b: &[u8], backend: SimdDotBackend) -> u64 {
    dot_u8_u8_with_sum_a(a, b, backend).dot
}

/// Computes both `sum_j a[j] * b[j]` and `sum_j a[j]` in a single pass.
///
/// Falls back safely to scalar if `backend` is not executable on the current host.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot_u8_u8_with_sum_a(a: &[u8], b: &[u8], backend: SimdDotBackend) -> QuantDotAccum {
    assert_eq!(a.len(), b.len(), "dot_u8_u8 slices must have equal len");

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        SimdDotBackend::Avx512Vnni
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vnni") =>
        {
            // SAFETY: Runtime check above confirmed both `avx512f` and `avx512vnni`.
            return unsafe { dot_u8_u8_with_sum_a_avx512_vnni(a, b) };
        }
        SimdDotBackend::Avx2Vpmaddubsw if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: Runtime check above confirmed `avx2`.
            return unsafe { dot_u8_u8_with_sum_a_avx2(a, b) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    match backend {
        SimdDotBackend::NeonUdot
            if std::arch::is_aarch64_feature_detected!("neon")
                && std::arch::is_aarch64_feature_detected!("dotprod") =>
        {
            // SAFETY: Runtime check above confirmed both `neon` and `dotprod`.
            return unsafe { dot_u8_u8_with_sum_a_neon_udot(a, b) };
        }
        SimdDotBackend::NeonBaseline if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: Runtime check above confirmed `neon`.
            return unsafe { dot_u8_u8_with_sum_a_neon_baseline(a, b) };
        }
        _ => {}
    }

    let _ = backend;
    dot_u8_u8_with_sum_a_scalar(a, b)
}

/// Computes the exact signed dot product `sum_j (a[j] as i64) * (b[j] as i64)`.
///
/// Falls back safely to scalar if `backend` is not executable on the current host.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot_u8_i8(a: &[u8], b: &[i8], backend: SimdDotBackend) -> i64 {
    assert_eq!(a.len(), b.len(), "dot_u8_i8 slices must have equal len");

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        SimdDotBackend::Avx512Vnni
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vnni") =>
        {
            // SAFETY: Runtime check above confirmed both `avx512f` and `avx512vnni`.
            return unsafe { dot_u8_i8_avx512_vnni(a, b) };
        }
        SimdDotBackend::Avx2Vpmaddubsw if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: Runtime check above confirmed `avx2`.
            return unsafe { dot_u8_i8_avx2(a, b) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    match backend {
        SimdDotBackend::NeonUdot
            if std::arch::is_aarch64_feature_detected!("neon")
                && std::arch::is_aarch64_feature_detected!("dotprod") =>
        {
            // SAFETY: Runtime check above confirmed both `neon` and `dotprod`.
            return unsafe { dot_u8_i8_neon_udot(a, b) };
        }
        SimdDotBackend::NeonBaseline if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: Runtime check above confirmed `neon`.
            return unsafe { dot_u8_i8_neon_baseline(a, b) };
        }
        _ => {}
    }

    let _ = backend;
    dot_u8_i8_scalar(a, b)
}

/// Computes the exact dot product and code sum for packed 4-bit codes (`2` coords per byte).
///
/// Even coordinates live in the low nibble (`byte & 0x0f`) and odd coordinates live in the high
/// nibble (`byte >> 4`). Unpacking happens purely in SIMD registers with zero copy of `packed`.
///
/// # Panics
/// Panics if `query_u8.len() != dim` or `packed.len() < dim.div_ceil(2)`.
#[must_use]
pub fn dot_4bit_packed_u8(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
    backend: SimdDotBackend,
) -> QuantDotAccum {
    assert_eq!(query_u8.len(), dim, "query_u8 len must equal dim");
    assert!(
        packed.len() >= dim.div_ceil(2),
        "packed 4-bit slice too short for dim={dim}"
    );

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        SimdDotBackend::Avx512Vnni
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vnni") =>
        {
            // SAFETY: Runtime check above confirmed both `avx512f` and `avx512vnni`.
            return unsafe { dot_4bit_packed_u8_avx512_vnni(packed, query_u8, dim) };
        }
        SimdDotBackend::Avx2Vpmaddubsw if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: Runtime check above confirmed `avx2`.
            return unsafe { dot_4bit_packed_u8_avx2(packed, query_u8, dim) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    match backend {
        SimdDotBackend::NeonUdot
            if std::arch::is_aarch64_feature_detected!("neon")
                && std::arch::is_aarch64_feature_detected!("dotprod") =>
        {
            // SAFETY: Runtime check above confirmed both `neon` and `dotprod`.
            return unsafe { dot_4bit_packed_u8_neon_udot(packed, query_u8, dim) };
        }
        SimdDotBackend::NeonBaseline if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: Runtime check above confirmed `neon`.
            return unsafe { dot_4bit_packed_u8_neon_baseline(packed, query_u8, dim) };
        }
        _ => {}
    }

    let _ = backend;
    dot_4bit_packed_u8_scalar(packed, query_u8, dim, 0)
}

/// Computes the exact dot product and code sum for packed 2-bit codes (`4` coords per byte).
///
/// Coordinates `4k..4k+4` occupy bits `0..2`, `2..4`, `4..6`, and `6..8` of `packed[k]`. Unpacking
/// happens purely in SIMD registers with zero copy of `packed`.
///
/// # Panics
/// Panics if `query_u8.len() != dim` or `packed.len() < dim.div_ceil(4)`.
#[must_use]
pub fn dot_2bit_packed_u8(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
    backend: SimdDotBackend,
) -> QuantDotAccum {
    assert_eq!(query_u8.len(), dim, "query_u8 len must equal dim");
    assert!(
        packed.len() >= dim.div_ceil(4),
        "packed 2-bit slice too short for dim={dim}"
    );

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        SimdDotBackend::Avx512Vnni
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vnni") =>
        {
            // SAFETY: Runtime check above confirmed both `avx512f` and `avx512vnni`.
            return unsafe { dot_2bit_packed_u8_avx512_vnni(packed, query_u8, dim) };
        }
        SimdDotBackend::Avx2Vpmaddubsw if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: Runtime check above confirmed `avx2`.
            return unsafe { dot_2bit_packed_u8_avx2(packed, query_u8, dim) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    match backend {
        SimdDotBackend::NeonUdot
            if std::arch::is_aarch64_feature_detected!("neon")
                && std::arch::is_aarch64_feature_detected!("dotprod") =>
        {
            // SAFETY: Runtime check above confirmed both `neon` and `dotprod`.
            return unsafe { dot_2bit_packed_u8_neon_udot(packed, query_u8, dim) };
        }
        SimdDotBackend::NeonBaseline if std::arch::is_aarch64_feature_detected!("neon") => {
            // SAFETY: Runtime check above confirmed `neon`.
            return unsafe { dot_2bit_packed_u8_neon_baseline(packed, query_u8, dim) };
        }
        _ => {}
    }

    let _ = backend;
    dot_2bit_packed_u8_scalar(packed, query_u8, dim, 0)
}

#[inline]
fn dot_u8_u8_with_sum_a_scalar(a: &[u8], b: &[u8]) -> QuantDotAccum {
    let mut dot = 0u64;
    let mut sum_a = 0u64;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        let au = u64::from(av);
        dot += au * u64::from(bv);
        sum_a += au;
    }
    QuantDotAccum { dot, sum_a }
}

#[inline]
fn dot_u8_i8_scalar(a: &[u8], b: &[i8]) -> i64 {
    let mut sum = 0i64;
    for (&av, &bv) in a.iter().zip(b.iter()) {
        sum += i64::from(av) * i64::from(bv);
    }
    sum
}

#[inline]
fn dot_4bit_packed_u8_scalar(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
    start_coord: usize,
) -> QuantDotAccum {
    let mut dot = 0u64;
    let mut sum_a = 0u64;
    for coord in start_coord..dim {
        let byte = packed[coord / 2];
        let val = u64::from((byte >> ((coord % 2) * 4)) & 0x0f);
        dot += val * u64::from(query_u8[coord]);
        sum_a += val;
    }
    QuantDotAccum { dot, sum_a }
}

#[inline]
fn dot_2bit_packed_u8_scalar(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
    start_coord: usize,
) -> QuantDotAccum {
    let mut dot = 0u64;
    let mut sum_a = 0u64;
    for coord in start_coord..dim {
        let byte = packed[coord / 4];
        let val = u64::from((byte >> ((coord % 4) * 2)) & 0x03);
        dot += val * u64::from(query_u8[coord]);
        sum_a += val;
    }
    QuantDotAccum { dot, sum_a }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_u8_u8_with_sum_a_neon_udot(a: &[u8], b: &[u8]) -> QuantDotAccum {
    use std::arch::aarch64::{vaddvq_u32, vdotq_u32, vdupq_n_u8, vdupq_n_u32, vld1q_u8};

    let ones = vdupq_n_u8(1);
    let mut acc_dot0 = vdupq_n_u32(0);
    let mut acc_dot1 = vdupq_n_u32(0);
    let mut acc_dot2 = vdupq_n_u32(0);
    let mut acc_dot3 = vdupq_n_u32(0);
    let mut acc_sum0 = vdupq_n_u32(0);
    let mut acc_sum1 = vdupq_n_u32(0);
    let mut total_dot = 0u64;
    let mut total_sum = 0u64;

    let (a64, a_rem) = a.as_chunks::<64>();
    let (b64, b_rem) = b.as_chunks::<64>();
    let mut flushes = 0usize;
    for (ac, bc) in a64.iter().zip(b64.iter()) {
        // SAFETY: `ac[0..16]` is in-bounds of valid `&[u8; 64]`.
        let va0 = unsafe { vld1q_u8(ac.as_ptr()) };
        // SAFETY: `ac[16..32]` is in-bounds of valid `&[u8; 64]`.
        let va1 = unsafe { vld1q_u8(ac[16..].as_ptr()) };
        // SAFETY: `ac[32..48]` is in-bounds of valid `&[u8; 64]`.
        let va2 = unsafe { vld1q_u8(ac[32..].as_ptr()) };
        // SAFETY: `ac[48..64]` is in-bounds of valid `&[u8; 64]`.
        let va3 = unsafe { vld1q_u8(ac[48..].as_ptr()) };

        // SAFETY: `bc[0..16]` is in-bounds of valid `&[u8; 64]`.
        let vb0 = unsafe { vld1q_u8(bc.as_ptr()) };
        // SAFETY: `bc[16..32]` is in-bounds of valid `&[u8; 64]`.
        let vb1 = unsafe { vld1q_u8(bc[16..].as_ptr()) };
        // SAFETY: `bc[32..48]` is in-bounds of valid `&[u8; 64]`.
        let vb2 = unsafe { vld1q_u8(bc[32..].as_ptr()) };
        // SAFETY: `bc[48..64]` is in-bounds of valid `&[u8; 64]`.
        let vb3 = unsafe { vld1q_u8(bc[48..].as_ptr()) };

        acc_dot0 = vdotq_u32(acc_dot0, va0, vb0);
        acc_dot1 = vdotq_u32(acc_dot1, va1, vb1);
        acc_dot2 = vdotq_u32(acc_dot2, va2, vb2);
        acc_dot3 = vdotq_u32(acc_dot3, va3, vb3);
        acc_sum0 = vdotq_u32(acc_sum0, va0, ones);
        acc_sum0 = vdotq_u32(acc_sum0, va1, ones);
        acc_sum1 = vdotq_u32(acc_sum1, va2, ones);
        acc_sum1 = vdotq_u32(acc_sum1, va3, ones);

        flushes += 1;
        // Max lane delta per iter is 260_100; 4096 iters <= 1.07e9 < u32::MAX.
        if flushes == 4096 {
            total_dot += u64::from(vaddvq_u32(acc_dot0))
                + u64::from(vaddvq_u32(acc_dot1))
                + u64::from(vaddvq_u32(acc_dot2))
                + u64::from(vaddvq_u32(acc_dot3));
            total_sum += u64::from(vaddvq_u32(acc_sum0)) + u64::from(vaddvq_u32(acc_sum1));
            acc_dot0 = vdupq_n_u32(0);
            acc_dot1 = vdupq_n_u32(0);
            acc_dot2 = vdupq_n_u32(0);
            acc_dot3 = vdupq_n_u32(0);
            acc_sum0 = vdupq_n_u32(0);
            acc_sum1 = vdupq_n_u32(0);
            flushes = 0;
        }
    }

    let (a16, a_tail) = a_rem.as_chunks::<16>();
    let (b16, b_tail) = b_rem.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 16]`.
        let va = unsafe { vld1q_u8(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[u8; 16]`.
        let vb = unsafe { vld1q_u8(bc.as_ptr()) };
        acc_dot0 = vdotq_u32(acc_dot0, va, vb);
        acc_sum0 = vdotq_u32(acc_sum0, va, ones);
    }

    total_dot += u64::from(vaddvq_u32(acc_dot0))
        + u64::from(vaddvq_u32(acc_dot1))
        + u64::from(vaddvq_u32(acc_dot2))
        + u64::from(vaddvq_u32(acc_dot3));
    total_sum += u64::from(vaddvq_u32(acc_sum0)) + u64::from(vaddvq_u32(acc_sum1));

    let tail = dot_u8_u8_with_sum_a_scalar(a_tail, b_tail);
    QuantDotAccum {
        dot: total_dot + tail.dot,
        sum_a: total_sum + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_u8_i8_neon_udot(a: &[u8], b: &[i8]) -> i64 {
    use std::arch::aarch64::{vaddvq_u32, vdotq_u32, vdupq_n_u8, vdupq_n_u32, veorq_u8, vld1q_u8};

    let ones = vdupq_n_u8(1);
    let sign_flip = vdupq_n_u8(0x80);
    let mut acc_dot0 = vdupq_n_u32(0);
    let mut acc_dot1 = vdupq_n_u32(0);
    let mut acc_sum = vdupq_n_u32(0);
    let mut total_dot = 0u64;
    let mut total_sum = 0u64;

    let (a32, a_rem) = a.as_chunks::<32>();
    let (b32, b_rem) = b.as_chunks::<32>();
    let mut flushes = 0usize;
    for (ac, bc) in a32.iter().zip(b32.iter()) {
        // SAFETY: `ac[0..16]` is in-bounds of valid `&[u8; 32]`.
        let va0 = unsafe { vld1q_u8(ac.as_ptr()) };
        // SAFETY: `ac[16..32]` is in-bounds of valid `&[u8; 32]`.
        let va1 = unsafe { vld1q_u8(ac[16..].as_ptr()) };
        // SAFETY: `bc[0..16]` is a valid 16-byte slice; `i8` and `u8` share layout.
        let vb0 = unsafe { vld1q_u8(bc.as_ptr().cast::<u8>()) };
        // SAFETY: `bc[16..32]` is a valid 16-byte slice; `i8` and `u8` share layout.
        let vb1 = unsafe { vld1q_u8(bc[16..].as_ptr().cast::<u8>()) };

        acc_dot0 = vdotq_u32(acc_dot0, va0, veorq_u8(vb0, sign_flip));
        acc_dot1 = vdotq_u32(acc_dot1, va1, veorq_u8(vb1, sign_flip));
        acc_sum = vdotq_u32(acc_sum, va0, ones);
        acc_sum = vdotq_u32(acc_sum, va1, ones);

        flushes += 1;
        if flushes == 4096 {
            total_dot += u64::from(vaddvq_u32(acc_dot0)) + u64::from(vaddvq_u32(acc_dot1));
            total_sum += u64::from(vaddvq_u32(acc_sum));
            acc_dot0 = vdupq_n_u32(0);
            acc_dot1 = vdupq_n_u32(0);
            acc_sum = vdupq_n_u32(0);
            flushes = 0;
        }
    }

    let (a16, a_tail) = a_rem.as_chunks::<16>();
    let (b16, b_tail) = b_rem.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 16]`.
        let va = unsafe { vld1q_u8(ac.as_ptr()) };
        // SAFETY: `bc` is a valid 16-byte slice; `i8` and `u8` share layout.
        let vb = unsafe { vld1q_u8(bc.as_ptr().cast::<u8>()) };
        acc_dot0 = vdotq_u32(acc_dot0, va, veorq_u8(vb, sign_flip));
        acc_sum = vdotq_u32(acc_sum, va, ones);
    }

    total_dot += u64::from(vaddvq_u32(acc_dot0)) + u64::from(vaddvq_u32(acc_dot1));
    total_sum += u64::from(vaddvq_u32(acc_sum));
    let shifted = (i128::from(total_dot) - 128 * i128::from(total_sum)) as i64;
    shifted + dot_u8_i8_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_4bit_packed_u8_neon_udot(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
) -> QuantDotAccum {
    use std::arch::aarch64::{
        vaddvq_u32, vandq_u8, vdotq_u32, vdupq_n_u8, vdupq_n_u32, vld1q_u8, vshrq_n_u8, vzip1q_u8,
        vzip2q_u8,
    };

    let m0f = vdupq_n_u8(0x0f);
    let ones = vdupq_n_u8(1);
    let mut acc_dot0 = vdupq_n_u32(0);
    let mut acc_dot1 = vdupq_n_u32(0);
    let mut acc_sum = vdupq_n_u32(0);
    let mut total_dot = 0u64;
    let mut total_sum = 0u64;

    let full_blocks = dim / 32;
    let mut flushes = 0usize;
    for blk in 0..full_blocks {
        let p_off = blk * 16;
        let q_off = blk * 32;
        // SAFETY: `blk < dim / 32` guarantees `p_off + 16 <= packed.len()`.
        let raw = unsafe { vld1q_u8(packed[p_off..].as_ptr()) };
        // SAFETY: `blk < dim / 32` guarantees `q_off + 32 <= query_u8.len()`.
        let q0 = unsafe { vld1q_u8(query_u8[q_off..].as_ptr()) };
        // SAFETY: `blk < dim / 32` guarantees `q_off + 32 <= query_u8.len()`.
        let q1 = unsafe { vld1q_u8(query_u8[q_off + 16..].as_ptr()) };

        let lo = vandq_u8(raw, m0f);
        let hi = vshrq_n_u8::<4>(raw);
        let c0 = vzip1q_u8(lo, hi);
        let c1 = vzip2q_u8(lo, hi);

        acc_dot0 = vdotq_u32(acc_dot0, c0, q0);
        acc_dot1 = vdotq_u32(acc_dot1, c1, q1);
        acc_sum = vdotq_u32(acc_sum, c0, ones);
        acc_sum = vdotq_u32(acc_sum, c1, ones);

        flushes += 1;
        if flushes == 8192 {
            total_dot += u64::from(vaddvq_u32(acc_dot0)) + u64::from(vaddvq_u32(acc_dot1));
            total_sum += u64::from(vaddvq_u32(acc_sum));
            acc_dot0 = vdupq_n_u32(0);
            acc_dot1 = vdupq_n_u32(0);
            acc_sum = vdupq_n_u32(0);
            flushes = 0;
        }
    }

    total_dot += u64::from(vaddvq_u32(acc_dot0)) + u64::from(vaddvq_u32(acc_dot1));
    total_sum += u64::from(vaddvq_u32(acc_sum));
    let tail = dot_4bit_packed_u8_scalar(packed, query_u8, dim, full_blocks * 32);
    QuantDotAccum {
        dot: total_dot + tail.dot,
        sum_a: total_sum + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_2bit_packed_u8_neon_udot(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
) -> QuantDotAccum {
    use std::arch::aarch64::{
        vaddvq_u32, vandq_u8, vdotq_u32, vdupq_n_u8, vdupq_n_u32, vld1q_u8, vshrq_n_u8, vzip1q_u8,
        vzip2q_u8,
    };

    let m03 = vdupq_n_u8(0x03);
    let ones = vdupq_n_u8(1);
    let mut acc_dot0 = vdupq_n_u32(0);
    let mut acc_dot1 = vdupq_n_u32(0);
    let mut acc_dot2 = vdupq_n_u32(0);
    let mut acc_dot3 = vdupq_n_u32(0);
    let mut acc_sum = vdupq_n_u32(0);
    let mut total_dot = 0u64;
    let mut total_sum = 0u64;

    let full_blocks = dim / 64;
    let mut flushes = 0usize;
    for blk in 0..full_blocks {
        let p_off = blk * 16;
        let q_off = blk * 64;
        // SAFETY: `blk < dim / 64` guarantees `p_off + 16 <= packed.len()`.
        let raw = unsafe { vld1q_u8(packed[p_off..].as_ptr()) };
        // SAFETY: `blk < dim / 64` guarantees `q_off + 64 <= query_u8.len()`.
        let q0 = unsafe { vld1q_u8(query_u8[q_off..].as_ptr()) };
        // SAFETY: `q_off + 32 <= query_u8.len()`.
        let q1 = unsafe { vld1q_u8(query_u8[q_off + 16..].as_ptr()) };
        // SAFETY: `q_off + 48 <= query_u8.len()`.
        let q2 = unsafe { vld1q_u8(query_u8[q_off + 32..].as_ptr()) };
        // SAFETY: `q_off + 64 <= query_u8.len()`.
        let q3 = unsafe { vld1q_u8(query_u8[q_off + 48..].as_ptr()) };

        let x0 = vandq_u8(raw, m03);
        let x1 = vandq_u8(vshrq_n_u8::<2>(raw), m03);
        let x2 = vandq_u8(vshrq_n_u8::<4>(raw), m03);
        let x3 = vshrq_n_u8::<6>(raw);

        let e0 = vzip1q_u8(x0, x2);
        let e1 = vzip2q_u8(x0, x2);
        let o0 = vzip1q_u8(x1, x3);
        let o1 = vzip2q_u8(x1, x3);

        let c0 = vzip1q_u8(e0, o0);
        let c1 = vzip2q_u8(e0, o0);
        let c2 = vzip1q_u8(e1, o1);
        let c3 = vzip2q_u8(e1, o1);

        acc_dot0 = vdotq_u32(acc_dot0, c0, q0);
        acc_dot1 = vdotq_u32(acc_dot1, c1, q1);
        acc_dot2 = vdotq_u32(acc_dot2, c2, q2);
        acc_dot3 = vdotq_u32(acc_dot3, c3, q3);
        acc_sum = vdotq_u32(acc_sum, c0, ones);
        acc_sum = vdotq_u32(acc_sum, c1, ones);
        acc_sum = vdotq_u32(acc_sum, c2, ones);
        acc_sum = vdotq_u32(acc_sum, c3, ones);

        flushes += 1;
        if flushes == 8192 {
            total_dot += u64::from(vaddvq_u32(acc_dot0))
                + u64::from(vaddvq_u32(acc_dot1))
                + u64::from(vaddvq_u32(acc_dot2))
                + u64::from(vaddvq_u32(acc_dot3));
            total_sum += u64::from(vaddvq_u32(acc_sum));
            acc_dot0 = vdupq_n_u32(0);
            acc_dot1 = vdupq_n_u32(0);
            acc_dot2 = vdupq_n_u32(0);
            acc_dot3 = vdupq_n_u32(0);
            acc_sum = vdupq_n_u32(0);
            flushes = 0;
        }
    }

    total_dot += u64::from(vaddvq_u32(acc_dot0))
        + u64::from(vaddvq_u32(acc_dot1))
        + u64::from(vaddvq_u32(acc_dot2))
        + u64::from(vaddvq_u32(acc_dot3));
    total_sum += u64::from(vaddvq_u32(acc_sum));
    let tail = dot_2bit_packed_u8_scalar(packed, query_u8, dim, full_blocks * 64);
    QuantDotAccum {
        dot: total_dot + tail.dot,
        sum_a: total_sum + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_u8_u8_with_sum_a_neon_baseline(a: &[u8], b: &[u8]) -> QuantDotAccum {
    use std::arch::aarch64::{
        vaddvq_u32, vdupq_n_u16, vdupq_n_u32, vget_low_u8, vld1q_u8, vmull_high_u8, vmull_u8,
        vpadalq_u8, vpadalq_u16,
    };

    let mut acc_dot = vdupq_n_u32(0);
    let mut acc_sum16 = vdupq_n_u16(0);
    let mut acc_sum32 = vdupq_n_u32(0);
    let mut total_dot = 0u64;
    let mut total_sum = 0u64;

    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    let mut sum_flushes = 0usize;
    let mut dot_flushes = 0usize;
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 16]`.
        let va = unsafe { vld1q_u8(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[u8; 16]`.
        let vb = unsafe { vld1q_u8(bc.as_ptr()) };
        let lo = vmull_u8(vget_low_u8(va), vget_low_u8(vb));
        let hi = vmull_high_u8(va, vb);
        acc_dot = vpadalq_u16(acc_dot, lo);
        acc_dot = vpadalq_u16(acc_dot, hi);
        acc_sum16 = vpadalq_u8(acc_sum16, va);

        sum_flushes += 1;
        if sum_flushes == 64 {
            acc_sum32 = vpadalq_u16(acc_sum32, acc_sum16);
            acc_sum16 = vdupq_n_u16(0);
            sum_flushes = 0;
        }
        dot_flushes += 1;
        if dot_flushes == 4096 {
            total_dot += u64::from(vaddvq_u32(acc_dot));
            total_sum += u64::from(vaddvq_u32(acc_sum32));
            acc_dot = vdupq_n_u32(0);
            acc_sum32 = vdupq_n_u32(0);
            dot_flushes = 0;
        }
    }

    acc_sum32 = vpadalq_u16(acc_sum32, acc_sum16);
    total_dot += u64::from(vaddvq_u32(acc_dot));
    total_sum += u64::from(vaddvq_u32(acc_sum32));
    let tail = dot_u8_u8_with_sum_a_scalar(a_tail, b_tail);
    QuantDotAccum {
        dot: total_dot + tail.dot,
        sum_a: total_sum + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_u8_i8_neon_baseline(a: &[u8], b: &[i8]) -> i64 {
    use std::arch::aarch64::{
        vaddvq_u32, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, veorq_u8, vget_low_u8, vld1q_u8,
        vmull_high_u8, vmull_u8, vpadalq_u8, vpadalq_u16,
    };

    let sign_flip = vdupq_n_u8(0x80);
    let mut acc_dot = vdupq_n_u32(0);
    let mut acc_sum16 = vdupq_n_u16(0);
    let mut acc_sum32 = vdupq_n_u32(0);
    let mut total_dot = 0u64;
    let mut total_sum = 0u64;

    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    let mut sum_flushes = 0usize;
    let mut dot_flushes = 0usize;
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 16]`.
        let va = unsafe { vld1q_u8(ac.as_ptr()) };
        // SAFETY: `bc` is a valid 16-byte slice; `i8` and `u8` share layout.
        let vb = veorq_u8(unsafe { vld1q_u8(bc.as_ptr().cast::<u8>()) }, sign_flip);
        acc_dot = vpadalq_u16(acc_dot, vmull_u8(vget_low_u8(va), vget_low_u8(vb)));
        acc_dot = vpadalq_u16(acc_dot, vmull_high_u8(va, vb));
        acc_sum16 = vpadalq_u8(acc_sum16, va);

        sum_flushes += 1;
        if sum_flushes == 64 {
            acc_sum32 = vpadalq_u16(acc_sum32, acc_sum16);
            acc_sum16 = vdupq_n_u16(0);
            sum_flushes = 0;
        }
        dot_flushes += 1;
        if dot_flushes == 4096 {
            total_dot += u64::from(vaddvq_u32(acc_dot));
            total_sum += u64::from(vaddvq_u32(acc_sum32));
            acc_dot = vdupq_n_u32(0);
            acc_sum32 = vdupq_n_u32(0);
            dot_flushes = 0;
        }
    }

    acc_sum32 = vpadalq_u16(acc_sum32, acc_sum16);
    total_dot += u64::from(vaddvq_u32(acc_dot));
    total_sum += u64::from(vaddvq_u32(acc_sum32));
    let shifted = (i128::from(total_dot) - 128 * i128::from(total_sum)) as i64;
    shifted + dot_u8_i8_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_4bit_packed_u8_neon_baseline(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
) -> QuantDotAccum {
    use std::arch::aarch64::{
        vaddvq_u32, vandq_u8, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vget_low_u8, vld1q_u8,
        vmull_high_u8, vmull_u8, vpadalq_u8, vpadalq_u16, vshrq_n_u8, vzip1q_u8, vzip2q_u8,
    };

    let m0f = vdupq_n_u8(0x0f);
    let mut acc_dot = vdupq_n_u32(0);
    let mut acc_sum16 = vdupq_n_u16(0);
    let mut acc_sum32 = vdupq_n_u32(0);
    let mut total_dot = 0u64;
    let mut total_sum = 0u64;

    let full_blocks = dim / 32;
    let mut sum_flushes = 0usize;
    let mut dot_flushes = 0usize;
    for blk in 0..full_blocks {
        let p_off = blk * 16;
        let q_off = blk * 32;
        // SAFETY: `p_off + 16 <= packed.len()`.
        let raw = unsafe { vld1q_u8(packed[p_off..].as_ptr()) };
        // SAFETY: `q_off + 32 <= query_u8.len()`.
        let q0 = unsafe { vld1q_u8(query_u8[q_off..].as_ptr()) };
        // SAFETY: `q_off + 32 <= query_u8.len()`.
        let q1 = unsafe { vld1q_u8(query_u8[q_off + 16..].as_ptr()) };

        let lo = vandq_u8(raw, m0f);
        let hi = vshrq_n_u8::<4>(raw);
        let c0 = vzip1q_u8(lo, hi);
        let c1 = vzip2q_u8(lo, hi);

        acc_dot = vpadalq_u16(acc_dot, vmull_u8(vget_low_u8(c0), vget_low_u8(q0)));
        acc_dot = vpadalq_u16(acc_dot, vmull_high_u8(c0, q0));
        acc_dot = vpadalq_u16(acc_dot, vmull_u8(vget_low_u8(c1), vget_low_u8(q1)));
        acc_dot = vpadalq_u16(acc_dot, vmull_high_u8(c1, q1));
        acc_sum16 = vpadalq_u8(acc_sum16, c0);
        acc_sum16 = vpadalq_u8(acc_sum16, c1);

        sum_flushes += 1;
        if sum_flushes == 512 {
            acc_sum32 = vpadalq_u16(acc_sum32, acc_sum16);
            acc_sum16 = vdupq_n_u16(0);
            sum_flushes = 0;
        }
        dot_flushes += 1;
        if dot_flushes == 8192 {
            total_dot += u64::from(vaddvq_u32(acc_dot));
            total_sum += u64::from(vaddvq_u32(acc_sum32));
            acc_dot = vdupq_n_u32(0);
            acc_sum32 = vdupq_n_u32(0);
            dot_flushes = 0;
        }
    }

    acc_sum32 = vpadalq_u16(acc_sum32, acc_sum16);
    total_dot += u64::from(vaddvq_u32(acc_dot));
    total_sum += u64::from(vaddvq_u32(acc_sum32));
    let tail = dot_4bit_packed_u8_scalar(packed, query_u8, dim, full_blocks * 32);
    QuantDotAccum {
        dot: total_dot + tail.dot,
        sum_a: total_sum + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_2bit_packed_u8_neon_baseline(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
) -> QuantDotAccum {
    use std::arch::aarch64::{
        vaddvq_u32, vandq_u8, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vget_low_u8, vld1q_u8,
        vmull_high_u8, vmull_u8, vpadalq_u8, vpadalq_u16, vshrq_n_u8, vzip1q_u8, vzip2q_u8,
    };

    let m03 = vdupq_n_u8(0x03);
    let mut acc_dot = vdupq_n_u32(0);
    let mut acc_sum16 = vdupq_n_u16(0);
    let mut acc_sum32 = vdupq_n_u32(0);
    let mut total_dot = 0u64;
    let mut total_sum = 0u64;

    let full_blocks = dim / 64;
    let mut sum_flushes = 0usize;
    let mut dot_flushes = 0usize;
    for blk in 0..full_blocks {
        let p_off = blk * 16;
        let q_off = blk * 64;
        // SAFETY: `p_off + 16 <= packed.len()`.
        let raw = unsafe { vld1q_u8(packed[p_off..].as_ptr()) };
        // SAFETY: `q_off + 64 <= query_u8.len()`.
        let q0 = unsafe { vld1q_u8(query_u8[q_off..].as_ptr()) };
        // SAFETY: `q_off + 64 <= query_u8.len()`.
        let q1 = unsafe { vld1q_u8(query_u8[q_off + 16..].as_ptr()) };
        // SAFETY: `q_off + 64 <= query_u8.len()`.
        let q2 = unsafe { vld1q_u8(query_u8[q_off + 32..].as_ptr()) };
        // SAFETY: `q_off + 64 <= query_u8.len()`.
        let q3 = unsafe { vld1q_u8(query_u8[q_off + 48..].as_ptr()) };

        let x0 = vandq_u8(raw, m03);
        let x1 = vandq_u8(vshrq_n_u8::<2>(raw), m03);
        let x2 = vandq_u8(vshrq_n_u8::<4>(raw), m03);
        let x3 = vshrq_n_u8::<6>(raw);
        let e0 = vzip1q_u8(x0, x2);
        let e1 = vzip2q_u8(x0, x2);
        let o0 = vzip1q_u8(x1, x3);
        let o1 = vzip2q_u8(x1, x3);
        let c0 = vzip1q_u8(e0, o0);
        let c1 = vzip2q_u8(e0, o0);
        let c2 = vzip1q_u8(e1, o1);
        let c3 = vzip2q_u8(e1, o1);

        acc_dot = vpadalq_u16(acc_dot, vmull_u8(vget_low_u8(c0), vget_low_u8(q0)));
        acc_dot = vpadalq_u16(acc_dot, vmull_high_u8(c0, q0));
        acc_dot = vpadalq_u16(acc_dot, vmull_u8(vget_low_u8(c1), vget_low_u8(q1)));
        acc_dot = vpadalq_u16(acc_dot, vmull_high_u8(c1, q1));
        acc_dot = vpadalq_u16(acc_dot, vmull_u8(vget_low_u8(c2), vget_low_u8(q2)));
        acc_dot = vpadalq_u16(acc_dot, vmull_high_u8(c2, q2));
        acc_dot = vpadalq_u16(acc_dot, vmull_u8(vget_low_u8(c3), vget_low_u8(q3)));
        acc_dot = vpadalq_u16(acc_dot, vmull_high_u8(c3, q3));
        acc_sum16 = vpadalq_u8(acc_sum16, c0);
        acc_sum16 = vpadalq_u8(acc_sum16, c1);
        acc_sum16 = vpadalq_u8(acc_sum16, c2);
        acc_sum16 = vpadalq_u8(acc_sum16, c3);

        sum_flushes += 1;
        if sum_flushes == 1024 {
            acc_sum32 = vpadalq_u16(acc_sum32, acc_sum16);
            acc_sum16 = vdupq_n_u16(0);
            sum_flushes = 0;
        }
        dot_flushes += 1;
        if dot_flushes == 8192 {
            total_dot += u64::from(vaddvq_u32(acc_dot));
            total_sum += u64::from(vaddvq_u32(acc_sum32));
            acc_dot = vdupq_n_u32(0);
            acc_sum32 = vdupq_n_u32(0);
            dot_flushes = 0;
        }
    }

    acc_sum32 = vpadalq_u16(acc_sum32, acc_sum16);
    total_dot += u64::from(vaddvq_u32(acc_dot));
    total_sum += u64::from(vaddvq_u32(acc_sum32));
    let tail = dot_2bit_packed_u8_scalar(packed, query_u8, dim, full_blocks * 64);
    QuantDotAccum {
        dot: total_dot + tail.dot,
        sum_a: total_sum + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn sum_m512_i32(v: std::arch::x86_64::__m512i) -> i64 {
    let mut lanes = [0i32; 16];
    // SAFETY: `lanes` holds 64 bytes (`[i32; 16]`).
    unsafe {
        std::arch::x86_64::_mm512_storeu_si512(
            lanes.as_mut_ptr().cast::<std::arch::x86_64::__m512i>(),
            v,
        );
    }
    lanes.iter().map(|&x| i64::from(x)).sum()
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn sum_m256_i32(v: std::arch::x86_64::__m256i) -> i64 {
    let mut lanes = [0i32; 8];
    // SAFETY: `lanes` holds 32 bytes (`[i32; 8]`).
    unsafe {
        std::arch::x86_64::_mm256_storeu_si256(
            lanes.as_mut_ptr().cast::<std::arch::x86_64::__m256i>(),
            v,
        );
    }
    lanes.iter().map(|&x| i64::from(x)).sum()
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn sum_m256_u64(v: std::arch::x86_64::__m256i) -> u64 {
    let mut lanes = [0u64; 4];
    // SAFETY: `lanes` holds 32 bytes (`[u64; 4]`).
    unsafe {
        std::arch::x86_64::_mm256_storeu_si256(
            lanes.as_mut_ptr().cast::<std::arch::x86_64::__m256i>(),
            v,
        );
    }
    lanes.iter().sum()
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dot_u8_u8_with_sum_a_avx512_vnni(a: &[u8], b: &[u8]) -> QuantDotAccum {
    use std::arch::x86_64::{
        __m512i, _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_xor_si512,
    };

    let ones = _mm512_set1_epi8(1);
    let sign_flip = _mm512_set1_epi8(-128);
    let mut acc_signed = _mm512_setzero_si512();
    let mut acc_sum = _mm512_setzero_si512();
    let mut total_signed = 0i64;
    let mut total_sum = 0i64;

    let (a64, a_tail) = a.as_chunks::<64>();
    let (b64, b_tail) = b.as_chunks::<64>();
    let mut flushes = 0usize;
    for (ac, bc) in a64.iter().zip(b64.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 64]`.
        let va = unsafe { _mm512_loadu_si512(ac.as_ptr().cast::<__m512i>()) };
        // SAFETY: `bc` is a valid `&[u8; 64]`.
        let vb = unsafe { _mm512_loadu_si512(bc.as_ptr().cast::<__m512i>()) };
        let vb_s8 = _mm512_xor_si512(vb, sign_flip);
        acc_signed = _mm512_dpbusd_epi32(acc_signed, va, vb_s8);
        acc_sum = _mm512_dpbusd_epi32(acc_sum, va, ones);
        flushes += 1;
        if flushes == 4096 {
            // SAFETY: `avx512f,avx512vnni` enabled.
            total_signed += unsafe { sum_m512_i32(acc_signed) };
            // SAFETY: `avx512f,avx512vnni` enabled.
            total_sum += unsafe { sum_m512_i32(acc_sum) };
            acc_signed = _mm512_setzero_si512();
            acc_sum = _mm512_setzero_si512();
            flushes = 0;
        }
    }

    // SAFETY: `avx512f,avx512vnni` enabled.
    total_signed += unsafe { sum_m512_i32(acc_signed) };
    // SAFETY: `avx512f,avx512vnni` enabled.
    total_sum += unsafe { sum_m512_i32(acc_sum) };
    let dot = (i128::from(total_signed) + 128 * i128::from(total_sum)) as u64;
    let tail = dot_u8_u8_with_sum_a_scalar(a_tail, b_tail);
    QuantDotAccum {
        dot: dot + tail.dot,
        sum_a: total_sum as u64 + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dot_u8_i8_avx512_vnni(a: &[u8], b: &[i8]) -> i64 {
    use std::arch::x86_64::{
        __m512i, _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_setzero_si512,
    };

    let mut acc = _mm512_setzero_si512();
    let mut total = 0i64;
    let (a64, a_tail) = a.as_chunks::<64>();
    let (b64, b_tail) = b.as_chunks::<64>();
    let mut flushes = 0usize;
    for (ac, bc) in a64.iter().zip(b64.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 64]`.
        let va = unsafe { _mm512_loadu_si512(ac.as_ptr().cast::<__m512i>()) };
        // SAFETY: `bc` is a valid `&[i8; 64]`.
        let vb = unsafe { _mm512_loadu_si512(bc.as_ptr().cast::<__m512i>()) };
        acc = _mm512_dpbusd_epi32(acc, va, vb);
        flushes += 1;
        if flushes == 4096 {
            // SAFETY: `avx512f,avx512vnni` enabled.
            total += unsafe { sum_m512_i32(acc) };
            acc = _mm512_setzero_si512();
            flushes = 0;
        }
    }

    // SAFETY: `avx512f,avx512vnni` enabled.
    total += unsafe { sum_m512_i32(acc) };
    total + dot_u8_i8_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dot_4bit_packed_u8_avx512_vnni(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
) -> QuantDotAccum {
    use std::arch::x86_64::{
        __m256i, __m512i, _mm256_and_si256, _mm256_loadu_si256, _mm256_permute2x128_si256,
        _mm256_set1_epi8, _mm256_srli_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
        _mm512_castsi256_si512, _mm512_dpbusd_epi32, _mm512_inserti64x4, _mm512_loadu_si512,
        _mm512_set1_epi8, _mm512_setzero_si512, _mm512_xor_si512,
    };

    let m0f = _mm256_set1_epi8(0x0f);
    let ones = _mm512_set1_epi8(1);
    let sign_flip = _mm512_set1_epi8(-128);
    let mut acc_signed = _mm512_setzero_si512();
    let mut acc_sum = _mm512_setzero_si512();
    let mut total_signed = 0i64;
    let mut total_sum = 0i64;

    let full_blocks = dim / 64;
    let mut flushes = 0usize;
    for blk in 0..full_blocks {
        let p_off = blk * 32;
        let q_off = blk * 64;
        // SAFETY: `p_off + 32 <= packed.len()`.
        let raw = unsafe { _mm256_loadu_si256(packed[p_off..].as_ptr().cast::<__m256i>()) };
        // SAFETY: `q_off + 64 <= query_u8.len()`.
        let q = unsafe { _mm512_loadu_si512(query_u8[q_off..].as_ptr().cast::<__m512i>()) };

        let lo = _mm256_and_si256(raw, m0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m0f);
        let u_lo = _mm256_unpacklo_epi8(lo, hi);
        let u_hi = _mm256_unpackhi_epi8(lo, hi);
        let c0 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
        let c1 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
        let c512 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(c0), c1);

        let q_s8 = _mm512_xor_si512(q, sign_flip);
        acc_signed = _mm512_dpbusd_epi32(acc_signed, c512, q_s8);
        acc_sum = _mm512_dpbusd_epi32(acc_sum, c512, ones);
        flushes += 1;
        if flushes == 8192 {
            // SAFETY: `avx512f,avx512vnni` enabled.
            total_signed += unsafe { sum_m512_i32(acc_signed) };
            // SAFETY: `avx512f,avx512vnni` enabled.
            total_sum += unsafe { sum_m512_i32(acc_sum) };
            acc_signed = _mm512_setzero_si512();
            acc_sum = _mm512_setzero_si512();
            flushes = 0;
        }
    }

    // SAFETY: `avx512f,avx512vnni` enabled.
    total_signed += unsafe { sum_m512_i32(acc_signed) };
    // SAFETY: `avx512f,avx512vnni` enabled.
    total_sum += unsafe { sum_m512_i32(acc_sum) };
    let dot = (i128::from(total_signed) + 128 * i128::from(total_sum)) as u64;
    let tail = dot_4bit_packed_u8_scalar(packed, query_u8, dim, full_blocks * 64);
    QuantDotAccum {
        dot: dot + tail.dot,
        sum_a: total_sum as u64 + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn dot_2bit_packed_u8_avx512_vnni(
    packed: &[u8],
    query_u8: &[u8],
    dim: usize,
) -> QuantDotAccum {
    use std::arch::x86_64::{
        __m256i, __m512i, _mm256_and_si256, _mm256_loadu_si256, _mm256_permute2x128_si256,
        _mm256_set1_epi8, _mm256_srli_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
        _mm512_castsi256_si512, _mm512_dpbusd_epi32, _mm512_inserti64x4, _mm512_loadu_si512,
        _mm512_set1_epi8, _mm512_setzero_si512, _mm512_xor_si512,
    };

    let m03 = _mm256_set1_epi8(0x03);
    let ones = _mm512_set1_epi8(1);
    let sign_flip = _mm512_set1_epi8(-128);
    let mut acc_signed = _mm512_setzero_si512();
    let mut acc_sum = _mm512_setzero_si512();
    let mut total_signed = 0i64;
    let mut total_sum = 0i64;

    let full_blocks = dim / 128;
    let mut flushes = 0usize;
    for blk in 0..full_blocks {
        let p_off = blk * 32;
        let q_off = blk * 128;
        // SAFETY: `p_off + 32 <= packed.len()`.
        let raw = unsafe { _mm256_loadu_si256(packed[p_off..].as_ptr().cast::<__m256i>()) };
        // SAFETY: `q_off + 64 <= query_u8.len()`.
        let q_lo = unsafe { _mm512_loadu_si512(query_u8[q_off..].as_ptr().cast::<__m512i>()) };
        // SAFETY: `q_off + 128 <= query_u8.len()`.
        let q_hi = unsafe { _mm512_loadu_si512(query_u8[q_off + 64..].as_ptr().cast::<__m512i>()) };

        let x0 = _mm256_and_si256(raw, m03);
        let x1 = _mm256_and_si256(_mm256_srli_epi16::<2>(raw), m03);
        let x2 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m03);
        let x3 = _mm256_and_si256(_mm256_srli_epi16::<6>(raw), m03);

        let e_lo = _mm256_unpacklo_epi8(x0, x2);
        let e_hi = _mm256_unpackhi_epi8(x0, x2);
        let o_lo = _mm256_unpacklo_epi8(x1, x3);
        let o_hi = _mm256_unpackhi_epi8(x1, x3);

        let v01 = _mm256_unpacklo_epi8(e_lo, o_lo);
        let v23 = _mm256_unpackhi_epi8(e_lo, o_lo);
        let v45 = _mm256_unpacklo_epi8(e_hi, o_hi);
        let v67 = _mm256_unpackhi_epi8(e_hi, o_hi);

        let c0 = _mm256_permute2x128_si256::<0x20>(v01, v23);
        let c1 = _mm256_permute2x128_si256::<0x20>(v45, v67);
        let c2 = _mm256_permute2x128_si256::<0x31>(v01, v23);
        let c3 = _mm256_permute2x128_si256::<0x31>(v45, v67);

        let c_lo = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(c0), c1);
        let c_hi = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(c2), c3);

        acc_signed = _mm512_dpbusd_epi32(acc_signed, c_lo, _mm512_xor_si512(q_lo, sign_flip));
        acc_signed = _mm512_dpbusd_epi32(acc_signed, c_hi, _mm512_xor_si512(q_hi, sign_flip));
        acc_sum = _mm512_dpbusd_epi32(acc_sum, c_lo, ones);
        acc_sum = _mm512_dpbusd_epi32(acc_sum, c_hi, ones);
        flushes += 1;
        if flushes == 8192 {
            // SAFETY: `avx512f,avx512vnni` enabled.
            total_signed += unsafe { sum_m512_i32(acc_signed) };
            // SAFETY: `avx512f,avx512vnni` enabled.
            total_sum += unsafe { sum_m512_i32(acc_sum) };
            acc_signed = _mm512_setzero_si512();
            acc_sum = _mm512_setzero_si512();
            flushes = 0;
        }
    }

    // SAFETY: `avx512f,avx512vnni` enabled.
    total_signed += unsafe { sum_m512_i32(acc_signed) };
    // SAFETY: `avx512f,avx512vnni` enabled.
    total_sum += unsafe { sum_m512_i32(acc_sum) };
    let dot = (i128::from(total_signed) + 128 * i128::from(total_sum)) as u64;
    let tail = dot_2bit_packed_u8_scalar(packed, query_u8, dim, full_blocks * 128);
    QuantDotAccum {
        dot: dot + tail.dot,
        sum_a: total_sum as u64 + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_u8_with_sum_a_avx2(a: &[u8], b: &[u8]) -> QuantDotAccum {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_sad_epu8, _mm256_set1_epi8, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_srli_epi16, _mm256_xor_si256,
    };

    let zero = _mm256_setzero_si256();
    let m7f = _mm256_set1_epi8(0x7f);
    let m01 = _mm256_set1_epi8(0x01);
    let sign_flip = _mm256_set1_epi8(-128);
    let ones_i16 = _mm256_set1_epi16(1);

    let mut acc_lo = zero;
    let mut acc_hi = zero;
    let mut acc_sum = zero;
    let mut total_lo = 0i64;
    let mut total_hi = 0i64;

    let (a32, a_tail) = a.as_chunks::<32>();
    let (b32, b_tail) = b.as_chunks::<32>();
    let mut flushes = 0usize;
    for (ac, bc) in a32.iter().zip(b32.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 32]`.
        let va = unsafe { _mm256_loadu_si256(ac.as_ptr().cast::<__m256i>()) };
        // SAFETY: `bc` is a valid `&[u8; 32]`.
        let vb = unsafe { _mm256_loadu_si256(bc.as_ptr().cast::<__m256i>()) };

        // Exact non-saturating split: va = (va & 0x7f) + ((va >> 7) & 1) * 128.
        let va_lo = _mm256_and_si256(va, m7f);
        let va_hi = _mm256_and_si256(_mm256_srli_epi16::<7>(va), m01);
        let vb_s8 = _mm256_xor_si256(vb, sign_flip);

        let p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(va_lo, vb_s8), ones_i16);
        let p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(va_hi, vb_s8), ones_i16);
        acc_lo = _mm256_add_epi32(acc_lo, p_lo);
        acc_hi = _mm256_add_epi32(acc_hi, p_hi);
        acc_sum = _mm256_add_epi32(acc_sum, _mm256_sad_epu8(va, zero));

        flushes += 1;
        if flushes == 4096 {
            // SAFETY: `avx2` enabled.
            total_lo += unsafe { sum_m256_i32(acc_lo) };
            // SAFETY: `avx2` enabled.
            total_hi += unsafe { sum_m256_i32(acc_hi) };
            acc_lo = zero;
            acc_hi = zero;
            flushes = 0;
        }
    }

    // SAFETY: `avx2` enabled.
    total_lo += unsafe { sum_m256_i32(acc_lo) };
    // SAFETY: `avx2` enabled.
    total_hi += unsafe { sum_m256_i32(acc_hi) };
    // SAFETY: `avx2` enabled.
    let total_sum = unsafe { sum_m256_u64(acc_sum) };
    let total_signed = i128::from(total_lo) + (i128::from(total_hi) << 7);
    let dot = (total_signed + 128 * i128::from(total_sum)) as u64;
    let tail = dot_u8_u8_with_sum_a_scalar(a_tail, b_tail);
    QuantDotAccum {
        dot: dot + tail.dot,
        sum_a: total_sum + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i8_avx2(a: &[u8], b: &[i8]) -> i64 {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_loadu_si256, _mm256_madd_epi16,
        _mm256_maddubs_epi16, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256,
        _mm256_srli_epi16,
    };

    let zero = _mm256_setzero_si256();
    let m7f = _mm256_set1_epi8(0x7f);
    let m01 = _mm256_set1_epi8(0x01);
    let ones_i16 = _mm256_set1_epi16(1);

    let mut acc_lo = zero;
    let mut acc_hi = zero;
    let mut total_lo = 0i64;
    let mut total_hi = 0i64;

    let (a32, a_tail) = a.as_chunks::<32>();
    let (b32, b_tail) = b.as_chunks::<32>();
    let mut flushes = 0usize;
    for (ac, bc) in a32.iter().zip(b32.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 32]`.
        let va = unsafe { _mm256_loadu_si256(ac.as_ptr().cast::<__m256i>()) };
        // SAFETY: `bc` is a valid `&[i8; 32]`.
        let vb = unsafe { _mm256_loadu_si256(bc.as_ptr().cast::<__m256i>()) };

        let va_lo = _mm256_and_si256(va, m7f);
        let va_hi = _mm256_and_si256(_mm256_srli_epi16::<7>(va), m01);
        acc_lo = _mm256_add_epi32(
            acc_lo,
            _mm256_madd_epi16(_mm256_maddubs_epi16(va_lo, vb), ones_i16),
        );
        acc_hi = _mm256_add_epi32(
            acc_hi,
            _mm256_madd_epi16(_mm256_maddubs_epi16(va_hi, vb), ones_i16),
        );
        flushes += 1;
        if flushes == 4096 {
            // SAFETY: `avx2` enabled.
            total_lo += unsafe { sum_m256_i32(acc_lo) };
            // SAFETY: `avx2` enabled.
            total_hi += unsafe { sum_m256_i32(acc_hi) };
            acc_lo = zero;
            acc_hi = zero;
            flushes = 0;
        }
    }

    // SAFETY: `avx2` enabled.
    total_lo += unsafe { sum_m256_i32(acc_lo) };
    // SAFETY: `avx2` enabled.
    total_hi += unsafe { sum_m256_i32(acc_hi) };
    total_lo + (total_hi << 7) + dot_u8_i8_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_4bit_packed_u8_avx2(packed: &[u8], query_u8: &[u8], dim: usize) -> QuantDotAccum {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_permute2x128_si256, _mm256_sad_epu8,
        _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_srli_epi16,
        _mm256_unpackhi_epi8, _mm256_unpacklo_epi8, _mm256_xor_si256,
    };

    let zero = _mm256_setzero_si256();
    let m0f = _mm256_set1_epi8(0x0f);
    let sign_flip = _mm256_set1_epi8(-128);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc_signed = zero;
    let mut acc_sum = zero;
    let mut total_signed = 0i64;

    let full_blocks = dim / 64;
    let mut flushes = 0usize;
    for blk in 0..full_blocks {
        let p_off = blk * 32;
        let q_off = blk * 64;
        // SAFETY: `p_off + 32 <= packed.len()`.
        let raw = unsafe { _mm256_loadu_si256(packed[p_off..].as_ptr().cast::<__m256i>()) };
        // SAFETY: `q_off + 64 <= query_u8.len()`.
        let q0 = unsafe { _mm256_loadu_si256(query_u8[q_off..].as_ptr().cast::<__m256i>()) };
        // SAFETY: `q_off + 64 <= query_u8.len()`.
        let q1 = unsafe { _mm256_loadu_si256(query_u8[q_off + 32..].as_ptr().cast::<__m256i>()) };

        let lo = _mm256_and_si256(raw, m0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m0f);
        let u_lo = _mm256_unpacklo_epi8(lo, hi);
        let u_hi = _mm256_unpackhi_epi8(lo, hi);
        let c0 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
        let c1 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);

        let p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(c0, _mm256_xor_si256(q0, sign_flip)),
            ones_i16,
        );
        let p1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(c1, _mm256_xor_si256(q1, sign_flip)),
            ones_i16,
        );
        acc_signed = _mm256_add_epi32(acc_signed, _mm256_add_epi32(p0, p1));
        acc_sum = _mm256_add_epi64(
            acc_sum,
            _mm256_add_epi64(_mm256_sad_epu8(c0, zero), _mm256_sad_epu8(c1, zero)),
        );
        flushes += 1;
        if flushes == 8192 {
            // SAFETY: `avx2` enabled.
            total_signed += unsafe { sum_m256_i32(acc_signed) };
            acc_signed = zero;
            flushes = 0;
        }
    }

    // SAFETY: `avx2` enabled.
    total_signed += unsafe { sum_m256_i32(acc_signed) };
    // SAFETY: `avx2` enabled.
    let total_sum = unsafe { sum_m256_u64(acc_sum) };
    let dot = (i128::from(total_signed) + 128 * i128::from(total_sum)) as u64;
    let tail = dot_4bit_packed_u8_scalar(packed, query_u8, dim, full_blocks * 64);
    QuantDotAccum {
        dot: dot + tail.dot,
        sum_a: total_sum + tail.sum_a,
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_2bit_packed_u8_avx2(packed: &[u8], query_u8: &[u8], dim: usize) -> QuantDotAccum {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_permute2x128_si256, _mm256_sad_epu8,
        _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_srli_epi16,
        _mm256_unpackhi_epi8, _mm256_unpacklo_epi8, _mm256_xor_si256,
    };

    let zero = _mm256_setzero_si256();
    let m03 = _mm256_set1_epi8(0x03);
    let sign_flip = _mm256_set1_epi8(-128);
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc_signed = zero;
    let mut acc_sum = zero;
    let mut total_signed = 0i64;

    let full_blocks = dim / 128;
    let mut flushes = 0usize;
    for blk in 0..full_blocks {
        let p_off = blk * 32;
        let q_off = blk * 128;
        // SAFETY: `p_off + 32 <= packed.len()`.
        let raw = unsafe { _mm256_loadu_si256(packed[p_off..].as_ptr().cast::<__m256i>()) };
        // SAFETY: `q_off + 128 <= query_u8.len()`.
        let q0 = unsafe { _mm256_loadu_si256(query_u8[q_off..].as_ptr().cast::<__m256i>()) };
        // SAFETY: `q_off + 128 <= query_u8.len()`.
        let q1 = unsafe { _mm256_loadu_si256(query_u8[q_off + 32..].as_ptr().cast::<__m256i>()) };
        // SAFETY: `q_off + 128 <= query_u8.len()`.
        let q2 = unsafe { _mm256_loadu_si256(query_u8[q_off + 64..].as_ptr().cast::<__m256i>()) };
        // SAFETY: `q_off + 128 <= query_u8.len()`.
        let q3 = unsafe { _mm256_loadu_si256(query_u8[q_off + 96..].as_ptr().cast::<__m256i>()) };

        let x0 = _mm256_and_si256(raw, m03);
        let x1 = _mm256_and_si256(_mm256_srli_epi16::<2>(raw), m03);
        let x2 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m03);
        let x3 = _mm256_and_si256(_mm256_srli_epi16::<6>(raw), m03);

        let e_lo = _mm256_unpacklo_epi8(x0, x2);
        let e_hi = _mm256_unpackhi_epi8(x0, x2);
        let o_lo = _mm256_unpacklo_epi8(x1, x3);
        let o_hi = _mm256_unpackhi_epi8(x1, x3);

        let v01 = _mm256_unpacklo_epi8(e_lo, o_lo);
        let v23 = _mm256_unpackhi_epi8(e_lo, o_lo);
        let v45 = _mm256_unpacklo_epi8(e_hi, o_hi);
        let v67 = _mm256_unpackhi_epi8(e_hi, o_hi);

        let c0 = _mm256_permute2x128_si256::<0x20>(v01, v23);
        let c1 = _mm256_permute2x128_si256::<0x20>(v45, v67);
        let c2 = _mm256_permute2x128_si256::<0x31>(v01, v23);
        let c3 = _mm256_permute2x128_si256::<0x31>(v45, v67);

        let p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(c0, _mm256_xor_si256(q0, sign_flip)),
            ones_i16,
        );
        let p1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(c1, _mm256_xor_si256(q1, sign_flip)),
            ones_i16,
        );
        let p2 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(c2, _mm256_xor_si256(q2, sign_flip)),
            ones_i16,
        );
        let p3 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(c3, _mm256_xor_si256(q3, sign_flip)),
            ones_i16,
        );
        acc_signed = _mm256_add_epi32(
            acc_signed,
            _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)),
        );
        acc_sum = _mm256_add_epi64(
            acc_sum,
            _mm256_add_epi64(
                _mm256_add_epi64(_mm256_sad_epu8(c0, zero), _mm256_sad_epu8(c1, zero)),
                _mm256_add_epi64(_mm256_sad_epu8(c2, zero), _mm256_sad_epu8(c3, zero)),
            ),
        );
        flushes += 1;
        if flushes == 8192 {
            // SAFETY: `avx2` enabled.
            total_signed += unsafe { sum_m256_i32(acc_signed) };
            acc_signed = zero;
            flushes = 0;
        }
    }

    // SAFETY: `avx2` enabled.
    total_signed += unsafe { sum_m256_i32(acc_signed) };
    // SAFETY: `avx2` enabled.
    let total_sum = unsafe { sum_m256_u64(acc_sum) };
    let dot = (i128::from(total_signed) + 128 * i128::from(total_sum)) as u64;
    let tail = dot_2bit_packed_u8_scalar(packed, query_u8, dim, full_blocks * 128);
    QuantDotAccum {
        dot: dot + tail.dot,
        sum_a: total_sum + tail.sum_a,
    }
}
