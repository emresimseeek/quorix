#![allow(unsafe_code)]

//! SIMD exact distance kernels for FP32, FP16 (`u16` IEEE 754 binary16), and binary Hamming.
//!
//! Used for second-phase rescoring of top-`k` candidates and exact brute-force filtered k-NN.
//! Under Miri, only the portable scalar implementations run.

use std::fmt;

use quorix_common::SimdCaps;

use crate::f16::f16_bits_to_f32;
use crate::simd_bitplane::BitplaneBackend;

/// Selectable backend for exact FP32 and FP16 rescoring SIMD kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExactSimdBackend {
    /// x86-64 AVX-512F (16-lane `f32`, hardware `_mm512_cvtph_ps` for FP16).
    Avx512F,
    /// x86-64 AVX2 + FMA (8-lane `f32`, hardware F16C when available for FP16).
    Avx2Fma,
    /// AArch64 NEON (4-lane `f32`, hardware `vcvt_f32_f16` for FP16).
    Neon,
    /// Portable scalar fallback (also used unconditionally under Miri).
    Scalar,
}

impl ExactSimdBackend {
    /// Resolves the best exact rescoring backend allowed by `caps`.
    #[must_use]
    pub const fn resolve(caps: SimdCaps) -> Self {
        if caps.avx512f {
            Self::Avx512F
        } else if caps.avx2 {
            Self::Avx2Fma
        } else if caps.neon {
            Self::Neon
        } else {
            Self::Scalar
        }
    }

    /// Detects the best executable exact rescoring backend on the current host CPU.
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
                Self::Avx512F => std::arch::is_x86_feature_detected!("avx512f"),
                Self::Avx2Fma => {
                    std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                }
                Self::Neon => false,
                Self::Scalar => true,
            }
        }

        #[cfg(all(not(miri), target_arch = "aarch64"))]
        {
            match self {
                Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
                Self::Avx512F | Self::Avx2Fma => false,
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
        if matches!(preferred, Self::Avx512F) && caps.avx2 && Self::Avx2Fma.is_executable_on_host()
        {
            return Self::Avx2Fma;
        }
        if caps.neon && Self::Neon.is_executable_on_host() {
            return Self::Neon;
        }
        Self::Scalar
    }

    /// Canonical lowercase identifier for diagnostics and benchmarks.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512F => "avx512f",
            Self::Avx2Fma => "avx2_fma",
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }
}

impl fmt::Display for ExactSimdBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Exact FP32 inner product `⟨a, b⟩`.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot_f32_simd(a: &[f32], b: &[f32], backend: ExactSimdBackend) -> f32 {
    assert_eq!(a.len(), b.len(), "dot_f32_simd slices must have equal len");

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        ExactSimdBackend::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: Runtime check above confirmed `avx512f`.
            return unsafe { dot_f32_avx512(a, b) };
        }
        ExactSimdBackend::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma") =>
        {
            // SAFETY: Runtime check above confirmed `avx2` and `fma`.
            return unsafe { dot_f32_avx2_fma(a, b) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, ExactSimdBackend::Neon) && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { dot_f32_neon(a, b) };
    }

    let _ = backend;
    dot_f32_scalar(a, b)
}

/// Exact FP32 squared Euclidean distance `‖a - b‖²`.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn l2_squared_f32_simd(a: &[f32], b: &[f32], backend: ExactSimdBackend) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "l2_squared_f32_simd slices must have equal len"
    );

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        ExactSimdBackend::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: Runtime check above confirmed `avx512f`.
            return unsafe { l2_squared_f32_avx512(a, b) };
        }
        ExactSimdBackend::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma") =>
        {
            // SAFETY: Runtime check above confirmed `avx2` and `fma`.
            return unsafe { l2_squared_f32_avx2_fma(a, b) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, ExactSimdBackend::Neon) && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { l2_squared_f32_neon(a, b) };
    }

    let _ = backend;
    l2_squared_f32_scalar(a, b)
}

/// Exact FP32 Euclidean distance `‖a - b‖`.
#[must_use]
pub fn l2_f32_simd(a: &[f32], b: &[f32], backend: ExactSimdBackend) -> f32 {
    l2_squared_f32_simd(a, b, backend).max(0.0).sqrt()
}

/// Single-pass exact FP32 cosine similarity `⟨a, b⟩ / (‖a‖ ‖b‖)`.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn cosine_similarity_f32_simd(a: &[f32], b: &[f32], backend: ExactSimdBackend) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "cosine_similarity_f32_simd slices must have equal len"
    );

    let (dot, norm_a, norm_b) = cosine_accum_f32(a, b, backend);
    let denom = (norm_a * norm_b).sqrt();
    if denom <= 1.0e-20 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Single-pass exact FP32 cosine distance `1 - cosine_similarity`.
#[must_use]
pub fn cosine_distance_f32_simd(a: &[f32], b: &[f32], backend: ExactSimdBackend) -> f32 {
    1.0 - cosine_similarity_f32_simd(a, b, backend)
}

/// Exact FP32 query vs IEEE 754 binary16 vector inner product.
///
/// # Panics
/// Panics if `query.len() != vec_f16.len()`.
#[must_use]
pub fn dot_f32_f16_simd(query: &[f32], vec_f16: &[u16], backend: ExactSimdBackend) -> f32 {
    assert_eq!(
        query.len(),
        vec_f16.len(),
        "dot_f32_f16_simd slices must have equal len"
    );

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        ExactSimdBackend::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: Runtime check above confirmed `avx512f`.
            return unsafe { dot_f32_f16_avx512(query, vec_f16) };
        }
        ExactSimdBackend::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c") =>
        {
            // SAFETY: Runtime check above confirmed `avx2`, `fma`, and `f16c`.
            return unsafe { dot_f32_f16_avx2_fma_f16c(query, vec_f16) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, ExactSimdBackend::Neon) && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { dot_f32_f16_neon(query, vec_f16) };
    }

    let _ = backend;
    dot_f32_f16_scalar(query, vec_f16)
}

/// Exact FP32 query vs IEEE 754 binary16 vector squared L2 distance.
///
/// # Panics
/// Panics if `query.len() != vec_f16.len()`.
#[must_use]
pub fn l2_squared_f32_f16_simd(query: &[f32], vec_f16: &[u16], backend: ExactSimdBackend) -> f32 {
    assert_eq!(
        query.len(),
        vec_f16.len(),
        "l2_squared_f32_f16_simd slices must have equal len"
    );

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        ExactSimdBackend::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: Runtime check above confirmed `avx512f`.
            return unsafe { l2_squared_f32_f16_avx512(query, vec_f16) };
        }
        ExactSimdBackend::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c") =>
        {
            // SAFETY: Runtime check above confirmed `avx2`, `fma`, and `f16c`.
            return unsafe { l2_squared_f32_f16_avx2_fma_f16c(query, vec_f16) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, ExactSimdBackend::Neon) && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { l2_squared_f32_f16_neon(query, vec_f16) };
    }

    let _ = backend;
    l2_squared_f32_f16_scalar(query, vec_f16)
}

/// Single-pass exact FP32 query vs binary16 vector cosine similarity.
///
/// # Panics
/// Panics if `query.len() != vec_f16.len()`.
#[must_use]
pub fn cosine_similarity_f32_f16_simd(
    query: &[f32],
    vec_f16: &[u16],
    backend: ExactSimdBackend,
) -> f32 {
    assert_eq!(
        query.len(),
        vec_f16.len(),
        "cosine_similarity_f32_f16_simd slices must have equal len"
    );

    let (dot, norm_q, norm_v) = cosine_accum_f32_f16(query, vec_f16, backend);
    let denom = (norm_q * norm_v).sqrt();
    if denom <= 1.0e-20 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Exact binary16 vs binary16 inner product accumulated in FP32.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn dot_f16_f16_simd(a: &[u16], b: &[u16], backend: ExactSimdBackend) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "dot_f16_f16_simd slices must have equal len"
    );

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        ExactSimdBackend::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: Runtime check above confirmed `avx512f`.
            return unsafe { dot_f16_f16_avx512(a, b) };
        }
        ExactSimdBackend::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c") =>
        {
            // SAFETY: Runtime check above confirmed `avx2`, `fma`, and `f16c`.
            return unsafe { dot_f16_f16_avx2_fma_f16c(a, b) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, ExactSimdBackend::Neon) && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { dot_f16_f16_neon(a, b) };
    }

    let _ = backend;
    dot_f16_f16_scalar(a, b)
}

/// Exact binary16 vs binary16 squared L2 distance accumulated in FP32.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn l2_squared_f16_f16_simd(a: &[u16], b: &[u16], backend: ExactSimdBackend) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "l2_squared_f16_f16_simd slices must have equal len"
    );

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        ExactSimdBackend::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: Runtime check above confirmed `avx512f`.
            return unsafe { l2_squared_f16_f16_avx512(a, b) };
        }
        ExactSimdBackend::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c") =>
        {
            // SAFETY: Runtime check above confirmed `avx2`, `fma`, and `f16c`.
            return unsafe { l2_squared_f16_f16_avx2_fma_f16c(a, b) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, ExactSimdBackend::Neon) && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { l2_squared_f16_f16_neon(a, b) };
    }

    let _ = backend;
    l2_squared_f16_f16_scalar(a, b)
}

/// Exact binary Hamming distance `popcount(a ^ b)` across equal-length byte slices.
///
/// Reuses [`BitplaneBackend`] CPUID gating so `avx512vpopcntdq` is checked independently from
/// `avx512f`.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn hamming_distance_bytes(a: &[u8], b: &[u8], backend: BitplaneBackend) -> u32 {
    assert_eq!(
        a.len(),
        b.len(),
        "hamming_distance_bytes slices must have equal len"
    );

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        BitplaneBackend::Avx512Vpopcntdq
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vpopcntdq") =>
        {
            // SAFETY: Runtime check above confirmed both `avx512f` and `avx512vpopcntdq`.
            return unsafe { hamming_avx512(a, b) };
        }
        BitplaneBackend::Avx2HarleySeal if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: Runtime check above confirmed `avx2`.
            return unsafe { hamming_avx2(a, b) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, BitplaneBackend::NeonVcnt)
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { hamming_neon(a, b) };
    }

    let _ = backend;
    hamming_scalar(a, b)
}

fn cosine_accum_f32(a: &[f32], b: &[f32], backend: ExactSimdBackend) -> (f32, f32, f32) {
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        ExactSimdBackend::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: Runtime check above confirmed `avx512f`.
            return unsafe { cosine_accum_f32_avx512(a, b) };
        }
        ExactSimdBackend::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma") =>
        {
            // SAFETY: Runtime check above confirmed `avx2` and `fma`.
            return unsafe { cosine_accum_f32_avx2_fma(a, b) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, ExactSimdBackend::Neon) && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { cosine_accum_f32_neon(a, b) };
    }

    let _ = backend;
    cosine_accum_f32_scalar(a, b)
}

fn cosine_accum_f32_f16(
    query: &[f32],
    vec_f16: &[u16],
    backend: ExactSimdBackend,
) -> (f32, f32, f32) {
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        ExactSimdBackend::Avx512F if std::arch::is_x86_feature_detected!("avx512f") => {
            // SAFETY: Runtime check above confirmed `avx512f`.
            return unsafe { cosine_accum_f32_f16_avx512(query, vec_f16) };
        }
        ExactSimdBackend::Avx2Fma
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c") =>
        {
            // SAFETY: Runtime check above confirmed `avx2`, `fma`, and `f16c`.
            return unsafe { cosine_accum_f32_f16_avx2_fma_f16c(query, vec_f16) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, ExactSimdBackend::Neon) && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { cosine_accum_f32_f16_neon(query, vec_f16) };
    }

    let _ = backend;
    cosine_accum_f32_f16_scalar(query, vec_f16)
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn l2_squared_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

#[inline]
fn cosine_accum_f32_scalar(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    (dot, na, nb)
}

#[inline]
fn dot_f32_f16_scalar(query: &[f32], vec_f16: &[u16]) -> f32 {
    query
        .iter()
        .zip(vec_f16.iter())
        .map(|(&q, &h)| q * f16_bits_to_f32(h))
        .sum()
}

#[inline]
fn l2_squared_f32_f16_scalar(query: &[f32], vec_f16: &[u16]) -> f32 {
    query
        .iter()
        .zip(vec_f16.iter())
        .map(|(&q, &h)| {
            let d = q - f16_bits_to_f32(h);
            d * d
        })
        .sum()
}

#[inline]
fn cosine_accum_f32_f16_scalar(query: &[f32], vec_f16: &[u16]) -> (f32, f32, f32) {
    let mut dot = 0.0f32;
    let mut nq = 0.0f32;
    let mut nv = 0.0f32;
    for (&q, &h) in query.iter().zip(vec_f16.iter()) {
        let v = f16_bits_to_f32(h);
        dot += q * v;
        nq += q * q;
        nv += v * v;
    }
    (dot, nq, nv)
}

#[inline]
fn dot_f16_f16_scalar(a: &[u16], b: &[u16]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f16_bits_to_f32(x) * f16_bits_to_f32(y))
        .sum()
}

#[inline]
fn l2_squared_f16_f16_scalar(a: &[u16], b: &[u16]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f16_bits_to_f32(x) - f16_bits_to_f32(y);
            d * d
        })
        .sum()
}

#[inline]
fn hamming_scalar(a: &[u8], b: &[u8]) -> u32 {
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    let mut sum = 0u32;
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        sum += (u64::from_ne_bytes(*ac) ^ u64::from_ne_bytes(*bc)).count_ones();
    }
    for (&av, &bv) in a_tail.iter().zip(b_tail.iter()) {
        sum += (av ^ bv).count_ones();
    }
    sum
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let (a16, a_rem) = a.as_chunks::<16>();
    let (b16, b_rem) = b.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac[0..4]` is in-bounds of valid `&[f32; 16]`.
        let va0 = unsafe { vld1q_f32(ac.as_ptr()) };
        // SAFETY: `ac[4..8]` is in-bounds.
        let va1 = unsafe { vld1q_f32(ac[4..].as_ptr()) };
        // SAFETY: `ac[8..12]` is in-bounds.
        let va2 = unsafe { vld1q_f32(ac[8..].as_ptr()) };
        // SAFETY: `ac[12..16]` is in-bounds.
        let va3 = unsafe { vld1q_f32(ac[12..].as_ptr()) };

        // SAFETY: `bc[0..4]` is in-bounds.
        let vb0 = unsafe { vld1q_f32(bc.as_ptr()) };
        // SAFETY: `bc[4..8]` is in-bounds.
        let vb1 = unsafe { vld1q_f32(bc[4..].as_ptr()) };
        // SAFETY: `bc[8..12]` is in-bounds.
        let vb2 = unsafe { vld1q_f32(bc[8..].as_ptr()) };
        // SAFETY: `bc[12..16]` is in-bounds.
        let vb3 = unsafe { vld1q_f32(bc[12..].as_ptr()) };

        acc0 = vfmaq_f32(acc0, va0, vb0);
        acc1 = vfmaq_f32(acc1, va1, vb1);
        acc2 = vfmaq_f32(acc2, va2, vb2);
        acc3 = vfmaq_f32(acc3, va3, vb3);
    }

    let (a4, a_tail) = a_rem.as_chunks::<4>();
    let (b4, b_tail) = b_rem.as_chunks::<4>();
    for (ac, bc) in a4.iter().zip(b4.iter()) {
        // SAFETY: `ac` is a valid `&[f32; 4]`.
        let va = unsafe { vld1q_f32(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[f32; 4]`.
        let vb = unsafe { vld1q_f32(bc.as_ptr()) };
        acc0 = vfmaq_f32(acc0, va, vb);
    }

    let sum_vec = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    vaddvq_f32(sum_vec) + dot_f32_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn l2_squared_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32, vsubq_f32};

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let (a16, a_rem) = a.as_chunks::<16>();
    let (b16, b_rem) = b.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac[0..4]` is in-bounds.
        let d0 = vsubq_f32(unsafe { vld1q_f32(ac.as_ptr()) }, unsafe {
            vld1q_f32(bc.as_ptr())
        });
        // SAFETY: `ac[4..8]` and `bc[4..8]` are in-bounds.
        let va1 = unsafe { vld1q_f32(ac[4..].as_ptr()) };
        // SAFETY: `bc[4..8]` is in-bounds.
        let vb1 = unsafe { vld1q_f32(bc[4..].as_ptr()) };
        let d1 = vsubq_f32(va1, vb1);
        // SAFETY: `ac[8..12]` is in-bounds.
        let va2 = unsafe { vld1q_f32(ac[8..].as_ptr()) };
        // SAFETY: `bc[8..12]` is in-bounds.
        let vb2 = unsafe { vld1q_f32(bc[8..].as_ptr()) };
        let d2 = vsubq_f32(va2, vb2);
        // SAFETY: `ac[12..16]` is in-bounds.
        let va3 = unsafe { vld1q_f32(ac[12..].as_ptr()) };
        // SAFETY: `bc[12..16]` is in-bounds.
        let vb3 = unsafe { vld1q_f32(bc[12..].as_ptr()) };
        let d3 = vsubq_f32(va3, vb3);

        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
        acc2 = vfmaq_f32(acc2, d2, d2);
        acc3 = vfmaq_f32(acc3, d3, d3);
    }

    let (a4, a_tail) = a_rem.as_chunks::<4>();
    let (b4, b_tail) = b_rem.as_chunks::<4>();
    for (ac, bc) in a4.iter().zip(b4.iter()) {
        // SAFETY: `ac` is a valid `&[f32; 4]`.
        let va = unsafe { vld1q_f32(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[f32; 4]`.
        let vb = unsafe { vld1q_f32(bc.as_ptr()) };
        let d = vsubq_f32(va, vb);
        acc0 = vfmaq_f32(acc0, d, d);
    }

    let sum_vec = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    vaddvq_f32(sum_vec) + l2_squared_f32_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn cosine_accum_f32_neon(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let mut d0 = vdupq_n_f32(0.0);
    let mut d1 = vdupq_n_f32(0.0);
    let mut na0 = vdupq_n_f32(0.0);
    let mut na1 = vdupq_n_f32(0.0);
    let mut nb0 = vdupq_n_f32(0.0);
    let mut nb1 = vdupq_n_f32(0.0);

    let (a8, a_rem) = a.as_chunks::<8>();
    let (b8, b_rem) = b.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        // SAFETY: `ac[0..4]` is in-bounds.
        let va0 = unsafe { vld1q_f32(ac.as_ptr()) };
        // SAFETY: `ac[4..8]` is in-bounds.
        let va1 = unsafe { vld1q_f32(ac[4..].as_ptr()) };
        // SAFETY: `bc[0..4]` is in-bounds.
        let vb0 = unsafe { vld1q_f32(bc.as_ptr()) };
        // SAFETY: `bc[4..8]` is in-bounds.
        let vb1 = unsafe { vld1q_f32(bc[4..].as_ptr()) };

        d0 = vfmaq_f32(d0, va0, vb0);
        d1 = vfmaq_f32(d1, va1, vb1);
        na0 = vfmaq_f32(na0, va0, va0);
        na1 = vfmaq_f32(na1, va1, va1);
        nb0 = vfmaq_f32(nb0, vb0, vb0);
        nb1 = vfmaq_f32(nb1, vb1, vb1);
    }

    let (a4, a_tail) = a_rem.as_chunks::<4>();
    let (b4, b_tail) = b_rem.as_chunks::<4>();
    for (ac, bc) in a4.iter().zip(b4.iter()) {
        // SAFETY: `ac` is a valid `&[f32; 4]`.
        let va = unsafe { vld1q_f32(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[f32; 4]`.
        let vb = unsafe { vld1q_f32(bc.as_ptr()) };
        d0 = vfmaq_f32(d0, va, vb);
        na0 = vfmaq_f32(na0, va, va);
        nb0 = vfmaq_f32(nb0, vb, vb);
    }

    let (td, tna, tnb) = cosine_accum_f32_scalar(a_tail, b_tail);
    (
        vaddvq_f32(vaddq_f32(d0, d1)) + td,
        vaddvq_f32(vaddq_f32(na0, na1)) + tna,
        vaddvq_f32(vaddq_f32(nb0, nb1)) + tnb,
    )
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_f16_neon(query: &[f32], vec_f16: &[u16]) -> f32 {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_f32, vfmaq_f32,
        vget_low_u16, vld1q_f32, vld1q_u16, vreinterpret_f16_u16, vreinterpretq_f16_u16,
    };

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let (q16, q_rem) = query.as_chunks::<16>();
    let (h16, h_rem) = vec_f16.as_chunks::<16>();
    for (qc, hc) in q16.iter().zip(h16.iter()) {
        // SAFETY: `hc[0..8]` is in-bounds of valid `&[u16; 16]`.
        let raw0 = unsafe { vld1q_u16(hc.as_ptr()) };
        // SAFETY: `hc[8..16]` is in-bounds.
        let raw1 = unsafe { vld1q_u16(hc[8..].as_ptr()) };
        let v0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw0)));
        let v1 = vcvt_high_f32_f16(vreinterpretq_f16_u16(raw0));
        let v2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw1)));
        let v3 = vcvt_high_f32_f16(vreinterpretq_f16_u16(raw1));

        // SAFETY: `qc[0..4]` is in-bounds.
        let qv0 = unsafe { vld1q_f32(qc.as_ptr()) };
        // SAFETY: `qc[4..8]` is in-bounds.
        let qv1 = unsafe { vld1q_f32(qc[4..].as_ptr()) };
        // SAFETY: `qc[8..12]` is in-bounds.
        let qv2 = unsafe { vld1q_f32(qc[8..].as_ptr()) };
        // SAFETY: `qc[12..16]` is in-bounds.
        let qv3 = unsafe { vld1q_f32(qc[12..].as_ptr()) };

        acc0 = vfmaq_f32(acc0, qv0, v0);
        acc1 = vfmaq_f32(acc1, qv1, v1);
        acc2 = vfmaq_f32(acc2, qv2, v2);
        acc3 = vfmaq_f32(acc3, qv3, v3);
    }

    let (q8, q_tail) = q_rem.as_chunks::<8>();
    let (h8, h_tail) = h_rem.as_chunks::<8>();
    for (qc, hc) in q8.iter().zip(h8.iter()) {
        // SAFETY: `hc` is a valid `&[u16; 8]`.
        let raw = unsafe { vld1q_u16(hc.as_ptr()) };
        let v0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw)));
        let v1 = vcvt_high_f32_f16(vreinterpretq_f16_u16(raw));
        // SAFETY: `qc[0..4]` is in-bounds.
        let qv0 = unsafe { vld1q_f32(qc.as_ptr()) };
        // SAFETY: `qc[4..8]` is in-bounds.
        let qv1 = unsafe { vld1q_f32(qc[4..].as_ptr()) };
        acc0 = vfmaq_f32(acc0, qv0, v0);
        acc1 = vfmaq_f32(acc1, qv1, v1);
    }

    let sum_vec = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    vaddvq_f32(sum_vec) + dot_f32_f16_scalar(q_tail, h_tail)
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn l2_squared_f32_f16_neon(query: &[f32], vec_f16: &[u16]) -> f32 {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_f32, vfmaq_f32,
        vget_low_u16, vld1q_f32, vld1q_u16, vreinterpret_f16_u16, vreinterpretq_f16_u16, vsubq_f32,
    };

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    let (q16, q_rem) = query.as_chunks::<16>();
    let (h16, h_rem) = vec_f16.as_chunks::<16>();
    for (qc, hc) in q16.iter().zip(h16.iter()) {
        // SAFETY: `hc[0..8]` is in-bounds.
        let raw0 = unsafe { vld1q_u16(hc.as_ptr()) };
        // SAFETY: `hc[8..16]` is in-bounds.
        let raw1 = unsafe { vld1q_u16(hc[8..].as_ptr()) };
        let v0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw0)));
        let v1 = vcvt_high_f32_f16(vreinterpretq_f16_u16(raw0));
        let v2 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw1)));
        let v3 = vcvt_high_f32_f16(vreinterpretq_f16_u16(raw1));

        // SAFETY: `qc[0..4]` is in-bounds.
        let qv0 = unsafe { vld1q_f32(qc.as_ptr()) };
        // SAFETY: `qc[4..8]` is in-bounds.
        let qv1 = unsafe { vld1q_f32(qc[4..].as_ptr()) };
        // SAFETY: `qc[8..12]` is in-bounds.
        let qv2 = unsafe { vld1q_f32(qc[8..].as_ptr()) };
        // SAFETY: `qc[12..16]` is in-bounds.
        let qv3 = unsafe { vld1q_f32(qc[12..].as_ptr()) };

        let d0 = vsubq_f32(qv0, v0);
        let d1 = vsubq_f32(qv1, v1);
        let d2 = vsubq_f32(qv2, v2);
        let d3 = vsubq_f32(qv3, v3);
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
        acc2 = vfmaq_f32(acc2, d2, d2);
        acc3 = vfmaq_f32(acc3, d3, d3);
    }

    let (q8, q_tail) = q_rem.as_chunks::<8>();
    let (h8, h_tail) = h_rem.as_chunks::<8>();
    for (qc, hc) in q8.iter().zip(h8.iter()) {
        // SAFETY: `hc` is a valid `&[u16; 8]`.
        let raw = unsafe { vld1q_u16(hc.as_ptr()) };
        let v0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw)));
        let v1 = vcvt_high_f32_f16(vreinterpretq_f16_u16(raw));
        // SAFETY: `qc[0..4]` is in-bounds.
        let qv0 = unsafe { vld1q_f32(qc.as_ptr()) };
        // SAFETY: `qc[4..8]` is in-bounds.
        let qv1 = unsafe { vld1q_f32(qc[4..].as_ptr()) };
        let d0 = vsubq_f32(qv0, v0);
        let d1 = vsubq_f32(qv1, v1);
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }

    let sum_vec = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    vaddvq_f32(sum_vec) + l2_squared_f32_f16_scalar(q_tail, h_tail)
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn cosine_accum_f32_f16_neon(query: &[f32], vec_f16: &[u16]) -> (f32, f32, f32) {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_f32, vfmaq_f32,
        vget_low_u16, vld1q_f32, vld1q_u16, vreinterpret_f16_u16, vreinterpretq_f16_u16,
    };

    let mut d0 = vdupq_n_f32(0.0);
    let mut d1 = vdupq_n_f32(0.0);
    let mut nq0 = vdupq_n_f32(0.0);
    let mut nq1 = vdupq_n_f32(0.0);
    let mut nv0 = vdupq_n_f32(0.0);
    let mut nv1 = vdupq_n_f32(0.0);

    let (q8, q_tail) = query.as_chunks::<8>();
    let (h8, h_tail) = vec_f16.as_chunks::<8>();
    for (qc, hc) in q8.iter().zip(h8.iter()) {
        // SAFETY: `hc` is a valid `&[u16; 8]`.
        let raw = unsafe { vld1q_u16(hc.as_ptr()) };
        let v0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw)));
        let v1 = vcvt_high_f32_f16(vreinterpretq_f16_u16(raw));
        // SAFETY: `qc[0..4]` is in-bounds.
        let qv0 = unsafe { vld1q_f32(qc.as_ptr()) };
        // SAFETY: `qc[4..8]` is in-bounds.
        let qv1 = unsafe { vld1q_f32(qc[4..].as_ptr()) };

        d0 = vfmaq_f32(d0, qv0, v0);
        d1 = vfmaq_f32(d1, qv1, v1);
        nq0 = vfmaq_f32(nq0, qv0, qv0);
        nq1 = vfmaq_f32(nq1, qv1, qv1);
        nv0 = vfmaq_f32(nv0, v0, v0);
        nv1 = vfmaq_f32(nv1, v1, v1);
    }

    let (td, tnq, tnv) = cosine_accum_f32_f16_scalar(q_tail, h_tail);
    (
        vaddvq_f32(vaddq_f32(d0, d1)) + td,
        vaddvq_f32(vaddq_f32(nq0, nq1)) + tnq,
        vaddvq_f32(vaddq_f32(nv0, nv1)) + tnv,
    )
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_f16_f16_neon(a: &[u16], b: &[u16]) -> f32 {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_f32, vfmaq_f32,
        vget_low_u16, vld1q_u16, vreinterpret_f16_u16, vreinterpretq_f16_u16,
    };

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        // SAFETY: `ac` is a valid `&[u16; 8]`.
        let ra = unsafe { vld1q_u16(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[u16; 8]`.
        let rb = unsafe { vld1q_u16(bc.as_ptr()) };
        let a0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(ra)));
        let a1 = vcvt_high_f32_f16(vreinterpretq_f16_u16(ra));
        let b0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(rb)));
        let b1 = vcvt_high_f32_f16(vreinterpretq_f16_u16(rb));
        acc0 = vfmaq_f32(acc0, a0, b0);
        acc1 = vfmaq_f32(acc1, a1, b1);
    }
    vaddvq_f32(vaddq_f32(acc0, acc1)) + dot_f16_f16_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn l2_squared_f16_f16_neon(a: &[u16], b: &[u16]) -> f32 {
    use std::arch::aarch64::{
        vaddq_f32, vaddvq_f32, vcvt_f32_f16, vcvt_high_f32_f16, vdupq_n_f32, vfmaq_f32,
        vget_low_u16, vld1q_u16, vreinterpret_f16_u16, vreinterpretq_f16_u16, vsubq_f32,
    };

    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        // SAFETY: `ac` is a valid `&[u16; 8]`.
        let ra = unsafe { vld1q_u16(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[u16; 8]`.
        let rb = unsafe { vld1q_u16(bc.as_ptr()) };
        let d0 = vsubq_f32(
            vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(ra))),
            vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(rb))),
        );
        let d1 = vsubq_f32(
            vcvt_high_f32_f16(vreinterpretq_f16_u16(ra)),
            vcvt_high_f32_f16(vreinterpretq_f16_u16(rb)),
        );
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }
    vaddvq_f32(vaddq_f32(acc0, acc1)) + l2_squared_f16_f16_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn hamming_neon(a: &[u8], b: &[u8]) -> u32 {
    use std::arch::aarch64::{
        vaddlvq_u32, vaddq_u8, vcntq_u8, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, veorq_u8, vld1q_u8,
        vpadalq_u8, vpadalq_u16,
    };

    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    let mut acc32 = vdupq_n_u32(0);
    let mut acc16 = vdupq_n_u16(0);
    let mut batch_count = 0usize;
    let mut i = 0usize;

    while i + 16 <= a16.len() {
        let mut acc8 = vdupq_n_u8(0);
        for offset in 0..16 {
            let idx = i + offset;
            // SAFETY: `a16[idx]` is a valid `&[u8; 16]`.
            let va = unsafe { vld1q_u8(a16[idx].as_ptr()) };
            // SAFETY: `b16[idx]` is a valid `&[u8; 16]`.
            let vb = unsafe { vld1q_u8(b16[idx].as_ptr()) };
            acc8 = vaddq_u8(acc8, vcntq_u8(veorq_u8(va, vb)));
        }
        acc16 = vpadalq_u8(acc16, acc8);
        batch_count += 1;
        if batch_count == 128 {
            acc32 = vpadalq_u16(acc32, acc16);
            acc16 = vdupq_n_u16(0);
            batch_count = 0;
        }
        i += 16;
    }

    if i < a16.len() {
        let mut acc8 = vdupq_n_u8(0);
        while i < a16.len() {
            // SAFETY: `a16[i]` is a valid `&[u8; 16]`.
            let va = unsafe { vld1q_u8(a16[i].as_ptr()) };
            // SAFETY: `b16[i]` is a valid `&[u8; 16]`.
            let vb = unsafe { vld1q_u8(b16[i].as_ptr()) };
            acc8 = vaddq_u8(acc8, vcntq_u8(veorq_u8(va, vb)));
            i += 1;
        }
        acc16 = vpadalq_u8(acc16, acc8);
    }

    acc32 = vpadalq_u16(acc32, acc16);
    let mut sum = vaddlvq_u32(acc32) as u32;
    for (&av, &bv) in a_tail.iter().zip(b_tail.iter()) {
        sum += (av ^ bv).count_ones();
    }
    sum
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn sum_m512_ps(v: std::arch::x86_64::__m512) -> f32 {
    let mut lanes = [0.0f32; 16];
    // SAFETY: `lanes` holds 64 bytes (`[f32; 16]`).
    unsafe {
        std::arch::x86_64::_mm512_storeu_ps(lanes.as_mut_ptr(), v);
    }
    lanes.iter().sum()
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn sum_m256_ps(v: std::arch::x86_64::__m256) -> f32 {
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` holds 32 bytes (`[f32; 8]`).
    unsafe {
        std::arch::x86_64::_mm256_storeu_ps(lanes.as_mut_ptr(), v);
    }
    lanes.iter().sum()
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_setzero_ps};
    let mut acc = _mm512_setzero_ps();
    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac` is a valid `&[f32; 16]`.
        let va = unsafe { _mm512_loadu_ps(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[f32; 16]`.
        let vb = unsafe { _mm512_loadu_ps(bc.as_ptr()) };
        acc = _mm512_fmadd_ps(va, vb, acc);
    }
    // SAFETY: `avx512f` enabled.
    unsafe { sum_m512_ps(acc) + dot_f32_scalar(a_tail, b_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_setzero_ps, _mm512_sub_ps};
    let mut acc = _mm512_setzero_ps();
    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac` is a valid `&[f32; 16]`.
        let va = unsafe { _mm512_loadu_ps(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[f32; 16]`.
        let vb = unsafe { _mm512_loadu_ps(bc.as_ptr()) };
        let d = _mm512_sub_ps(va, vb);
        acc = _mm512_fmadd_ps(d, d, acc);
    }
    // SAFETY: `avx512f` enabled.
    unsafe { sum_m512_ps(acc) + l2_squared_f32_scalar(a_tail, b_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn cosine_accum_f32_avx512(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    use std::arch::x86_64::{_mm512_fmadd_ps, _mm512_loadu_ps, _mm512_setzero_ps};
    let mut dot = _mm512_setzero_ps();
    let mut na = _mm512_setzero_ps();
    let mut nb = _mm512_setzero_ps();
    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac` is a valid `&[f32; 16]`.
        let va = unsafe { _mm512_loadu_ps(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[f32; 16]`.
        let vb = unsafe { _mm512_loadu_ps(bc.as_ptr()) };
        dot = _mm512_fmadd_ps(va, vb, dot);
        na = _mm512_fmadd_ps(va, va, na);
        nb = _mm512_fmadd_ps(vb, vb, nb);
    }
    let (td, tna, tnb) = cosine_accum_f32_scalar(a_tail, b_tail);
    // SAFETY: `avx512f` enabled.
    let dot = unsafe { sum_m512_ps(dot) };
    // SAFETY: `avx512f` enabled.
    let na = unsafe { sum_m512_ps(na) };
    // SAFETY: `avx512f` enabled.
    let nb = unsafe { sum_m512_ps(nb) };
    (dot + td, na + tna, nb + tnb)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_f16_avx512(query: &[f32], vec_f16: &[u16]) -> f32 {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_setzero_ps,
    };
    let mut acc = _mm512_setzero_ps();
    let (q16, q_tail) = query.as_chunks::<16>();
    let (h16, h_tail) = vec_f16.as_chunks::<16>();
    for (qc, hc) in q16.iter().zip(h16.iter()) {
        // SAFETY: `qc` is a valid `&[f32; 16]`.
        let qv = unsafe { _mm512_loadu_ps(qc.as_ptr()) };
        // SAFETY: `hc` is a valid `&[u16; 16]` (32 bytes).
        let raw = unsafe { _mm256_loadu_si256(hc.as_ptr().cast::<__m256i>()) };
        acc = _mm512_fmadd_ps(qv, _mm512_cvtph_ps(raw), acc);
    }
    // SAFETY: `avx512f` enabled.
    unsafe { sum_m512_ps(acc) + dot_f32_f16_scalar(q_tail, h_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_f32_f16_avx512(query: &[f32], vec_f16: &[u16]) -> f32 {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_setzero_ps, _mm512_sub_ps,
    };
    let mut acc = _mm512_setzero_ps();
    let (q16, q_tail) = query.as_chunks::<16>();
    let (h16, h_tail) = vec_f16.as_chunks::<16>();
    for (qc, hc) in q16.iter().zip(h16.iter()) {
        // SAFETY: `qc` is a valid `&[f32; 16]`.
        let qv = unsafe { _mm512_loadu_ps(qc.as_ptr()) };
        // SAFETY: `hc` is a valid `&[u16; 16]` (32 bytes).
        let raw = unsafe { _mm256_loadu_si256(hc.as_ptr().cast::<__m256i>()) };
        let d = _mm512_sub_ps(qv, _mm512_cvtph_ps(raw));
        acc = _mm512_fmadd_ps(d, d, acc);
    }
    // SAFETY: `avx512f` enabled.
    unsafe { sum_m512_ps(acc) + l2_squared_f32_f16_scalar(q_tail, h_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn cosine_accum_f32_f16_avx512(query: &[f32], vec_f16: &[u16]) -> (f32, f32, f32) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_setzero_ps,
    };
    let mut dot = _mm512_setzero_ps();
    let mut nq = _mm512_setzero_ps();
    let mut nv = _mm512_setzero_ps();
    let (q16, q_tail) = query.as_chunks::<16>();
    let (h16, h_tail) = vec_f16.as_chunks::<16>();
    for (qc, hc) in q16.iter().zip(h16.iter()) {
        // SAFETY: `qc` is a valid `&[f32; 16]`.
        let qv = unsafe { _mm512_loadu_ps(qc.as_ptr()) };
        // SAFETY: `hc` is a valid `&[u16; 16]` (32 bytes).
        let raw = unsafe { _mm256_loadu_si256(hc.as_ptr().cast::<__m256i>()) };
        let vv = _mm512_cvtph_ps(raw);
        dot = _mm512_fmadd_ps(qv, vv, dot);
        nq = _mm512_fmadd_ps(qv, qv, nq);
        nv = _mm512_fmadd_ps(vv, vv, nv);
    }
    let (td, tnq, tnv) = cosine_accum_f32_f16_scalar(q_tail, h_tail);
    // SAFETY: `avx512f` enabled.
    let dot = unsafe { sum_m512_ps(dot) };
    // SAFETY: `avx512f` enabled.
    let nq = unsafe { sum_m512_ps(nq) };
    // SAFETY: `avx512f` enabled.
    let nv = unsafe { sum_m512_ps(nv) };
    (dot + td, nq + tnq, nv + tnv)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f16_f16_avx512(a: &[u16], b: &[u16]) -> f32 {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_setzero_ps,
    };
    let mut acc = _mm512_setzero_ps();
    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac` is a valid `&[u16; 16]`.
        let ra = unsafe { _mm256_loadu_si256(ac.as_ptr().cast::<__m256i>()) };
        // SAFETY: `bc` is a valid `&[u16; 16]`.
        let rb = unsafe { _mm256_loadu_si256(bc.as_ptr().cast::<__m256i>()) };
        acc = _mm512_fmadd_ps(_mm512_cvtph_ps(ra), _mm512_cvtph_ps(rb), acc);
    }
    // SAFETY: `avx512f` enabled.
    unsafe { sum_m512_ps(acc) + dot_f16_f16_scalar(a_tail, b_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn l2_squared_f16_f16_avx512(a: &[u16], b: &[u16]) -> f32 {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm512_cvtph_ps, _mm512_fmadd_ps, _mm512_setzero_ps,
        _mm512_sub_ps,
    };
    let mut acc = _mm512_setzero_ps();
    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    for (ac, bc) in a16.iter().zip(b16.iter()) {
        // SAFETY: `ac` is a valid `&[u16; 16]`.
        let ra = unsafe { _mm256_loadu_si256(ac.as_ptr().cast::<__m256i>()) };
        // SAFETY: `bc` is a valid `&[u16; 16]`.
        let rb = unsafe { _mm256_loadu_si256(bc.as_ptr().cast::<__m256i>()) };
        let d = _mm512_sub_ps(_mm512_cvtph_ps(ra), _mm512_cvtph_ps(rb));
        acc = _mm512_fmadd_ps(d, d, acc);
    }
    // SAFETY: `avx512f` enabled.
    unsafe { sum_m512_ps(acc) + l2_squared_f16_f16_scalar(a_tail, b_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
    let mut acc = _mm256_setzero_ps();
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        // SAFETY: `ac` is a valid `&[f32; 8]`.
        let va = unsafe { _mm256_loadu_ps(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[f32; 8]`.
        let vb = unsafe { _mm256_loadu_ps(bc.as_ptr()) };
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    // SAFETY: `avx2,fma` enabled.
    unsafe { sum_m256_ps(acc) + dot_f32_scalar(a_tail, b_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_squared_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_sub_ps};
    let mut acc = _mm256_setzero_ps();
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        // SAFETY: `ac` is a valid `&[f32; 8]`.
        let va = unsafe { _mm256_loadu_ps(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[f32; 8]`.
        let vb = unsafe { _mm256_loadu_ps(bc.as_ptr()) };
        let d = _mm256_sub_ps(va, vb);
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    // SAFETY: `avx2,fma` enabled.
    unsafe { sum_m256_ps(acc) + l2_squared_f32_scalar(a_tail, b_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn cosine_accum_f32_avx2_fma(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_setzero_ps};
    let mut dot = _mm256_setzero_ps();
    let mut na = _mm256_setzero_ps();
    let mut nb = _mm256_setzero_ps();
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        // SAFETY: `ac` is a valid `&[f32; 8]`.
        let va = unsafe { _mm256_loadu_ps(ac.as_ptr()) };
        // SAFETY: `bc` is a valid `&[f32; 8]`.
        let vb = unsafe { _mm256_loadu_ps(bc.as_ptr()) };
        dot = _mm256_fmadd_ps(va, vb, dot);
        na = _mm256_fmadd_ps(va, va, na);
        nb = _mm256_fmadd_ps(vb, vb, nb);
    }
    let (td, tna, tnb) = cosine_accum_f32_scalar(a_tail, b_tail);
    // SAFETY: `avx2,fma` enabled.
    let dot = unsafe { sum_m256_ps(dot) };
    // SAFETY: `avx2,fma` enabled.
    let na = unsafe { sum_m256_ps(na) };
    // SAFETY: `avx2,fma` enabled.
    let nb = unsafe { sum_m256_ps(nb) };
    (dot + td, na + tna, nb + tnb)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_avx2_fma_f16c(query: &[f32], vec_f16: &[u16]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };
    let mut acc = _mm256_setzero_ps();
    let (q8, q_tail) = query.as_chunks::<8>();
    let (h8, h_tail) = vec_f16.as_chunks::<8>();
    for (qc, hc) in q8.iter().zip(h8.iter()) {
        // SAFETY: `qc` is a valid `&[f32; 8]`.
        let qv = unsafe { _mm256_loadu_ps(qc.as_ptr()) };
        // SAFETY: `hc` is a valid `&[u16; 8]` (16 bytes).
        let raw = unsafe { _mm_loadu_si128(hc.as_ptr().cast::<__m128i>()) };
        acc = _mm256_fmadd_ps(qv, _mm256_cvtph_ps(raw), acc);
    }
    // SAFETY: `avx2,fma,f16c` enabled.
    unsafe { sum_m256_ps(acc) + dot_f32_f16_scalar(q_tail, h_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn l2_squared_f32_f16_avx2_fma_f16c(query: &[f32], vec_f16: &[u16]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps, _mm256_sub_ps,
    };
    let mut acc = _mm256_setzero_ps();
    let (q8, q_tail) = query.as_chunks::<8>();
    let (h8, h_tail) = vec_f16.as_chunks::<8>();
    for (qc, hc) in q8.iter().zip(h8.iter()) {
        // SAFETY: `qc` is a valid `&[f32; 8]`.
        let qv = unsafe { _mm256_loadu_ps(qc.as_ptr()) };
        // SAFETY: `hc` is a valid `&[u16; 8]` (16 bytes).
        let raw = unsafe { _mm_loadu_si128(hc.as_ptr().cast::<__m128i>()) };
        let d = _mm256_sub_ps(qv, _mm256_cvtph_ps(raw));
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    // SAFETY: `avx2,fma,f16c` enabled.
    unsafe { sum_m256_ps(acc) + l2_squared_f32_f16_scalar(q_tail, h_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn cosine_accum_f32_f16_avx2_fma_f16c(query: &[f32], vec_f16: &[u16]) -> (f32, f32, f32) {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_setzero_ps,
    };
    let mut dot = _mm256_setzero_ps();
    let mut nq = _mm256_setzero_ps();
    let mut nv = _mm256_setzero_ps();
    let (q8, q_tail) = query.as_chunks::<8>();
    let (h8, h_tail) = vec_f16.as_chunks::<8>();
    for (qc, hc) in q8.iter().zip(h8.iter()) {
        // SAFETY: `qc` is a valid `&[f32; 8]`.
        let qv = unsafe { _mm256_loadu_ps(qc.as_ptr()) };
        // SAFETY: `hc` is a valid `&[u16; 8]` (16 bytes).
        let raw = unsafe { _mm_loadu_si128(hc.as_ptr().cast::<__m128i>()) };
        let vv = _mm256_cvtph_ps(raw);
        dot = _mm256_fmadd_ps(qv, vv, dot);
        nq = _mm256_fmadd_ps(qv, qv, nq);
        nv = _mm256_fmadd_ps(vv, vv, nv);
    }
    let (td, tnq, tnv) = cosine_accum_f32_f16_scalar(q_tail, h_tail);
    // SAFETY: `avx2,fma,f16c` enabled.
    let dot = unsafe { sum_m256_ps(dot) };
    // SAFETY: `avx2,fma,f16c` enabled.
    let nq = unsafe { sum_m256_ps(nq) };
    // SAFETY: `avx2,fma,f16c` enabled.
    let nv = unsafe { sum_m256_ps(nv) };
    (dot + td, nq + tnq, nv + tnv)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_f16_avx2_fma_f16c(a: &[u16], b: &[u16]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_setzero_ps,
    };
    let mut acc = _mm256_setzero_ps();
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        // SAFETY: `ac` is a valid `&[u16; 8]`.
        let ra = unsafe { _mm_loadu_si128(ac.as_ptr().cast::<__m128i>()) };
        // SAFETY: `bc` is a valid `&[u16; 8]`.
        let rb = unsafe { _mm_loadu_si128(bc.as_ptr().cast::<__m128i>()) };
        acc = _mm256_fmadd_ps(_mm256_cvtph_ps(ra), _mm256_cvtph_ps(rb), acc);
    }
    // SAFETY: `avx2,fma,f16c` enabled.
    unsafe { sum_m256_ps(acc) + dot_f16_f16_scalar(a_tail, b_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn l2_squared_f16_f16_avx2_fma_f16c(a: &[u16], b: &[u16]) -> f32 {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_setzero_ps,
        _mm256_sub_ps,
    };
    let mut acc = _mm256_setzero_ps();
    let (a8, a_tail) = a.as_chunks::<8>();
    let (b8, b_tail) = b.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        // SAFETY: `ac` is a valid `&[u16; 8]`.
        let ra = unsafe { _mm_loadu_si128(ac.as_ptr().cast::<__m128i>()) };
        // SAFETY: `bc` is a valid `&[u16; 8]`.
        let rb = unsafe { _mm_loadu_si128(bc.as_ptr().cast::<__m128i>()) };
        let d = _mm256_sub_ps(_mm256_cvtph_ps(ra), _mm256_cvtph_ps(rb));
        acc = _mm256_fmadd_ps(d, d, acc);
    }
    // SAFETY: `avx2,fma,f16c` enabled.
    unsafe { sum_m256_ps(acc) + l2_squared_f16_f16_scalar(a_tail, b_tail) }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn hamming_avx512(a: &[u8], b: &[u8]) -> u32 {
    use std::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_setzero_si512,
        _mm512_storeu_si512, _mm512_xor_si512,
    };
    let mut acc = _mm512_setzero_si512();
    let (a64, a_tail) = a.as_chunks::<64>();
    let (b64, b_tail) = b.as_chunks::<64>();
    for (ac, bc) in a64.iter().zip(b64.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 64]`.
        let va = unsafe { _mm512_loadu_si512(ac.as_ptr().cast::<__m512i>()) };
        // SAFETY: `bc` is a valid `&[u8; 64]`.
        let vb = unsafe { _mm512_loadu_si512(bc.as_ptr().cast::<__m512i>()) };
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_xor_si512(va, vb)));
    }
    let mut lanes = [0u64; 8];
    // SAFETY: `lanes` holds 64 bytes (`[u64; 8]`).
    unsafe {
        _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), acc);
    }
    lanes.iter().sum::<u64>() as u32 + hamming_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn hamming_avx2(a: &[u8], b: &[u8]) -> u32 {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi8, _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256,
        _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_srli_epi16, _mm256_storeu_si256, _mm256_xor_si256,
    };
    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let mut acc = zero;

    let (a32, a_tail) = a.as_chunks::<32>();
    let (b32, b_tail) = b.as_chunks::<32>();
    for (ac, bc) in a32.iter().zip(b32.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 32]`.
        let va = unsafe { _mm256_loadu_si256(ac.as_ptr().cast::<__m256i>()) };
        // SAFETY: `bc` is a valid `&[u8; 32]`.
        let vb = unsafe { _mm256_loadu_si256(bc.as_ptr().cast::<__m256i>()) };
        let x = _mm256_xor_si256(va, vb);
        let lo = _mm256_and_si256(x, low_mask);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(x), low_mask);
        let counts = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(counts, zero));
    }

    let mut lanes = [0u64; 4];
    // SAFETY: `lanes` holds 32 bytes (`[u64; 4]`).
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc);
    }
    lanes.iter().sum::<u64>() as u32 + hamming_scalar(a_tail, b_tail)
}
