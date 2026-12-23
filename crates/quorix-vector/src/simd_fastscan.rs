#![allow(unsafe_code)]

//! SIMD kernels for 32-vector transposed 64B-aligned 4-bit LUT FastScan (`vpshufb` / `vqtbl1q_u8`).
//!
//! FastScan blocks are used strictly for flat NRT segments (`< 10_000` vectors) and IVF cluster
//! posting lists. All 4 backends (`AVX-512BW`, `AVX2 vpshufb`,
//! `NEON vqtbl1q_u8`, and scalar) produce **bit-identical** `[u32; 32]` integer sums.
//! Under Miri, only the portable scalar path executes.

use std::fmt;

use quorix_common::SimdCaps;

/// Number of vectors interleaved inside a single transposed FastScan block.
pub const FASTSCAN_BLOCK_VECTORS: usize = 32;

/// Required hardware cache-line alignment in bytes for FastScan blocks.
pub const FASTSCAN_BLOCK_ALIGN: usize = 64;

/// A single 64-byte cache-line-aligned block backing FastScan transposed storage.
///
/// Using `Vec<CacheLine64>` guarantees 64-byte alignment in 100% safe Rust without custom
/// allocators.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheLine64(pub [u8; 64]);

const _: () = assert!(std::mem::size_of::<CacheLine64>() == 64);
const _: () = assert!(std::mem::align_of::<CacheLine64>() == 64);

/// Zero-copy view of `CacheLine64` slices as contiguous raw bytes.
#[must_use]
pub fn cache_lines_as_bytes(lines: &[CacheLine64]) -> &[u8] {
    // SAFETY: `CacheLine64` is `#[repr(C, align(64))]` wrapping `[u8; 64]` with exact size 64
    // and zero padding bytes. All bytes are initialized and share the lifetime of `lines`.
    unsafe { std::slice::from_raw_parts(lines.as_ptr().cast::<u8>(), lines.len() * 64) }
}

/// Copies raw bytes (length must be a multiple of 64) into freshly allocated 64B-aligned lines.
///
/// # Panics
/// Panics if `bytes.len()` is not a multiple of 64.
#[must_use]
pub fn bytes_to_cache_lines(bytes: &[u8]) -> Vec<CacheLine64> {
    assert!(
        bytes.len().is_multiple_of(FASTSCAN_BLOCK_ALIGN),
        "FastScan byte length {} must be a multiple of 64",
        bytes.len()
    );
    let (chunks, _) = bytes.as_chunks::<64>();
    chunks.iter().copied().map(CacheLine64).collect()
}

/// Selectable SIMD backend for 32-vector 4-bit LUT FastScan block scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FastScanBackend {
    /// x86-64 AVX-512BW (`_mm512_shuffle_epi8` / `vpshufb`).
    Avx512Bw,
    /// x86-64 AVX2 (`_mm256_shuffle_epi8` / `vpshufb`).
    Avx2Vpshufb,
    /// AArch64 NEON (`vqtbl1q_u8` / `vtbl`).
    NeonVtbl,
    /// Portable scalar fallback (also used unconditionally under Miri).
    Scalar,
}

impl FastScanBackend {
    /// Resolves the best FastScan backend allowed by `caps`.
    #[must_use]
    pub const fn resolve(caps: SimdCaps) -> Self {
        if caps.avx512f {
            Self::Avx512Bw
        } else if caps.avx2 {
            Self::Avx2Vpshufb
        } else if caps.neon {
            Self::NeonVtbl
        } else {
            Self::Scalar
        }
    }

    /// Detects the best executable FastScan backend on the current host CPU.
    ///
    /// On `x86_64`, `avx512bw` is checked independently at runtime so CPUs with only `avx512f`
    /// fall back cleanly to `Avx2Vpshufb`.
    #[must_use]
    pub fn detect() -> Self {
        Self::effective_for_caps(SimdCaps::detect())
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
                Self::Avx512Bw => {
                    std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                }
                Self::Avx2Vpshufb => std::arch::is_x86_feature_detected!("avx2"),
                Self::NeonVtbl => false,
                Self::Scalar => true,
            }
        }

        #[cfg(all(not(miri), target_arch = "aarch64"))]
        {
            match self {
                Self::NeonVtbl => std::arch::is_aarch64_feature_detected!("neon"),
                Self::Avx512Bw | Self::Avx2Vpshufb => false,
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
        if matches!(preferred, Self::Avx512Bw)
            && caps.avx2
            && Self::Avx2Vpshufb.is_executable_on_host()
        {
            return Self::Avx2Vpshufb;
        }
        if caps.neon && Self::NeonVtbl.is_executable_on_host() {
            return Self::NeonVtbl;
        }
        Self::Scalar
    }

    /// Canonical lowercase identifier for diagnostics and benchmarks.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512Bw => "avx512bw_vpshufb",
            Self::Avx2Vpshufb => "avx2_vpshufb",
            Self::NeonVtbl => "neon_vtbl",
            Self::Scalar => "scalar",
        }
    }
}

impl fmt::Display for FastScanBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Evaluates `num_pairs` transposed nibble pairs for one 32-vector block against 4-bit `u8` LUTs.
///
/// Each pair `p` occupies `block[p * 32 .. (p + 1) * 32]` where lane `v` stores
/// `(subcode[2p] & 0x0f) | ((subcode[2p + 1] & 0x0f) << 4)`.
/// Falls back safely to scalar if `backend` is not executable on the current host.
///
/// # Panics
/// Panics if `block.len() < num_pairs * 32` or `luts.len() < num_pairs * 2`.
#[must_use]
pub fn fastscan_accumulate_block32(
    block: &[u8],
    luts: &[[u8; 16]],
    num_pairs: usize,
    backend: FastScanBackend,
) -> [u32; FASTSCAN_BLOCK_VECTORS] {
    assert!(
        block.len() >= num_pairs * FASTSCAN_BLOCK_VECTORS,
        "FastScan block len {} smaller than required {}",
        block.len(),
        num_pairs * FASTSCAN_BLOCK_VECTORS
    );
    assert!(
        luts.len() >= num_pairs * 2,
        "FastScan LUT slice len {} smaller than required {}",
        luts.len(),
        num_pairs * 2
    );

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        FastScanBackend::Avx512Bw
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw") =>
        {
            // SAFETY: Runtime check above confirmed `avx512f` and `avx512bw`.
            return unsafe { fastscan_accumulate_block32_avx512bw(block, luts, num_pairs) };
        }
        FastScanBackend::Avx2Vpshufb if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: Runtime check above confirmed `avx2`.
            return unsafe { fastscan_accumulate_block32_avx2(block, luts, num_pairs) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, FastScanBackend::NeonVtbl)
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { fastscan_accumulate_block32_neon(block, luts, num_pairs) };
    }

    let _ = backend;
    fastscan_accumulate_block32_scalar(block, luts, num_pairs)
}

#[inline]
fn fastscan_accumulate_block32_scalar(
    block: &[u8],
    luts: &[[u8; 16]],
    num_pairs: usize,
) -> [u32; FASTSCAN_BLOCK_VECTORS] {
    let mut totals = [0u32; FASTSCAN_BLOCK_VECTORS];
    for p in 0..num_pairs {
        let base = p * FASTSCAN_BLOCK_VECTORS;
        let lut0 = &luts[2 * p];
        let lut1 = &luts[2 * p + 1];
        let row = &block[base..base + FASTSCAN_BLOCK_VECTORS];
        for v in 0..FASTSCAN_BLOCK_VECTORS {
            let b = row[v];
            totals[v] += u32::from(lut0[(b & 0x0f) as usize]) + u32::from(lut1[(b >> 4) as usize]);
        }
    }
    totals
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn fastscan_accumulate_block32_neon(
    block: &[u8],
    luts: &[[u8; 16]],
    num_pairs: usize,
) -> [u32; FASTSCAN_BLOCK_VECTORS] {
    use std::arch::aarch64::{
        vaddw_high_u8, vaddw_high_u16, vaddw_u8, vaddw_u16, vandq_u8, vdupq_n_u8, vdupq_n_u16,
        vdupq_n_u32, vget_low_u8, vget_low_u16, vld1q_u8, vqtbl1q_u8, vshrq_n_u8, vst1q_u32,
    };

    let m0f = vdupq_n_u8(0x0f);
    let mut acc0 = vdupq_n_u16(0);
    let mut acc1 = vdupq_n_u16(0);
    let mut acc2 = vdupq_n_u16(0);
    let mut acc3 = vdupq_n_u16(0);

    let mut tot0 = vdupq_n_u32(0);
    let mut tot1 = vdupq_n_u32(0);
    let mut tot2 = vdupq_n_u32(0);
    let mut tot3 = vdupq_n_u32(0);
    let mut tot4 = vdupq_n_u32(0);
    let mut tot5 = vdupq_n_u32(0);
    let mut tot6 = vdupq_n_u32(0);
    let mut tot7 = vdupq_n_u32(0);

    let mut flushes = 0usize;
    for p in 0..num_pairs {
        let base = p * FASTSCAN_BLOCK_VECTORS;
        // SAFETY: `p < num_pairs` guarantees `base + 32 <= block.len()`.
        let raw0 = unsafe { vld1q_u8(block[base..].as_ptr()) };
        // SAFETY: `base + 32 <= block.len()`.
        let raw1 = unsafe { vld1q_u8(block[base + 16..].as_ptr()) };
        // SAFETY: `2 * p + 1 < luts.len()`.
        let lut0 = unsafe { vld1q_u8(luts[2 * p].as_ptr()) };
        // SAFETY: `2 * p + 1 < luts.len()`.
        let lut1 = unsafe { vld1q_u8(luts[2 * p + 1].as_ptr()) };

        let lo0 = vandq_u8(raw0, m0f);
        let hi0 = vshrq_n_u8::<4>(raw0);
        let lo1 = vandq_u8(raw1, m0f);
        let hi1 = vshrq_n_u8::<4>(raw1);

        let s0_lo = vqtbl1q_u8(lut0, lo0);
        let s0_hi = vqtbl1q_u8(lut1, hi0);
        let s1_lo = vqtbl1q_u8(lut0, lo1);
        let s1_hi = vqtbl1q_u8(lut1, hi1);

        acc0 = vaddw_u8(acc0, vget_low_u8(s0_lo));
        acc0 = vaddw_u8(acc0, vget_low_u8(s0_hi));
        acc1 = vaddw_high_u8(acc1, s0_lo);
        acc1 = vaddw_high_u8(acc1, s0_hi);
        acc2 = vaddw_u8(acc2, vget_low_u8(s1_lo));
        acc2 = vaddw_u8(acc2, vget_low_u8(s1_hi));
        acc3 = vaddw_high_u8(acc3, s1_lo);
        acc3 = vaddw_high_u8(acc3, s1_hi);

        flushes += 1;
        // Max lane delta per pair is 255 + 255 = 510; 120 * 510 = 61_200 <= u16::MAX.
        if flushes == 120 {
            tot0 = vaddw_u16(tot0, vget_low_u16(acc0));
            tot1 = vaddw_high_u16(tot1, acc0);
            tot2 = vaddw_u16(tot2, vget_low_u16(acc1));
            tot3 = vaddw_high_u16(tot3, acc1);
            tot4 = vaddw_u16(tot4, vget_low_u16(acc2));
            tot5 = vaddw_high_u16(tot5, acc2);
            tot6 = vaddw_u16(tot6, vget_low_u16(acc3));
            tot7 = vaddw_high_u16(tot7, acc3);

            acc0 = vdupq_n_u16(0);
            acc1 = vdupq_n_u16(0);
            acc2 = vdupq_n_u16(0);
            acc3 = vdupq_n_u16(0);
            flushes = 0;
        }
    }

    tot0 = vaddw_u16(tot0, vget_low_u16(acc0));
    tot1 = vaddw_high_u16(tot1, acc0);
    tot2 = vaddw_u16(tot2, vget_low_u16(acc1));
    tot3 = vaddw_high_u16(tot3, acc1);
    tot4 = vaddw_u16(tot4, vget_low_u16(acc2));
    tot5 = vaddw_high_u16(tot5, acc2);
    tot6 = vaddw_u16(tot6, vget_low_u16(acc3));
    tot7 = vaddw_high_u16(tot7, acc3);

    let mut out = [0u32; FASTSCAN_BLOCK_VECTORS];
    // SAFETY: `out[0..4]` is in-bounds and holds 16 bytes.
    unsafe { vst1q_u32(out[0..].as_mut_ptr(), tot0) };
    // SAFETY: `out[4..8]` is in-bounds.
    unsafe { vst1q_u32(out[4..].as_mut_ptr(), tot1) };
    // SAFETY: `out[8..12]` is in-bounds.
    unsafe { vst1q_u32(out[8..].as_mut_ptr(), tot2) };
    // SAFETY: `out[12..16]` is in-bounds.
    unsafe { vst1q_u32(out[12..].as_mut_ptr(), tot3) };
    // SAFETY: `out[16..20]` is in-bounds.
    unsafe { vst1q_u32(out[16..].as_mut_ptr(), tot4) };
    // SAFETY: `out[20..24]` is in-bounds.
    unsafe { vst1q_u32(out[20..].as_mut_ptr(), tot5) };
    // SAFETY: `out[24..28]` is in-bounds.
    unsafe { vst1q_u32(out[24..].as_mut_ptr(), tot6) };
    // SAFETY: `out[28..32]` is in-bounds.
    unsafe { vst1q_u32(out[28..].as_mut_ptr(), tot7) };
    out
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn flush_m256_u16_into_u32(
    acc_lo: std::arch::x86_64::__m256i,
    acc_hi: std::arch::x86_64::__m256i,
    totals: &mut [u32; FASTSCAN_BLOCK_VECTORS],
) {
    let mut tmp = [0u16; FASTSCAN_BLOCK_VECTORS];
    // SAFETY: `tmp[0..16]` holds 32 bytes.
    unsafe {
        std::arch::x86_64::_mm256_storeu_si256(
            tmp[0..].as_mut_ptr().cast::<std::arch::x86_64::__m256i>(),
            acc_lo,
        );
    }
    // SAFETY: `tmp[16..32]` holds 32 bytes.
    unsafe {
        std::arch::x86_64::_mm256_storeu_si256(
            tmp[16..].as_mut_ptr().cast::<std::arch::x86_64::__m256i>(),
            acc_hi,
        );
    }
    for (dst, &src) in totals.iter_mut().zip(tmp.iter()) {
        *dst += u32::from(src);
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn fastscan_accumulate_block32_avx2(
    block: &[u8],
    luts: &[[u8; 16]],
    num_pairs: usize,
) -> [u32; FASTSCAN_BLOCK_VECTORS] {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm_loadu_si128, _mm256_add_epi16, _mm256_and_si256,
        _mm256_broadcastsi128_si256, _mm256_castsi256_si128, _mm256_cvtepu8_epi16,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_set1_epi8, _mm256_setzero_si256,
        _mm256_shuffle_epi8, _mm256_srli_epi16,
    };

    let m0f = _mm256_set1_epi8(0x0f);
    let mut acc_lo = _mm256_setzero_si256();
    let mut acc_hi = _mm256_setzero_si256();
    let mut totals = [0u32; FASTSCAN_BLOCK_VECTORS];
    let mut flushes = 0usize;

    for p in 0..num_pairs {
        let base = p * FASTSCAN_BLOCK_VECTORS;
        // SAFETY: `p < num_pairs` guarantees `base + 32 <= block.len()`.
        let raw = unsafe { _mm256_loadu_si256(block[base..].as_ptr().cast::<__m256i>()) };
        // SAFETY: `2 * p < luts.len()`.
        let l0_128 = unsafe { _mm_loadu_si128(luts[2 * p].as_ptr().cast::<__m128i>()) };
        // SAFETY: `2 * p + 1 < luts.len()`.
        let l1_128 = unsafe { _mm_loadu_si128(luts[2 * p + 1].as_ptr().cast::<__m128i>()) };

        let lut0 = _mm256_broadcastsi128_si256(l0_128);
        let lut1 = _mm256_broadcastsi128_si256(l1_128);
        let lo = _mm256_and_si256(raw, m0f);
        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), m0f);

        let s0 = _mm256_shuffle_epi8(lut0, lo);
        let s1 = _mm256_shuffle_epi8(lut1, hi);

        acc_lo = _mm256_add_epi16(acc_lo, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s0)));
        acc_lo = _mm256_add_epi16(acc_lo, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s1)));
        acc_hi = _mm256_add_epi16(
            acc_hi,
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(s0)),
        );
        acc_hi = _mm256_add_epi16(
            acc_hi,
            _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(s1)),
        );

        flushes += 1;
        if flushes == 120 {
            // SAFETY: `avx2` enabled.
            unsafe { flush_m256_u16_into_u32(acc_lo, acc_hi, &mut totals) };
            acc_lo = _mm256_setzero_si256();
            acc_hi = _mm256_setzero_si256();
            flushes = 0;
        }
    }

    // SAFETY: `avx2` enabled.
    unsafe { flush_m256_u16_into_u32(acc_lo, acc_hi, &mut totals) };
    totals
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn flush_avx512_u16_into_u32(
    acc: std::arch::x86_64::__m512i,
    totals: &mut [u32; FASTSCAN_BLOCK_VECTORS],
) {
    let mut tmp = [0u16; FASTSCAN_BLOCK_VECTORS];
    // SAFETY: `tmp` holds 64 bytes (`[u16; 32]`).
    unsafe {
        std::arch::x86_64::_mm512_storeu_si512(
            tmp.as_mut_ptr().cast::<std::arch::x86_64::__m512i>(),
            acc,
        );
    }
    for (dst, &src) in totals.iter_mut().zip(tmp.iter()) {
        *dst += u32::from(src);
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn fastscan_accumulate_block32_avx512bw(
    block: &[u8],
    luts: &[[u8; 16]],
    num_pairs: usize,
) -> [u32; FASTSCAN_BLOCK_VECTORS] {
    use std::arch::x86_64::{
        __m128i, __m512i, _mm_loadu_si128, _mm256_broadcastsi128_si256, _mm512_add_epi16,
        _mm512_and_si512, _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_cvtepu8_epi16,
        _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_loadu_si512, _mm512_set1_epi8,
        _mm512_setzero_si512, _mm512_shuffle_epi8, _mm512_srli_epi16,
    };

    let m0f = _mm512_set1_epi8(0x0f);
    let mut acc = _mm512_setzero_si512();
    let mut totals = [0u32; FASTSCAN_BLOCK_VECTORS];
    let double_pairs = num_pairs / 2;
    let mut flushes = 0usize;

    for dp in 0..double_pairs {
        let p0 = dp * 2;
        let base = p0 * FASTSCAN_BLOCK_VECTORS;
        // SAFETY: `dp < num_pairs / 2` guarantees `base + 64 <= block.len()`.
        let raw = unsafe { _mm512_loadu_si512(block[base..].as_ptr().cast::<__m512i>()) };

        // SAFETY: `2 * p0 < luts.len()`.
        let l0a = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(luts[2 * p0].as_ptr().cast::<__m128i>())
        });
        // SAFETY: `2 * p0 + 1 < luts.len()`.
        let l1a = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(luts[2 * p0 + 1].as_ptr().cast::<__m128i>())
        });
        // SAFETY: `2 * p0 + 2 < luts.len()`.
        let l0b = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(luts[2 * p0 + 2].as_ptr().cast::<__m128i>())
        });
        // SAFETY: `2 * p0 + 3 < luts.len()`.
        let l1b = _mm256_broadcastsi128_si256(unsafe {
            _mm_loadu_si128(luts[2 * p0 + 3].as_ptr().cast::<__m128i>())
        });

        let lut0 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(l0a), l0b);
        let lut1 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(l1a), l1b);
        let lo = _mm512_and_si512(raw, m0f);
        let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(raw), m0f);

        let s0 = _mm512_shuffle_epi8(lut0, lo);
        let s1 = _mm512_shuffle_epi8(lut1, hi);

        acc = _mm512_add_epi16(acc, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(s0)));
        acc = _mm512_add_epi16(
            acc,
            _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(s0)),
        );
        acc = _mm512_add_epi16(acc, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(s1)));
        acc = _mm512_add_epi16(
            acc,
            _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(s1)),
        );

        flushes += 1;
        // Max lane delta per double-pair is 2 * 510 = 1020; 60 * 1020 = 61_200 <= u16::MAX.
        if flushes == 60 {
            // SAFETY: `avx512f,avx512bw` enabled.
            unsafe { flush_avx512_u16_into_u32(acc, &mut totals) };
            acc = _mm512_setzero_si512();
            flushes = 0;
        }
    }

    // SAFETY: `avx512f,avx512bw` enabled.
    unsafe { flush_avx512_u16_into_u32(acc, &mut totals) };

    if num_pairs % 2 == 1 {
        let p = num_pairs - 1;
        let base = p * FASTSCAN_BLOCK_VECTORS;
        let lut0 = &luts[2 * p];
        let lut1 = &luts[2 * p + 1];
        for v in 0..FASTSCAN_BLOCK_VECTORS {
            let b = block[base + v];
            totals[v] += u32::from(lut0[(b & 0x0f) as usize]) + u32::from(lut1[(b >> 4) as usize]);
        }
    }
    totals
}
