#![allow(unsafe_code)]

//! SIMD kernels for zero-copy 1-bit packed code popcount and 4-bitplane asymmetric dot products.
//!
//! Each vector's 1-bit RaBitQ code lives only once in memory (`dim.div_ceil(8)` bytes). The
//! query is quantized into 4 separate bitplanes `planes[0..4]`, and the weighted dot product is
//! computed in a single pass as:
//!
//! `sum_{b=0..4} (popcount(code & planes[b]) << b)`
//!
//! Runtime dispatch uses [`quorix_common::SimdCaps`], checking `avx512vpopcntdq` independently
//! from `avx512f` (CPUs such as Skylake-X / Cascade Lake expose AVX-512F without VPOPCNTDQ).
//! Fallback order on `x86_64` is `AVX-512 VPOPCNTDQ` -> `AVX2 Harley-Seal` -> `scalar`; on
//! `aarch64`, `NEON vcntq_u8` -> `scalar`. Under Miri, only the portable scalar path executes.

use std::fmt;

use quorix_common::SimdCaps;

/// Selectable backend for 1-bit popcount and 4-bitplane asymmetric dot-product kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BitplaneBackend {
    /// x86-64 AVX-512F + AVX-512 VPOPCNTDQ (`_mm512_popcnt_epi64`).
    Avx512Vpopcntdq,
    /// x86-64 AVX2 Harley-Seal CSA + nibble `vpshufb` popcount.
    Avx2HarleySeal,
    /// AArch64 NEON `vcntq_u8` byte-wise popcount.
    NeonVcnt,
    /// Portable scalar fallback (also used unconditionally under Miri).
    Scalar,
}

impl BitplaneBackend {
    /// Resolves the best bitplane backend allowed by `caps`.
    ///
    /// `Avx512Vpopcntdq` is selected ONLY when BOTH `avx512f` and `avx512vpopcntdq` are set
    /// (`caps.supports_vpopcntdq()`). Having `avx512f` alone never selects `Avx512Vpopcntdq`.
    #[must_use]
    pub const fn resolve(caps: SimdCaps) -> Self {
        if caps.supports_vpopcntdq() {
            Self::Avx512Vpopcntdq
        } else if caps.avx2 {
            Self::Avx2HarleySeal
        } else if caps.neon {
            Self::NeonVcnt
        } else {
            Self::Scalar
        }
    }

    /// Detects the best executable backend on the current host CPU.
    ///
    /// Under Miri (`#[cfg(miri)]`), unconditionally returns [`Self::Scalar`].
    #[must_use]
    pub fn detect() -> Self {
        Self::resolve(SimdCaps::detect())
    }

    /// Returns whether this backend's instructions can safely execute on the current host.
    ///
    /// Under Miri (`#[cfg(miri)]`), only [`Self::Scalar`] is executable.
    #[must_use]
    pub fn is_executable_on_host(self) -> bool {
        #[cfg(miri)]
        {
            matches!(self, Self::Scalar)
        }

        #[cfg(all(not(miri), target_arch = "x86_64"))]
        {
            match self {
                Self::Avx512Vpopcntdq => {
                    std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512vpopcntdq")
                }
                Self::Avx2HarleySeal => std::arch::is_x86_feature_detected!("avx2"),
                Self::NeonVcnt => false,
                Self::Scalar => true,
            }
        }

        #[cfg(all(not(miri), target_arch = "aarch64"))]
        {
            match self {
                Self::NeonVcnt => std::arch::is_aarch64_feature_detected!("neon"),
                Self::Avx512Vpopcntdq | Self::Avx2HarleySeal => false,
                Self::Scalar => true,
            }
        }

        #[cfg(all(not(miri), not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
        {
            matches!(self, Self::Scalar)
        }
    }

    /// Resolves the best backend that is both permitted by `caps` and executable on this host.
    #[must_use]
    pub fn effective_for_caps(caps: SimdCaps) -> Self {
        let preferred = Self::resolve(caps);
        if preferred.is_executable_on_host() {
            return preferred;
        }
        if matches!(preferred, Self::Avx512Vpopcntdq)
            && caps.avx2
            && Self::Avx2HarleySeal.is_executable_on_host()
        {
            return Self::Avx2HarleySeal;
        }
        if caps.neon && Self::NeonVcnt.is_executable_on_host() {
            return Self::NeonVcnt;
        }
        Self::Scalar
    }

    /// Returns the canonical lowercase identifier for diagnostics and logging.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512Vpopcntdq => "avx512_vpopcntdq",
            Self::Avx2HarleySeal => "avx2_harley_seal",
            Self::NeonVcnt => "neon_vcnt",
            Self::Scalar => "scalar",
        }
    }
}

impl fmt::Display for BitplaneBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Combined integer result of a single-pass 4-bitplane dot product with code popcount.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BitplaneAccum {
    /// Weighted integer sum `sum_{b=0..4} (popcount(code & planes[b]) << b)`.
    pub weighted_dot: u32,
    /// Unmasked population count `popcount(code)` across all bytes in `code`.
    pub code_popcount: u32,
}

/// Computes the population count of `code` using `backend`, falling back safely to scalar if
/// `backend` is not executable on the current host.
#[must_use]
pub fn popcount_bytes(code: &[u8], backend: BitplaneBackend) -> u32 {
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        BitplaneBackend::Avx512Vpopcntdq
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vpopcntdq") =>
        {
            // SAFETY: Runtime check above confirmed both `avx512f` and `avx512vpopcntdq`.
            return unsafe { popcount_bytes_avx512(code) };
        }
        BitplaneBackend::Avx2HarleySeal if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: Runtime check above confirmed `avx2`.
            return unsafe { popcount_bytes_avx2(code) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, BitplaneBackend::NeonVcnt)
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { popcount_bytes_neon(code) };
    }

    let _ = backend;
    popcount_bytes_scalar(code)
}

/// Computes `popcount(a & b)` using `backend`, falling back safely to scalar if `backend` is
/// not executable on the current host.
///
/// # Panics
/// Panics if `a.len() != b.len()`.
#[must_use]
pub fn popcount_and(a: &[u8], b: &[u8], backend: BitplaneBackend) -> u32 {
    assert_eq!(a.len(), b.len(), "popcount_and slices must have equal len");

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        BitplaneBackend::Avx512Vpopcntdq
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vpopcntdq") =>
        {
            // SAFETY: Runtime check above confirmed both `avx512f` and `avx512vpopcntdq`.
            return unsafe { popcount_and_avx512(a, b) };
        }
        BitplaneBackend::Avx2HarleySeal if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: Runtime check above confirmed `avx2`.
            return unsafe { popcount_and_avx2(a, b) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, BitplaneBackend::NeonVcnt)
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { popcount_and_neon(a, b) };
    }

    let _ = backend;
    popcount_and_scalar(a, b)
}

/// Computes `sum_{b=0..4} (popcount(code & planes[b]) << b)` using `backend`.
///
/// # Panics
/// Panics if any bitplane slice length differs from `code.len()`.
#[must_use]
pub fn dot_4bitplane(code: &[u8], planes: [&[u8]; 4], backend: BitplaneBackend) -> u32 {
    dot_4bitplane_with_popcount(code, planes, backend).weighted_dot
}

/// Computes both the 4-bitplane weighted dot product and `popcount(code)` in a single pass over
/// `code` using `backend`, falling back safely to scalar if `backend` is not executable on the
/// current host.
///
/// # Panics
/// Panics if any bitplane slice length differs from `code.len()`.
#[must_use]
pub fn dot_4bitplane_with_popcount(
    code: &[u8],
    planes: [&[u8]; 4],
    backend: BitplaneBackend,
) -> BitplaneAccum {
    let len = code.len();
    assert_eq!(planes[0].len(), len, "bitplane 0 len must equal code len");
    assert_eq!(planes[1].len(), len, "bitplane 1 len must equal code len");
    assert_eq!(planes[2].len(), len, "bitplane 2 len must equal code len");
    assert_eq!(planes[3].len(), len, "bitplane 3 len must equal code len");

    #[cfg(all(not(miri), target_arch = "x86_64"))]
    match backend {
        BitplaneBackend::Avx512Vpopcntdq
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vpopcntdq") =>
        {
            // SAFETY: Runtime check above confirmed both `avx512f` and `avx512vpopcntdq`.
            return unsafe { dot_4bitplane_with_popcount_avx512(code, planes) };
        }
        BitplaneBackend::Avx2HarleySeal if std::arch::is_x86_feature_detected!("avx2") => {
            // SAFETY: Runtime check above confirmed `avx2`.
            return unsafe { dot_4bitplane_with_popcount_avx2(code, planes) };
        }
        _ => {}
    }

    #[cfg(all(not(miri), target_arch = "aarch64"))]
    if matches!(backend, BitplaneBackend::NeonVcnt)
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        // SAFETY: Runtime check above confirmed `neon`.
        return unsafe { dot_4bitplane_with_popcount_neon(code, planes) };
    }

    let _ = backend;
    dot_4bitplane_with_popcount_scalar(code, planes)
}

#[inline]
fn popcount_bytes_scalar(code: &[u8]) -> u32 {
    let (chunks, tail) = code.as_chunks::<8>();
    let mut sum = 0u32;
    for chunk in chunks {
        sum += u64::from_ne_bytes(*chunk).count_ones();
    }
    for &byte in tail {
        sum += byte.count_ones();
    }
    sum
}

#[inline]
fn popcount_and_scalar(a: &[u8], b: &[u8]) -> u32 {
    let (a_chunks, a_tail) = a.as_chunks::<8>();
    let (b_chunks, b_tail) = b.as_chunks::<8>();
    let mut sum = 0u32;
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        sum += (u64::from_ne_bytes(*ac) & u64::from_ne_bytes(*bc)).count_ones();
    }
    for (&av, &bv) in a_tail.iter().zip(b_tail.iter()) {
        sum += (av & bv).count_ones();
    }
    sum
}

#[inline]
fn dot_4bitplane_with_popcount_scalar(code: &[u8], planes: [&[u8]; 4]) -> BitplaneAccum {
    let (c_chunks, c_tail) = code.as_chunks::<8>();
    let (p0_chunks, p0_tail) = planes[0].as_chunks::<8>();
    let (p1_chunks, p1_tail) = planes[1].as_chunks::<8>();
    let (p2_chunks, p2_tail) = planes[2].as_chunks::<8>();
    let (p3_chunks, p3_tail) = planes[3].as_chunks::<8>();

    let mut pop_c = 0u32;
    let mut pop_0 = 0u32;
    let mut pop_1 = 0u32;
    let mut pop_2 = 0u32;
    let mut pop_3 = 0u32;

    for i in 0..c_chunks.len() {
        let c = u64::from_ne_bytes(c_chunks[i]);
        let p0 = u64::from_ne_bytes(p0_chunks[i]);
        let p1 = u64::from_ne_bytes(p1_chunks[i]);
        let p2 = u64::from_ne_bytes(p2_chunks[i]);
        let p3 = u64::from_ne_bytes(p3_chunks[i]);

        pop_c += c.count_ones();
        pop_0 += (c & p0).count_ones();
        pop_1 += (c & p1).count_ones();
        pop_2 += (c & p2).count_ones();
        pop_3 += (c & p3).count_ones();
    }

    for i in 0..c_tail.len() {
        let c = c_tail[i];
        pop_c += c.count_ones();
        pop_0 += (c & p0_tail[i]).count_ones();
        pop_1 += (c & p1_tail[i]).count_ones();
        pop_2 += (c & p2_tail[i]).count_ones();
        pop_3 += (c & p3_tail[i]).count_ones();
    }

    let weighted_dot = pop_0 + (pop_1 << 1) + (pop_2 << 2) + (pop_3 << 3);
    BitplaneAccum {
        weighted_dot,
        code_popcount: pop_c,
    }
}

/// 100% safe portable `u64` Harley-Seal CSA + nibble-LUT popcount reference.
///
/// Mirrors the carry-save adder reduction tree used in [`BitplaneBackend::Avx2HarleySeal`] so
/// non-x86_64 hosts (such as ARM64 macOS) and Miri can verify exact CSA reduction behavior.
#[must_use]
pub fn popcount_bytes_harley_seal_portable(code: &[u8]) -> u32 {
    let mut acc = HarleySealU64::new();
    let (chunks, tail) = code.as_chunks::<8>();
    let (batches, rem) = chunks.as_chunks::<16>();
    for batch in batches {
        let words = [
            u64::from_ne_bytes(batch[0]),
            u64::from_ne_bytes(batch[1]),
            u64::from_ne_bytes(batch[2]),
            u64::from_ne_bytes(batch[3]),
            u64::from_ne_bytes(batch[4]),
            u64::from_ne_bytes(batch[5]),
            u64::from_ne_bytes(batch[6]),
            u64::from_ne_bytes(batch[7]),
            u64::from_ne_bytes(batch[8]),
            u64::from_ne_bytes(batch[9]),
            u64::from_ne_bytes(batch[10]),
            u64::from_ne_bytes(batch[11]),
            u64::from_ne_bytes(batch[12]),
            u64::from_ne_bytes(batch[13]),
            u64::from_ne_bytes(batch[14]),
            u64::from_ne_bytes(batch[15]),
        ];
        acc.push_batch_16(words);
    }
    let mut sum = acc.finish();
    for word in rem {
        sum += nibble_popcount_u64(u64::from_ne_bytes(*word));
    }
    for &byte in tail {
        sum += nibble_popcount_u8(byte);
    }
    sum
}

/// 100% safe portable `u64` Harley-Seal CSA + nibble-LUT 4-bitplane reference.
///
/// # Panics
/// Panics if any bitplane slice length differs from `code.len()`.
#[must_use]
pub fn dot_4bitplane_with_popcount_harley_seal_portable(
    code: &[u8],
    planes: [&[u8]; 4],
) -> BitplaneAccum {
    let len = code.len();
    assert_eq!(planes[0].len(), len, "bitplane 0 len must equal code len");
    assert_eq!(planes[1].len(), len, "bitplane 1 len must equal code len");
    assert_eq!(planes[2].len(), len, "bitplane 2 len must equal code len");
    assert_eq!(planes[3].len(), len, "bitplane 3 len must equal code len");

    let (c_chunks, c_tail) = code.as_chunks::<8>();
    let (p0_chunks, p0_tail) = planes[0].as_chunks::<8>();
    let (p1_chunks, p1_tail) = planes[1].as_chunks::<8>();
    let (p2_chunks, p2_tail) = planes[2].as_chunks::<8>();
    let (p3_chunks, p3_tail) = planes[3].as_chunks::<8>();

    let mut acc_c = HarleySealU64::new();
    let mut acc_0 = HarleySealU64::new();
    let mut acc_1 = HarleySealU64::new();
    let mut acc_2 = HarleySealU64::new();
    let mut acc_3 = HarleySealU64::new();

    let mut i = 0usize;
    while i + 16 <= c_chunks.len() {
        let mut wc = [0u64; 16];
        let mut w0 = [0u64; 16];
        let mut w1 = [0u64; 16];
        let mut w2 = [0u64; 16];
        let mut w3 = [0u64; 16];
        for lane in 0..16 {
            let idx = i + lane;
            let c = u64::from_ne_bytes(c_chunks[idx]);
            wc[lane] = c;
            w0[lane] = c & u64::from_ne_bytes(p0_chunks[idx]);
            w1[lane] = c & u64::from_ne_bytes(p1_chunks[idx]);
            w2[lane] = c & u64::from_ne_bytes(p2_chunks[idx]);
            w3[lane] = c & u64::from_ne_bytes(p3_chunks[idx]);
        }
        acc_c.push_batch_16(wc);
        acc_0.push_batch_16(w0);
        acc_1.push_batch_16(w1);
        acc_2.push_batch_16(w2);
        acc_3.push_batch_16(w3);
        i += 16;
    }

    let mut pop_c = acc_c.finish();
    let mut pop_0 = acc_0.finish();
    let mut pop_1 = acc_1.finish();
    let mut pop_2 = acc_2.finish();
    let mut pop_3 = acc_3.finish();

    while i < c_chunks.len() {
        let c = u64::from_ne_bytes(c_chunks[i]);
        pop_c += nibble_popcount_u64(c);
        pop_0 += nibble_popcount_u64(c & u64::from_ne_bytes(p0_chunks[i]));
        pop_1 += nibble_popcount_u64(c & u64::from_ne_bytes(p1_chunks[i]));
        pop_2 += nibble_popcount_u64(c & u64::from_ne_bytes(p2_chunks[i]));
        pop_3 += nibble_popcount_u64(c & u64::from_ne_bytes(p3_chunks[i]));
        i += 1;
    }

    for j in 0..c_tail.len() {
        let c = c_tail[j];
        pop_c += nibble_popcount_u8(c);
        pop_0 += nibble_popcount_u8(c & p0_tail[j]);
        pop_1 += nibble_popcount_u8(c & p1_tail[j]);
        pop_2 += nibble_popcount_u8(c & p2_tail[j]);
        pop_3 += nibble_popcount_u8(c & p3_tail[j]);
    }

    BitplaneAccum {
        weighted_dot: pop_0 + (pop_1 << 1) + (pop_2 << 2) + (pop_3 << 3),
        code_popcount: pop_c,
    }
}

const NIBBLE_POPCOUNT_LUT: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];

#[inline]
const fn nibble_popcount_u8(byte: u8) -> u32 {
    (NIBBLE_POPCOUNT_LUT[(byte & 0x0f) as usize] + NIBBLE_POPCOUNT_LUT[(byte >> 4) as usize]) as u32
}

#[inline]
fn nibble_popcount_u64(word: u64) -> u32 {
    let bytes = word.to_ne_bytes();
    let mut sum = 0u32;
    for byte in bytes {
        sum += nibble_popcount_u8(byte);
    }
    sum
}

#[inline]
const fn csa_u64(a: u64, b: u64, c: u64) -> (u64, u64) {
    let u = a ^ b;
    let carry = (a & b) | (u & c);
    let sum = u ^ c;
    (carry, sum)
}

struct HarleySealU64 {
    total: u64,
    ones: u64,
    twos: u64,
    fours: u64,
    eights: u64,
}

impl HarleySealU64 {
    const fn new() -> Self {
        Self {
            total: 0,
            ones: 0,
            twos: 0,
            fours: 0,
            eights: 0,
        }
    }

    #[inline]
    fn push_batch_16(&mut self, v: [u64; 16]) {
        let (twos_a, ones) = csa_u64(self.ones, v[0], v[1]);
        let (twos_b, ones) = csa_u64(ones, v[2], v[3]);
        let (fours_a, twos) = csa_u64(self.twos, twos_a, twos_b);

        let (twos_a, ones) = csa_u64(ones, v[4], v[5]);
        let (twos_b, ones) = csa_u64(ones, v[6], v[7]);
        let (fours_b, twos) = csa_u64(twos, twos_a, twos_b);
        let (eights_a, fours) = csa_u64(self.fours, fours_a, fours_b);

        let (twos_a, ones) = csa_u64(ones, v[8], v[9]);
        let (twos_b, ones) = csa_u64(ones, v[10], v[11]);
        let (fours_a, twos) = csa_u64(twos, twos_a, twos_b);

        let (twos_a, ones) = csa_u64(ones, v[12], v[13]);
        let (twos_b, ones) = csa_u64(ones, v[14], v[15]);
        let (fours_b, twos) = csa_u64(twos, twos_a, twos_b);
        let (eights_b, fours) = csa_u64(fours, fours_a, fours_b);

        let (sixteens, eights) = csa_u64(self.eights, eights_a, eights_b);

        self.ones = ones;
        self.twos = twos;
        self.fours = fours;
        self.eights = eights;
        self.total += u64::from(nibble_popcount_u64(sixteens));
    }

    #[inline]
    fn finish(self) -> u32 {
        let weighted = (self.total << 4)
            + (u64::from(nibble_popcount_u64(self.eights)) << 3)
            + (u64::from(nibble_popcount_u64(self.fours)) << 2)
            + (u64::from(nibble_popcount_u64(self.twos)) << 1)
            + u64::from(nibble_popcount_u64(self.ones));
        weighted as u32
    }
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn popcount_bytes_neon(code: &[u8]) -> u32 {
    use std::arch::aarch64::{
        vaddlvq_u32, vaddq_u8, vcntq_u8, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vld1q_u8,
        vpadalq_u8, vpadalq_u16,
    };

    let (chunks, tail) = code.as_chunks::<16>();
    let mut acc32 = vdupq_n_u32(0);
    let mut acc16 = vdupq_n_u16(0);
    let mut batch_count = 0usize;

    let (batches, rem) = chunks.as_chunks::<16>();
    for batch in batches {
        let mut acc8 = vdupq_n_u8(0);
        for chunk in batch {
            // SAFETY: `chunk` is a valid `&[u8; 16]`, so reading 16 bytes from `chunk.as_ptr()`
            // is strictly in-bounds and unaligned `vld1q_u8` has no alignment restriction.
            let v = unsafe { vld1q_u8(chunk.as_ptr()) };
            acc8 = vaddq_u8(acc8, vcntq_u8(v));
        }
        // Max lane value in `acc8` is 16 * 8 = 128 <= 255 (cannot overflow u8).
        acc16 = vpadalq_u8(acc16, acc8);
        batch_count += 1;
        // Max lane value in `acc16` after 128 batches is 128 * 256 = 32_768 <= 65_535.
        if batch_count == 128 {
            acc32 = vpadalq_u16(acc32, acc16);
            acc16 = vdupq_n_u16(0);
            batch_count = 0;
        }
    }

    if !rem.is_empty() {
        let mut acc8 = vdupq_n_u8(0);
        for chunk in rem {
            // SAFETY: `chunk` is a valid `&[u8; 16]`, so reading 16 bytes from `chunk.as_ptr()`
            // is strictly in-bounds and unaligned `vld1q_u8` has no alignment restriction.
            let v = unsafe { vld1q_u8(chunk.as_ptr()) };
            acc8 = vaddq_u8(acc8, vcntq_u8(v));
        }
        acc16 = vpadalq_u8(acc16, acc8);
    }

    acc32 = vpadalq_u16(acc32, acc16);
    let mut sum = vaddlvq_u32(acc32) as u32;
    for &byte in tail {
        sum += byte.count_ones();
    }
    sum
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn popcount_and_neon(a: &[u8], b: &[u8]) -> u32 {
    use std::arch::aarch64::{
        vaddlvq_u32, vaddq_u8, vandq_u8, vcntq_u8, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vld1q_u8,
        vpadalq_u8, vpadalq_u16,
    };

    let (a_chunks, a_tail) = a.as_chunks::<16>();
    let (b_chunks, b_tail) = b.as_chunks::<16>();
    let mut acc32 = vdupq_n_u32(0);
    let mut acc16 = vdupq_n_u16(0);
    let mut batch_count = 0usize;

    let mut i = 0usize;
    while i + 16 <= a_chunks.len() {
        let mut acc8 = vdupq_n_u8(0);
        for offset in 0..16 {
            let idx = i + offset;
            // SAFETY: `a_chunks[idx]` is a valid `&[u8; 16]`, so reading 16 bytes is in-bounds.
            let va = unsafe { vld1q_u8(a_chunks[idx].as_ptr()) };
            // SAFETY: `b_chunks[idx]` is a valid `&[u8; 16]` (`a.len() == b.len()`).
            let vb = unsafe { vld1q_u8(b_chunks[idx].as_ptr()) };
            acc8 = vaddq_u8(acc8, vcntq_u8(vandq_u8(va, vb)));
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

    if i < a_chunks.len() {
        let mut acc8 = vdupq_n_u8(0);
        while i < a_chunks.len() {
            // SAFETY: `a_chunks[i]` is a valid `&[u8; 16]`, so reading 16 bytes is in-bounds.
            let va = unsafe { vld1q_u8(a_chunks[i].as_ptr()) };
            // SAFETY: `b_chunks[i]` is a valid `&[u8; 16]` (`a.len() == b.len()`).
            let vb = unsafe { vld1q_u8(b_chunks[i].as_ptr()) };
            acc8 = vaddq_u8(acc8, vcntq_u8(vandq_u8(va, vb)));
            i += 1;
        }
        acc16 = vpadalq_u8(acc16, acc8);
    }

    acc32 = vpadalq_u16(acc32, acc16);
    let mut sum = vaddlvq_u32(acc32) as u32;
    for (&av, &bv) in a_tail.iter().zip(b_tail.iter()) {
        sum += (av & bv).count_ones();
    }
    sum
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot_4bitplane_with_popcount_neon(code: &[u8], planes: [&[u8]; 4]) -> BitplaneAccum {
    use std::arch::aarch64::{
        vaddlvq_u32, vaddq_u8, vandq_u8, vcntq_u8, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vld1q_u8,
        vpadalq_u8, vpadalq_u16,
    };

    let (c_chunks, c_tail) = code.as_chunks::<16>();
    let (p0_chunks, p0_tail) = planes[0].as_chunks::<16>();
    let (p1_chunks, p1_tail) = planes[1].as_chunks::<16>();
    let (p2_chunks, p2_tail) = planes[2].as_chunks::<16>();
    let (p3_chunks, p3_tail) = planes[3].as_chunks::<16>();

    let mut acc32_c = vdupq_n_u32(0);
    let mut acc32_0 = vdupq_n_u32(0);
    let mut acc32_1 = vdupq_n_u32(0);
    let mut acc32_2 = vdupq_n_u32(0);
    let mut acc32_3 = vdupq_n_u32(0);

    let mut acc16_c = vdupq_n_u16(0);
    let mut acc16_0 = vdupq_n_u16(0);
    let mut acc16_1 = vdupq_n_u16(0);
    let mut acc16_2 = vdupq_n_u16(0);
    let mut acc16_3 = vdupq_n_u16(0);

    let mut batch_count = 0usize;
    let mut i = 0usize;
    while i + 16 <= c_chunks.len() {
        let mut acc8_c = vdupq_n_u8(0);
        let mut acc8_0 = vdupq_n_u8(0);
        let mut acc8_1 = vdupq_n_u8(0);
        let mut acc8_2 = vdupq_n_u8(0);
        let mut acc8_3 = vdupq_n_u8(0);

        for offset in 0..16 {
            let idx = i + offset;
            // SAFETY: `c_chunks[idx]` is a valid `&[u8; 16]`; loaded once for all 4 bitplanes.
            let vc = unsafe { vld1q_u8(c_chunks[idx].as_ptr()) };
            // SAFETY: `p0_chunks[idx]` is a valid `&[u8; 16]` (length asserted equal to `code`).
            let vp0 = unsafe { vld1q_u8(p0_chunks[idx].as_ptr()) };
            // SAFETY: `p1_chunks[idx]` is a valid `&[u8; 16]` (length asserted equal to `code`).
            let vp1 = unsafe { vld1q_u8(p1_chunks[idx].as_ptr()) };
            // SAFETY: `p2_chunks[idx]` is a valid `&[u8; 16]` (length asserted equal to `code`).
            let vp2 = unsafe { vld1q_u8(p2_chunks[idx].as_ptr()) };
            // SAFETY: `p3_chunks[idx]` is a valid `&[u8; 16]` (length asserted equal to `code`).
            let vp3 = unsafe { vld1q_u8(p3_chunks[idx].as_ptr()) };

            acc8_c = vaddq_u8(acc8_c, vcntq_u8(vc));
            acc8_0 = vaddq_u8(acc8_0, vcntq_u8(vandq_u8(vc, vp0)));
            acc8_1 = vaddq_u8(acc8_1, vcntq_u8(vandq_u8(vc, vp1)));
            acc8_2 = vaddq_u8(acc8_2, vcntq_u8(vandq_u8(vc, vp2)));
            acc8_3 = vaddq_u8(acc8_3, vcntq_u8(vandq_u8(vc, vp3)));
        }

        acc16_c = vpadalq_u8(acc16_c, acc8_c);
        acc16_0 = vpadalq_u8(acc16_0, acc8_0);
        acc16_1 = vpadalq_u8(acc16_1, acc8_1);
        acc16_2 = vpadalq_u8(acc16_2, acc8_2);
        acc16_3 = vpadalq_u8(acc16_3, acc8_3);

        batch_count += 1;
        if batch_count == 128 {
            acc32_c = vpadalq_u16(acc32_c, acc16_c);
            acc32_0 = vpadalq_u16(acc32_0, acc16_0);
            acc32_1 = vpadalq_u16(acc32_1, acc16_1);
            acc32_2 = vpadalq_u16(acc32_2, acc16_2);
            acc32_3 = vpadalq_u16(acc32_3, acc16_3);

            acc16_c = vdupq_n_u16(0);
            acc16_0 = vdupq_n_u16(0);
            acc16_1 = vdupq_n_u16(0);
            acc16_2 = vdupq_n_u16(0);
            acc16_3 = vdupq_n_u16(0);
            batch_count = 0;
        }
        i += 16;
    }

    if i < c_chunks.len() {
        let mut acc8_c = vdupq_n_u8(0);
        let mut acc8_0 = vdupq_n_u8(0);
        let mut acc8_1 = vdupq_n_u8(0);
        let mut acc8_2 = vdupq_n_u8(0);
        let mut acc8_3 = vdupq_n_u8(0);

        while i < c_chunks.len() {
            // SAFETY: `c_chunks[i]` is a valid `&[u8; 16]`; loaded once for all 4 bitplanes.
            let vc = unsafe { vld1q_u8(c_chunks[i].as_ptr()) };
            // SAFETY: `p0_chunks[i]` is a valid `&[u8; 16]` (length asserted equal to `code`).
            let vp0 = unsafe { vld1q_u8(p0_chunks[i].as_ptr()) };
            // SAFETY: `p1_chunks[i]` is a valid `&[u8; 16]` (length asserted equal to `code`).
            let vp1 = unsafe { vld1q_u8(p1_chunks[i].as_ptr()) };
            // SAFETY: `p2_chunks[i]` is a valid `&[u8; 16]` (length asserted equal to `code`).
            let vp2 = unsafe { vld1q_u8(p2_chunks[i].as_ptr()) };
            // SAFETY: `p3_chunks[i]` is a valid `&[u8; 16]` (length asserted equal to `code`).
            let vp3 = unsafe { vld1q_u8(p3_chunks[i].as_ptr()) };

            acc8_c = vaddq_u8(acc8_c, vcntq_u8(vc));
            acc8_0 = vaddq_u8(acc8_0, vcntq_u8(vandq_u8(vc, vp0)));
            acc8_1 = vaddq_u8(acc8_1, vcntq_u8(vandq_u8(vc, vp1)));
            acc8_2 = vaddq_u8(acc8_2, vcntq_u8(vandq_u8(vc, vp2)));
            acc8_3 = vaddq_u8(acc8_3, vcntq_u8(vandq_u8(vc, vp3)));
            i += 1;
        }

        acc16_c = vpadalq_u8(acc16_c, acc8_c);
        acc16_0 = vpadalq_u8(acc16_0, acc8_0);
        acc16_1 = vpadalq_u8(acc16_1, acc8_1);
        acc16_2 = vpadalq_u8(acc16_2, acc8_2);
        acc16_3 = vpadalq_u8(acc16_3, acc8_3);
    }

    acc32_c = vpadalq_u16(acc32_c, acc16_c);
    acc32_0 = vpadalq_u16(acc32_0, acc16_0);
    acc32_1 = vpadalq_u16(acc32_1, acc16_1);
    acc32_2 = vpadalq_u16(acc32_2, acc16_2);
    acc32_3 = vpadalq_u16(acc32_3, acc16_3);

    let mut pop_c = vaddlvq_u32(acc32_c) as u32;
    let mut pop_0 = vaddlvq_u32(acc32_0) as u32;
    let mut pop_1 = vaddlvq_u32(acc32_1) as u32;
    let mut pop_2 = vaddlvq_u32(acc32_2) as u32;
    let mut pop_3 = vaddlvq_u32(acc32_3) as u32;

    for j in 0..c_tail.len() {
        let c = c_tail[j];
        pop_c += c.count_ones();
        pop_0 += (c & p0_tail[j]).count_ones();
        pop_1 += (c & p1_tail[j]).count_ones();
        pop_2 += (c & p2_tail[j]).count_ones();
        pop_3 += (c & p3_tail[j]).count_ones();
    }

    BitplaneAccum {
        weighted_dot: pop_0 + (pop_1 << 1) + (pop_2 << 2) + (pop_3 << 3),
        code_popcount: pop_c,
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn popcount_bytes_avx512(code: &[u8]) -> u32 {
    use std::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_loadu_si512, _mm512_popcnt_epi64, _mm512_setzero_si512,
        _mm512_storeu_si512,
    };

    let (chunks, tail) = code.as_chunks::<64>();
    let mut acc = _mm512_setzero_si512();
    for chunk in chunks {
        // SAFETY: `chunk` is a valid `&[u8; 64]`; unaligned load reads exactly 64 bytes.
        let v = unsafe { _mm512_loadu_si512(chunk.as_ptr().cast::<__m512i>()) };
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(v));
    }

    let mut lanes = [0u64; 8];
    // SAFETY: `lanes` holds 64 bytes (`[u64; 8]`); unaligned store writes exactly 64 bytes.
    unsafe {
        _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), acc);
    }
    let mut sum = lanes.iter().sum::<u64>() as u32;
    sum += popcount_bytes_scalar(tail);
    sum
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn popcount_and_avx512(a: &[u8], b: &[u8]) -> u32 {
    use std::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_and_si512, _mm512_loadu_si512, _mm512_popcnt_epi64,
        _mm512_setzero_si512, _mm512_storeu_si512,
    };

    let (a_chunks, a_tail) = a.as_chunks::<64>();
    let (b_chunks, b_tail) = b.as_chunks::<64>();
    let mut acc = _mm512_setzero_si512();
    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        // SAFETY: `ac` is a valid `&[u8; 64]`; unaligned load reads exactly 64 bytes.
        let va = unsafe { _mm512_loadu_si512(ac.as_ptr().cast::<__m512i>()) };
        // SAFETY: `bc` is a valid `&[u8; 64]` (`a.len() == b.len()`).
        let vb = unsafe { _mm512_loadu_si512(bc.as_ptr().cast::<__m512i>()) };
        acc = _mm512_add_epi64(acc, _mm512_popcnt_epi64(_mm512_and_si512(va, vb)));
    }

    let mut lanes = [0u64; 8];
    // SAFETY: `lanes` holds 64 bytes (`[u64; 8]`); unaligned store writes exactly 64 bytes.
    unsafe {
        _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), acc);
    }
    let mut sum = lanes.iter().sum::<u64>() as u32;
    sum += popcount_and_scalar(a_tail, b_tail);
    sum
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512vpopcntdq")]
unsafe fn dot_4bitplane_with_popcount_avx512(code: &[u8], planes: [&[u8]; 4]) -> BitplaneAccum {
    use std::arch::x86_64::{
        __m512i, _mm512_add_epi64, _mm512_and_si512, _mm512_loadu_si512, _mm512_popcnt_epi64,
        _mm512_setzero_si512, _mm512_storeu_si512,
    };

    let (c_chunks, c_tail) = code.as_chunks::<64>();
    let (p0_chunks, p0_tail) = planes[0].as_chunks::<64>();
    let (p1_chunks, p1_tail) = planes[1].as_chunks::<64>();
    let (p2_chunks, p2_tail) = planes[2].as_chunks::<64>();
    let (p3_chunks, p3_tail) = planes[3].as_chunks::<64>();

    let mut acc_c = _mm512_setzero_si512();
    let mut acc_0 = _mm512_setzero_si512();
    let mut acc_1 = _mm512_setzero_si512();
    let mut acc_2 = _mm512_setzero_si512();
    let mut acc_3 = _mm512_setzero_si512();

    for i in 0..c_chunks.len() {
        // SAFETY: `c_chunks[i]` is a valid `&[u8; 64]`; loaded once for all 4 bitplanes.
        let vc = unsafe { _mm512_loadu_si512(c_chunks[i].as_ptr().cast::<__m512i>()) };
        // SAFETY: `p0_chunks[i]` is a valid `&[u8; 64]` (length asserted equal to `code`).
        let vp0 = unsafe { _mm512_loadu_si512(p0_chunks[i].as_ptr().cast::<__m512i>()) };
        // SAFETY: `p1_chunks[i]` is a valid `&[u8; 64]` (length asserted equal to `code`).
        let vp1 = unsafe { _mm512_loadu_si512(p1_chunks[i].as_ptr().cast::<__m512i>()) };
        // SAFETY: `p2_chunks[i]` is a valid `&[u8; 64]` (length asserted equal to `code`).
        let vp2 = unsafe { _mm512_loadu_si512(p2_chunks[i].as_ptr().cast::<__m512i>()) };
        // SAFETY: `p3_chunks[i]` is a valid `&[u8; 64]` (length asserted equal to `code`).
        let vp3 = unsafe { _mm512_loadu_si512(p3_chunks[i].as_ptr().cast::<__m512i>()) };

        acc_c = _mm512_add_epi64(acc_c, _mm512_popcnt_epi64(vc));
        acc_0 = _mm512_add_epi64(acc_0, _mm512_popcnt_epi64(_mm512_and_si512(vc, vp0)));
        acc_1 = _mm512_add_epi64(acc_1, _mm512_popcnt_epi64(_mm512_and_si512(vc, vp1)));
        acc_2 = _mm512_add_epi64(acc_2, _mm512_popcnt_epi64(_mm512_and_si512(vc, vp2)));
        acc_3 = _mm512_add_epi64(acc_3, _mm512_popcnt_epi64(_mm512_and_si512(vc, vp3)));
    }

    let mut lanes = [0u64; 8];
    // SAFETY: `lanes` holds 64 bytes (`[u64; 8]`).
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), acc_c) };
    let pop_c = lanes.iter().sum::<u64>() as u32;
    // SAFETY: `lanes` holds 64 bytes (`[u64; 8]`).
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), acc_0) };
    let pop_0 = lanes.iter().sum::<u64>() as u32;
    // SAFETY: `lanes` holds 64 bytes (`[u64; 8]`).
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), acc_1) };
    let pop_1 = lanes.iter().sum::<u64>() as u32;
    // SAFETY: `lanes` holds 64 bytes (`[u64; 8]`).
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), acc_2) };
    let pop_2 = lanes.iter().sum::<u64>() as u32;
    // SAFETY: `lanes` holds 64 bytes (`[u64; 8]`).
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast::<__m512i>(), acc_3) };
    let pop_3 = lanes.iter().sum::<u64>() as u32;

    let tail_accum =
        dot_4bitplane_with_popcount_scalar(c_tail, [p0_tail, p1_tail, p2_tail, p3_tail]);
    BitplaneAccum {
        weighted_dot: pop_0 + (pop_1 << 1) + (pop_2 << 2) + (pop_3 << 3) + tail_accum.weighted_dot,
        code_popcount: pop_c + tail_accum.code_popcount,
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn csa256(
    a: std::arch::x86_64::__m256i,
    b: std::arch::x86_64::__m256i,
    c: std::arch::x86_64::__m256i,
) -> (std::arch::x86_64::__m256i, std::arch::x86_64::__m256i) {
    use std::arch::x86_64::{_mm256_and_si256, _mm256_or_si256, _mm256_xor_si256};

    let u = _mm256_xor_si256(a, b);
    let carry = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    let sum = _mm256_xor_si256(u, c);
    (carry, sum)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn popcnt256_nibble(v: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::{
        _mm256_add_epi8, _mm256_and_si256, _mm256_sad_epu8, _mm256_set1_epi8, _mm256_setr_epi8,
        _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
    };

    let lut = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3,
        3, 4,
    );
    let low_mask = _mm256_set1_epi8(0x0f);
    let lo = _mm256_and_si256(v, low_mask);
    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), low_mask);
    let counts = _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
    _mm256_sad_epu8(counts, _mm256_setzero_si256())
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
struct HarleySealAvx2 {
    total: std::arch::x86_64::__m256i,
    ones: std::arch::x86_64::__m256i,
    twos: std::arch::x86_64::__m256i,
    fours: std::arch::x86_64::__m256i,
    eights: std::arch::x86_64::__m256i,
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
impl HarleySealAvx2 {
    #[target_feature(enable = "avx2")]
    unsafe fn new() -> Self {
        let zero = std::arch::x86_64::_mm256_setzero_si256();
        Self {
            total: zero,
            ones: zero,
            twos: zero,
            fours: zero,
            eights: zero,
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn push_batch_16(&mut self, v: [std::arch::x86_64::__m256i; 16]) {
        use std::arch::x86_64::_mm256_add_epi64;

        // SAFETY: Caller holds `avx2` target feature inside this `#[target_feature(enable = "avx2")]` fn.
        let (twos_a, ones) = unsafe { csa256(self.ones, v[0], v[1]) };
        // SAFETY: `avx2` is enabled on this function.
        let (twos_b, ones) = unsafe { csa256(ones, v[2], v[3]) };
        // SAFETY: `avx2` is enabled on this function.
        let (fours_a, twos) = unsafe { csa256(self.twos, twos_a, twos_b) };

        // SAFETY: `avx2` is enabled on this function.
        let (twos_a, ones) = unsafe { csa256(ones, v[4], v[5]) };
        // SAFETY: `avx2` is enabled on this function.
        let (twos_b, ones) = unsafe { csa256(ones, v[6], v[7]) };
        // SAFETY: `avx2` is enabled on this function.
        let (fours_b, twos) = unsafe { csa256(twos, twos_a, twos_b) };
        // SAFETY: `avx2` is enabled on this function.
        let (eights_a, fours) = unsafe { csa256(self.fours, fours_a, fours_b) };

        // SAFETY: `avx2` is enabled on this function.
        let (twos_a, ones) = unsafe { csa256(ones, v[8], v[9]) };
        // SAFETY: `avx2` is enabled on this function.
        let (twos_b, ones) = unsafe { csa256(ones, v[10], v[11]) };
        // SAFETY: `avx2` is enabled on this function.
        let (fours_a, twos) = unsafe { csa256(twos, twos_a, twos_b) };

        // SAFETY: `avx2` is enabled on this function.
        let (twos_a, ones) = unsafe { csa256(ones, v[12], v[13]) };
        // SAFETY: `avx2` is enabled on this function.
        let (twos_b, ones) = unsafe { csa256(ones, v[14], v[15]) };
        // SAFETY: `avx2` is enabled on this function.
        let (fours_b, twos) = unsafe { csa256(twos, twos_a, twos_b) };
        // SAFETY: `avx2` is enabled on this function.
        let (eights_b, fours) = unsafe { csa256(fours, fours_a, fours_b) };

        // SAFETY: `avx2` is enabled on this function.
        let (sixteens, eights) = unsafe { csa256(self.eights, eights_a, eights_b) };

        self.ones = ones;
        self.twos = twos;
        self.fours = fours;
        self.eights = eights;
        // SAFETY: `avx2` is enabled on this function.
        let popped = unsafe { popcnt256_nibble(sixteens) };
        self.total = _mm256_add_epi64(self.total, popped);
    }

    #[target_feature(enable = "avx2")]
    unsafe fn finish_with_extra(self, extra: std::arch::x86_64::__m256i) -> u32 {
        use std::arch::x86_64::{
            __m256i, _mm256_add_epi64, _mm256_slli_epi64, _mm256_storeu_si256,
        };

        let mut total = _mm256_slli_epi64::<4>(self.total);
        // SAFETY: `avx2` is enabled on this function.
        let p8 = unsafe { popcnt256_nibble(self.eights) };
        total = _mm256_add_epi64(total, _mm256_slli_epi64::<3>(p8));
        // SAFETY: `avx2` is enabled on this function.
        let p4 = unsafe { popcnt256_nibble(self.fours) };
        total = _mm256_add_epi64(total, _mm256_slli_epi64::<2>(p4));
        // SAFETY: `avx2` is enabled on this function.
        let p2 = unsafe { popcnt256_nibble(self.twos) };
        total = _mm256_add_epi64(total, _mm256_slli_epi64::<1>(p2));
        // SAFETY: `avx2` is enabled on this function.
        let p1 = unsafe { popcnt256_nibble(self.ones) };
        total = _mm256_add_epi64(total, p1);
        total = _mm256_add_epi64(total, extra);

        let mut lanes = [0u64; 4];
        // SAFETY: `lanes` holds 32 bytes (`[u64; 4]`); unaligned store writes exactly 32 bytes.
        unsafe {
            _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), total);
        }
        lanes.iter().sum::<u64>() as u32
    }
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn popcount_bytes_avx2(code: &[u8]) -> u32 {
    use std::arch::x86_64::{__m256i, _mm256_add_epi64, _mm256_loadu_si256, _mm256_setzero_si256};

    let (chunks, tail) = code.as_chunks::<32>();
    // SAFETY: `avx2` is enabled on this function.
    let mut acc = unsafe { HarleySealAvx2::new() };
    let (batches, rem) = chunks.as_chunks::<16>();
    for batch in batches {
        let zero = _mm256_setzero_si256();
        let mut regs = [zero; 16];
        for (dst, chunk) in regs.iter_mut().zip(batch.iter()) {
            // SAFETY: `chunk` is a valid `&[u8; 32]`; unaligned load reads exactly 32 bytes.
            *dst = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast::<__m256i>()) };
        }
        // SAFETY: `avx2` is enabled on this function.
        unsafe { acc.push_batch_16(regs) };
    }

    let mut extra = _mm256_setzero_si256();
    for chunk in rem {
        // SAFETY: `chunk` is a valid `&[u8; 32]`; unaligned load reads exactly 32 bytes.
        let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast::<__m256i>()) };
        // SAFETY: `avx2` is enabled on this function.
        extra = _mm256_add_epi64(extra, unsafe { popcnt256_nibble(v) });
    }
    // SAFETY: `avx2` is enabled on this function.
    let sum = unsafe { acc.finish_with_extra(extra) };
    sum + popcount_bytes_scalar(tail)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn popcount_and_avx2(a: &[u8], b: &[u8]) -> u32 {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256, _mm256_setzero_si256,
    };

    let (a_chunks, a_tail) = a.as_chunks::<32>();
    let (b_chunks, b_tail) = b.as_chunks::<32>();
    // SAFETY: `avx2` is enabled on this function.
    let mut acc = unsafe { HarleySealAvx2::new() };
    let mut i = 0usize;
    while i + 16 <= a_chunks.len() {
        let zero = _mm256_setzero_si256();
        let mut regs = [zero; 16];
        for (lane, dst) in regs.iter_mut().enumerate() {
            let idx = i + lane;
            // SAFETY: `a_chunks[idx]` is a valid `&[u8; 32]`.
            let va = unsafe { _mm256_loadu_si256(a_chunks[idx].as_ptr().cast::<__m256i>()) };
            // SAFETY: `b_chunks[idx]` is a valid `&[u8; 32]` (`a.len() == b.len()`).
            let vb = unsafe { _mm256_loadu_si256(b_chunks[idx].as_ptr().cast::<__m256i>()) };
            *dst = _mm256_and_si256(va, vb);
        }
        // SAFETY: `avx2` is enabled on this function.
        unsafe { acc.push_batch_16(regs) };
        i += 16;
    }

    let mut extra = _mm256_setzero_si256();
    while i < a_chunks.len() {
        // SAFETY: `a_chunks[i]` is a valid `&[u8; 32]`.
        let va = unsafe { _mm256_loadu_si256(a_chunks[i].as_ptr().cast::<__m256i>()) };
        // SAFETY: `b_chunks[i]` is a valid `&[u8; 32]` (`a.len() == b.len()`).
        let vb = unsafe { _mm256_loadu_si256(b_chunks[i].as_ptr().cast::<__m256i>()) };
        let both = _mm256_and_si256(va, vb);
        // SAFETY: `avx2` is enabled on this function.
        let popped = unsafe { popcnt256_nibble(both) };
        extra = _mm256_add_epi64(extra, popped);
        i += 1;
    }

    // SAFETY: `avx2` is enabled on this function.
    let sum = unsafe { acc.finish_with_extra(extra) };
    sum + popcount_and_scalar(a_tail, b_tail)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn dot_4bitplane_with_popcount_avx2(code: &[u8], planes: [&[u8]; 4]) -> BitplaneAccum {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256, _mm256_setzero_si256,
    };

    let (c_chunks, c_tail) = code.as_chunks::<32>();
    let (p0_chunks, p0_tail) = planes[0].as_chunks::<32>();
    let (p1_chunks, p1_tail) = planes[1].as_chunks::<32>();
    let (p2_chunks, p2_tail) = planes[2].as_chunks::<32>();
    let (p3_chunks, p3_tail) = planes[3].as_chunks::<32>();

    // SAFETY: `avx2` is enabled on this function.
    let mut acc_c = unsafe { HarleySealAvx2::new() };
    // SAFETY: `avx2` is enabled on this function.
    let mut acc_0 = unsafe { HarleySealAvx2::new() };
    // SAFETY: `avx2` is enabled on this function.
    let mut acc_1 = unsafe { HarleySealAvx2::new() };
    // SAFETY: `avx2` is enabled on this function.
    let mut acc_2 = unsafe { HarleySealAvx2::new() };
    // SAFETY: `avx2` is enabled on this function.
    let mut acc_3 = unsafe { HarleySealAvx2::new() };

    let zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 16 <= c_chunks.len() {
        let mut rc = [zero; 16];
        let mut r0 = [zero; 16];
        let mut r1 = [zero; 16];
        let mut r2 = [zero; 16];
        let mut r3 = [zero; 16];

        for lane in 0..16 {
            let idx = i + lane;
            // SAFETY: `c_chunks[idx]` is a valid `&[u8; 32]`; loaded once for all 4 bitplanes.
            let vc = unsafe { _mm256_loadu_si256(c_chunks[idx].as_ptr().cast::<__m256i>()) };
            // SAFETY: `p0_chunks[idx]` is a valid `&[u8; 32]` (length asserted equal to `code`).
            let vp0 = unsafe { _mm256_loadu_si256(p0_chunks[idx].as_ptr().cast::<__m256i>()) };
            // SAFETY: `p1_chunks[idx]` is a valid `&[u8; 32]` (length asserted equal to `code`).
            let vp1 = unsafe { _mm256_loadu_si256(p1_chunks[idx].as_ptr().cast::<__m256i>()) };
            // SAFETY: `p2_chunks[idx]` is a valid `&[u8; 32]` (length asserted equal to `code`).
            let vp2 = unsafe { _mm256_loadu_si256(p2_chunks[idx].as_ptr().cast::<__m256i>()) };
            // SAFETY: `p3_chunks[idx]` is a valid `&[u8; 32]` (length asserted equal to `code`).
            let vp3 = unsafe { _mm256_loadu_si256(p3_chunks[idx].as_ptr().cast::<__m256i>()) };

            rc[lane] = vc;
            r0[lane] = _mm256_and_si256(vc, vp0);
            r1[lane] = _mm256_and_si256(vc, vp1);
            r2[lane] = _mm256_and_si256(vc, vp2);
            r3[lane] = _mm256_and_si256(vc, vp3);
        }

        // SAFETY: `avx2` is enabled on this function.
        unsafe { acc_c.push_batch_16(rc) };
        // SAFETY: `avx2` is enabled on this function.
        unsafe { acc_0.push_batch_16(r0) };
        // SAFETY: `avx2` is enabled on this function.
        unsafe { acc_1.push_batch_16(r1) };
        // SAFETY: `avx2` is enabled on this function.
        unsafe { acc_2.push_batch_16(r2) };
        // SAFETY: `avx2` is enabled on this function.
        unsafe { acc_3.push_batch_16(r3) };
        i += 16;
    }

    let mut ex_c = zero;
    let mut ex_0 = zero;
    let mut ex_1 = zero;
    let mut ex_2 = zero;
    let mut ex_3 = zero;
    while i < c_chunks.len() {
        // SAFETY: `c_chunks[i]` is a valid `&[u8; 32]`; loaded once for all 4 bitplanes.
        let vc = unsafe { _mm256_loadu_si256(c_chunks[i].as_ptr().cast::<__m256i>()) };
        // SAFETY: `p0_chunks[i]` is a valid `&[u8; 32]` (length asserted equal to `code`).
        let vp0 = unsafe { _mm256_loadu_si256(p0_chunks[i].as_ptr().cast::<__m256i>()) };
        // SAFETY: `p1_chunks[i]` is a valid `&[u8; 32]` (length asserted equal to `code`).
        let vp1 = unsafe { _mm256_loadu_si256(p1_chunks[i].as_ptr().cast::<__m256i>()) };
        // SAFETY: `p2_chunks[i]` is a valid `&[u8; 32]` (length asserted equal to `code`).
        let vp2 = unsafe { _mm256_loadu_si256(p2_chunks[i].as_ptr().cast::<__m256i>()) };
        // SAFETY: `p3_chunks[i]` is a valid `&[u8; 32]` (length asserted equal to `code`).
        let vp3 = unsafe { _mm256_loadu_si256(p3_chunks[i].as_ptr().cast::<__m256i>()) };

        // SAFETY: `avx2` is enabled on this function.
        ex_c = _mm256_add_epi64(ex_c, unsafe { popcnt256_nibble(vc) });
        let both = _mm256_and_si256(vc, vp0);
        // SAFETY: `avx2` is enabled on this function.
        ex_0 = _mm256_add_epi64(ex_0, unsafe { popcnt256_nibble(both) });
        let both = _mm256_and_si256(vc, vp1);
        // SAFETY: `avx2` is enabled on this function.
        ex_1 = _mm256_add_epi64(ex_1, unsafe { popcnt256_nibble(both) });
        let both = _mm256_and_si256(vc, vp2);
        // SAFETY: `avx2` is enabled on this function.
        ex_2 = _mm256_add_epi64(ex_2, unsafe { popcnt256_nibble(both) });
        let both = _mm256_and_si256(vc, vp3);
        // SAFETY: `avx2` is enabled on this function.
        ex_3 = _mm256_add_epi64(ex_3, unsafe { popcnt256_nibble(both) });
        i += 1;
    }

    // SAFETY: `avx2` is enabled on this function.
    let pop_c = unsafe { acc_c.finish_with_extra(ex_c) };
    // SAFETY: `avx2` is enabled on this function.
    let pop_0 = unsafe { acc_0.finish_with_extra(ex_0) };
    // SAFETY: `avx2` is enabled on this function.
    let pop_1 = unsafe { acc_1.finish_with_extra(ex_1) };
    // SAFETY: `avx2` is enabled on this function.
    let pop_2 = unsafe { acc_2.finish_with_extra(ex_2) };
    // SAFETY: `avx2` is enabled on this function.
    let pop_3 = unsafe { acc_3.finish_with_extra(ex_3) };

    let tail_accum =
        dot_4bitplane_with_popcount_scalar(c_tail, [p0_tail, p1_tail, p2_tail, p3_tail]);
    BitplaneAccum {
        weighted_dot: pop_0 + (pop_1 << 1) + (pop_2 << 2) + (pop_3 << 3) + tail_accum.weighted_dot,
        code_popcount: pop_c + tail_accum.code_popcount,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pattern_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 56) as u8
            })
            .collect()
    }

    #[test]
    fn resolve_checks_avx512vpopcntdq_separately_from_avx512f() {
        let skylake_x = SimdCaps {
            avx512f: true,
            avx512vpopcntdq: false,
            avx512vnni: false,
            avx2: true,
            neon: false,
            dotprod: false,
        };
        assert_eq!(
            BitplaneBackend::resolve(skylake_x),
            BitplaneBackend::Avx2HarleySeal
        );

        let avx512f_only = SimdCaps {
            avx512f: true,
            avx512vpopcntdq: false,
            avx512vnni: false,
            avx2: false,
            neon: false,
            dotprod: false,
        };
        assert_eq!(
            BitplaneBackend::resolve(avx512f_only),
            BitplaneBackend::Scalar
        );

        let vpop_without_f = SimdCaps {
            avx512f: false,
            avx512vpopcntdq: true,
            avx512vnni: false,
            avx2: true,
            neon: false,
            dotprod: false,
        };
        assert_eq!(
            BitplaneBackend::resolve(vpop_without_f),
            BitplaneBackend::Avx2HarleySeal
        );

        let icelake = SimdCaps {
            avx512f: true,
            avx512vpopcntdq: true,
            avx512vnni: true,
            avx2: true,
            neon: false,
            dotprod: false,
        };
        assert_eq!(
            BitplaneBackend::resolve(icelake),
            BitplaneBackend::Avx512Vpopcntdq
        );

        let neon_only = SimdCaps {
            neon: true,
            ..SimdCaps::scalar()
        };
        assert_eq!(
            BitplaneBackend::resolve(neon_only),
            BitplaneBackend::NeonVcnt
        );
        assert_eq!(
            BitplaneBackend::resolve(SimdCaps::scalar()),
            BitplaneBackend::Scalar
        );
    }

    #[test]
    fn kernels_match_scalar_and_harley_seal_portable() {
        let dims: &[usize] = if cfg!(miri) {
            &[64, 65, 128, 192, 256, 1024]
        } else {
            &[
                64, 65, 96, 127, 128, 192, 255, 256, 384, 511, 512, 768, 1024, 1536, 2048, 3072,
                4096, 4103, 8192,
            ]
        };

        let all_backends = [
            BitplaneBackend::Avx512Vpopcntdq,
            BitplaneBackend::Avx2HarleySeal,
            BitplaneBackend::NeonVcnt,
            BitplaneBackend::Scalar,
        ];

        for &dim in dims {
            let bytes = dim.div_ceil(8);
            let code = pattern_bytes(bytes, dim as u64 ^ 1);
            let p0 = pattern_bytes(bytes, dim as u64 ^ 2);
            let p1 = pattern_bytes(bytes, dim as u64 ^ 3);
            let p2 = pattern_bytes(bytes, dim as u64 ^ 4);
            let p3 = pattern_bytes(bytes, dim as u64 ^ 5);
            let planes = [p0.as_slice(), p1.as_slice(), p2.as_slice(), p3.as_slice()];

            let expected_pop = popcount_bytes_scalar(&code);
            let expected_and = popcount_and_scalar(&code, &p0);
            let expected_acc = dot_4bitplane_with_popcount_scalar(&code, planes);

            assert_eq!(popcount_bytes_harley_seal_portable(&code), expected_pop);
            assert_eq!(
                dot_4bitplane_with_popcount_harley_seal_portable(&code, planes),
                expected_acc
            );

            for backend in all_backends {
                assert_eq!(popcount_bytes(&code, backend), expected_pop);
                assert_eq!(popcount_and(&code, &p0, backend), expected_and);
                assert_eq!(
                    dot_4bitplane(&code, planes, backend),
                    expected_acc.weighted_dot
                );
                assert_eq!(
                    dot_4bitplane_with_popcount(&code, planes, backend),
                    expected_acc
                );
            }
        }
    }
}
