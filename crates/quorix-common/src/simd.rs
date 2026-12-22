//! Runtime CPU SIMD capability detection and `pulp::Arch` dispatch.
//!
//! Per `MASTER-PLAN.md §7.1`, `avx512vpopcntdq` is NEVER implied by `avx512f`
//! (e.g., Skylake-X / Cascade Lake expose AVX-512F without VPOPCNTDQ). Every SIMD extension flag
//! is probed independently at runtime so vector and execution kernels dispatch accurately.
//!
//! This module is 100% safe Rust (zero `unsafe`).

use std::fmt;

use pulp::{Arch, WithSimd};
use serde::{Deserialize, Serialize};

/// Highest canonical SIMD tier available for Quorix hot-path dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SimdLevel {
    /// x86-64 AVX-512F with independent AVX-512 VPOPCNTDQ support (Ice Lake, Zen 4+).
    #[serde(rename = "avx512_vpopcntdq")]
    Avx512Vpopcntdq,
    /// x86-64 AVX-512F without AVX-512 VPOPCNTDQ (e.g., Skylake-X / Cascade Lake).
    #[serde(rename = "avx512f")]
    Avx512F,
    /// x86-64 AVX2 (256-bit SIMD).
    #[serde(rename = "avx2")]
    Avx2,
    /// AArch64 NEON with dot-product (`SDOT`/`UDOT`) extension.
    #[serde(rename = "neon_dotprod")]
    NeonDotProd,
    /// AArch64 baseline NEON (128-bit SIMD).
    #[serde(rename = "neon")]
    Neon,
    /// Portable scalar fallback (also used unconditionally under Miri).
    #[serde(rename = "scalar")]
    Scalar,
}

impl SimdLevel {
    /// Returns the canonical lowercase identifier for logs, diagnostics, and `_nodes/info`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512Vpopcntdq => "avx512_vpopcntdq",
            Self::Avx512F => "avx512f",
            Self::Avx2 => "avx2",
            Self::NeonDotProd => "neon_dotprod",
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }

    /// Returns the nominal `f32` vector lane width for this SIMD tier.
    #[must_use]
    pub const fn f32_lanes(self) -> usize {
        match self {
            Self::Avx512Vpopcntdq | Self::Avx512F => 16,
            Self::Avx2 => 8,
            Self::NeonDotProd | Self::Neon => 4,
            Self::Scalar => 1,
        }
    }
}

impl fmt::Display for SimdLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Runtime-detected CPU SIMD feature flags built on top of [`pulp::Arch`].
///
/// `avx512vpopcntdq` and `avx512vnni` are tracked separately from `avx512f` so callers never
/// assume VPOPCNTDQ or VNNI availability solely because AVX-512F or `pulp::Arch` reports AVX-512.
///
/// # Examples
/// ```
/// use quorix_common::{SimdCaps, SimdLevel};
///
/// let scalar = SimdCaps::scalar();
/// assert_eq!(scalar.best_level(), SimdLevel::Scalar);
/// assert!(!scalar.supports_vpopcntdq());
///
/// let host = SimdCaps::detect();
/// let json = serde_json::to_string(&host).expect("serialize caps");
/// let round_trip: SimdCaps = serde_json::from_str(&json).expect("deserialize caps");
/// assert_eq!(host, round_trip);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct SimdCaps {
    /// x86-64 AVX-512 Foundation (`avx512f`).
    pub avx512f: bool,
    /// x86-64 AVX-512 Vector Population Count (`avx512vpopcntdq`), checked independently.
    pub avx512vpopcntdq: bool,
    /// x86-64 AVX-512 Vector Neural Network Instructions (`avx512vnni`), checked independently.
    pub avx512vnni: bool,
    /// x86-64 AVX2 (`avx2`).
    pub avx2: bool,
    /// AArch64 NEON / ASIMD (`neon`).
    pub neon: bool,
    /// AArch64 dot-product instructions (`dotprod`).
    pub dotprod: bool,
}

impl SimdCaps {
    /// Returns capabilities representing the portable scalar baseline (all flags `false`).
    #[must_use]
    pub const fn scalar() -> Self {
        Self {
            avx512f: false,
            avx512vpopcntdq: false,
            avx512vnni: false,
            avx2: false,
            neon: false,
            dotprod: false,
        }
    }

    /// Probes the host CPU's SIMD features at runtime.
    ///
    /// Under Miri (`#[cfg(miri)]`), unconditionally returns [`Self::scalar`] so verification stays
    /// deterministic and free of unsupported target-feature queries.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(miri)]
        {
            Self::scalar()
        }

        #[cfg(all(not(miri), target_arch = "x86_64"))]
        {
            Self {
                avx512f: std::arch::is_x86_feature_detected!("avx512f"),
                avx512vpopcntdq: std::arch::is_x86_feature_detected!("avx512vpopcntdq"),
                avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                neon: false,
                dotprod: false,
            }
        }

        #[cfg(all(not(miri), target_arch = "aarch64"))]
        {
            Self {
                avx512f: false,
                avx512vpopcntdq: false,
                avx512vnni: false,
                avx2: false,
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
            }
        }

        #[cfg(all(not(miri), not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
        {
            Self::scalar()
        }
    }

    /// Returns the highest canonical [`SimdLevel`] supported by these capability flags.
    #[must_use]
    pub const fn best_level(&self) -> SimdLevel {
        if self.avx512f && self.avx512vpopcntdq {
            SimdLevel::Avx512Vpopcntdq
        } else if self.avx512f {
            SimdLevel::Avx512F
        } else if self.avx2 {
            SimdLevel::Avx2
        } else if self.neon && self.dotprod {
            SimdLevel::NeonDotProd
        } else if self.neon {
            SimdLevel::Neon
        } else {
            SimdLevel::Scalar
        }
    }

    /// Returns `true` only when both `avx512f` and `avx512vpopcntdq` are available.
    #[must_use]
    pub const fn supports_vpopcntdq(&self) -> bool {
        self.avx512f && self.avx512vpopcntdq
    }

    /// Returns `true` only when both `avx512f` and `avx512vnni` are available.
    #[must_use]
    pub const fn supports_avx512_vnni(&self) -> bool {
        self.avx512f && self.avx512vnni
    }

    /// Returns `true` only when both `neon` and `dotprod` are available.
    #[must_use]
    pub const fn supports_neon_dotprod(&self) -> bool {
        self.neon && self.dotprod
    }

    /// Resolves the [`pulp::Arch`] dispatcher matching these capability flags on the current host.
    #[must_use]
    pub fn arch(&self) -> Arch {
        #[cfg(miri)]
        {
            Arch::Scalar
        }

        #[cfg(all(not(miri), target_arch = "x86_64"))]
        {
            if self.avx512f {
                Arch::new()
            } else if self.avx2 {
                pulp::x86::V3::try_new()
                    .map(Arch::V3)
                    .unwrap_or(Arch::Scalar)
            } else {
                Arch::Scalar
            }
        }

        #[cfg(all(not(miri), target_arch = "aarch64"))]
        {
            if self.neon { Arch::new() } else { Arch::Scalar }
        }

        #[cfg(all(not(miri), not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
        {
            Arch::Scalar
        }
    }

    /// Dispatches a [`pulp::WithSimd`] kernel using [`Self::arch`].
    pub fn dispatch<Op: WithSimd>(&self, op: Op) -> Op::Output {
        self.arch().dispatch(op)
    }
}

impl fmt::Display for SimdCaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let flags = [
            ("avx512f", self.avx512f),
            ("avx512vpopcntdq", self.avx512vpopcntdq),
            ("avx512vnni", self.avx512vnni),
            ("avx2", self.avx2),
            ("neon", self.neon),
            ("dotprod", self.dotprod),
        ];

        let mut wrote_any = false;
        for (name, enabled) in flags {
            if !enabled {
                continue;
            }
            if !wrote_any {
                write!(f, "{} (", self.best_level())?;
                wrote_any = true;
            } else {
                f.write_str(", ")?;
            }
            f.write_str(name)?;
        }

        if wrote_any {
            f.write_str(")")
        } else {
            f.write_str("scalar")
        }
    }
}

#[cfg(test)]
mod tests {
    use pulp::Simd;

    use super::*;

    struct ScaleF32<'a> {
        values: &'a mut [f32],
        factor: f32,
    }

    impl WithSimd for ScaleF32<'_> {
        type Output = ();

        #[inline(always)]
        fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
            let (head, tail) = S::as_mut_simd_f32s(self.values);
            let scale = simd.splat_f32s(self.factor);
            for lane in head {
                *lane = simd.mul_f32s(*lane, scale);
            }
            for item in tail {
                *item *= self.factor;
            }
        }
    }

    #[test]
    fn scalar_caps_defaults_and_dispatch() {
        let caps = SimdCaps::scalar();
        assert_eq!(caps, SimdCaps::default());
        assert!(!caps.avx512f);
        assert!(!caps.avx512vpopcntdq);
        assert!(!caps.avx512vnni);
        assert!(!caps.avx2);
        assert!(!caps.neon);
        assert!(!caps.dotprod);
        assert_eq!(caps.best_level(), SimdLevel::Scalar);
        assert_eq!(caps.best_level().f32_lanes(), 1);
        assert!(!caps.supports_vpopcntdq());
        assert!(!caps.supports_avx512_vnni());
        assert!(!caps.supports_neon_dotprod());
        assert_eq!(caps.to_string(), "scalar");

        let mut data: Vec<f32> = (0..37).map(|i| i as f32).collect();
        caps.dispatch(ScaleF32 {
            values: &mut data,
            factor: 2.5,
        });
        for (i, &val) in data.iter().enumerate() {
            assert_eq!(val, (i as f32) * 2.5);
        }
    }

    #[test]
    fn avx512vpopcntdq_is_independent_of_avx512f() {
        // Skylake-X / Cascade Lake: AVX-512F + AVX2 without VPOPCNTDQ.
        let skylake_x = SimdCaps {
            avx512f: true,
            avx512vpopcntdq: false,
            avx512vnni: false,
            avx2: true,
            neon: false,
            dotprod: false,
        };
        assert_eq!(skylake_x.best_level(), SimdLevel::Avx512F);
        assert_eq!(skylake_x.best_level().f32_lanes(), 16);
        assert!(!skylake_x.supports_vpopcntdq());
        assert!(!skylake_x.supports_avx512_vnni());
        assert_eq!(skylake_x.to_string(), "avx512f (avx512f, avx2)");

        // Ice Lake / Zen 4+: AVX-512F + VPOPCNTDQ + VNNI.
        let icelake = SimdCaps {
            avx512f: true,
            avx512vpopcntdq: true,
            avx512vnni: true,
            avx2: true,
            neon: false,
            dotprod: false,
        };
        assert_eq!(icelake.best_level(), SimdLevel::Avx512Vpopcntdq);
        assert!(icelake.supports_vpopcntdq());
        assert!(icelake.supports_avx512_vnni());
        assert_eq!(
            icelake.to_string(),
            "avx512_vpopcntdq (avx512f, avx512vpopcntdq, avx512vnni, avx2)"
        );

        // Synthetic misreported flag without AVX-512F must never claim VPOPCNTDQ AVX-512 tier.
        let vpop_without_f_with_avx2 = SimdCaps {
            avx512f: false,
            avx512vpopcntdq: true,
            avx512vnni: true,
            avx2: true,
            neon: false,
            dotprod: false,
        };
        assert_eq!(vpop_without_f_with_avx2.best_level(), SimdLevel::Avx2);
        assert!(!vpop_without_f_with_avx2.supports_vpopcntdq());
        assert!(!vpop_without_f_with_avx2.supports_avx512_vnni());

        let vpop_without_f_or_avx2 = SimdCaps {
            avx512f: false,
            avx512vpopcntdq: true,
            avx512vnni: false,
            avx2: false,
            neon: false,
            dotprod: false,
        };
        assert_eq!(vpop_without_f_or_avx2.best_level(), SimdLevel::Scalar);
        assert!(!vpop_without_f_or_avx2.supports_vpopcntdq());
    }

    #[test]
    fn arm64_neon_and_dotprod_resolution() {
        let neon_only = SimdCaps {
            neon: true,
            dotprod: false,
            ..SimdCaps::scalar()
        };
        assert_eq!(neon_only.best_level(), SimdLevel::Neon);
        assert_eq!(neon_only.best_level().f32_lanes(), 4);
        assert!(!neon_only.supports_neon_dotprod());
        assert_eq!(neon_only.to_string(), "neon (neon)");

        let neon_dotprod = SimdCaps {
            neon: true,
            dotprod: true,
            ..SimdCaps::scalar()
        };
        assert_eq!(neon_dotprod.best_level(), SimdLevel::NeonDotProd);
        assert_eq!(neon_dotprod.best_level().f32_lanes(), 4);
        assert!(neon_dotprod.supports_neon_dotprod());
        assert_eq!(neon_dotprod.to_string(), "neon_dotprod (neon, dotprod)");

        let dotprod_without_neon = SimdCaps {
            neon: false,
            dotprod: true,
            ..SimdCaps::scalar()
        };
        assert_eq!(dotprod_without_neon.best_level(), SimdLevel::Scalar);
        assert!(!dotprod_without_neon.supports_neon_dotprod());
    }

    #[test]
    fn live_host_detect_and_dispatch_match_scalar() {
        let caps = SimdCaps::detect();

        #[cfg(miri)]
        assert_eq!(caps, SimdCaps::scalar());

        #[cfg(all(not(miri), target_arch = "aarch64"))]
        {
            assert!(caps.neon);
            assert!(!caps.avx512f);
            assert!(!caps.avx512vpopcntdq);
            assert!(!caps.avx512vnni);
            assert!(!caps.avx2);
        }

        #[cfg(all(not(miri), target_arch = "x86_64"))]
        {
            assert!(!caps.neon);
            assert!(!caps.dotprod);
        }

        let mut actual: Vec<f32> = (0..129).map(|i| i as f32 * 0.5).collect();
        let expected: Vec<f32> = actual.iter().map(|&v| v * 3.0).collect();
        caps.dispatch(ScaleF32 {
            values: &mut actual,
            factor: 3.0,
        });
        assert_eq!(actual, expected);
    }

    #[test]
    fn serde_json_round_trip_for_levels_and_caps() {
        let levels = [
            (SimdLevel::Avx512Vpopcntdq, "\"avx512_vpopcntdq\""),
            (SimdLevel::Avx512F, "\"avx512f\""),
            (SimdLevel::Avx2, "\"avx2\""),
            (SimdLevel::NeonDotProd, "\"neon_dotprod\""),
            (SimdLevel::Neon, "\"neon\""),
            (SimdLevel::Scalar, "\"scalar\""),
        ];
        for (level, expected_json) in levels {
            let encoded = serde_json::to_string(&level).expect("serialize SimdLevel");
            assert_eq!(encoded, expected_json);
            assert_eq!(format!("\"{level}\""), expected_json);
            let decoded: SimdLevel = serde_json::from_str(&encoded).expect("deserialize SimdLevel");
            assert_eq!(decoded, level);
        }

        let sample = SimdCaps {
            avx512f: true,
            avx512vpopcntdq: false,
            avx512vnni: true,
            avx2: true,
            neon: false,
            dotprod: false,
        };
        let encoded = serde_json::to_string(&sample).expect("serialize SimdCaps");
        let decoded: SimdCaps = serde_json::from_str(&encoded).expect("deserialize SimdCaps");
        assert_eq!(decoded, sample);
    }
}
