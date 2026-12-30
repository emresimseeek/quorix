//! HNSW configuration, search parameters, quantization selector, and build concurrency limiter.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use quorix_common::CancellationToken;

use crate::{DistanceMetric, VectorError};

/// Quantization layout backing zero-copy `in_memory` HNSW neighbor scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum HnswQuantization {
    /// 1-bit RaBitQ (`4-bitplane VPOPCNTDQ` / AVX2 / NEON `vcntq_u8`).
    RaBitQ1 = 1,
    /// 2-bit RaBitQ/OSQ (`VNNI` / AVX2 / NEON `UDOT`).
    RaBitQ2 = 2,
    /// 4-bit RaBitQ/OSQ (`VNNI` / AVX2 / NEON `UDOT`).
    RaBitQ4 = 3,
    /// 8-bit scalar quantization (`VNNI` / AVX2 / NEON `UDOT`).
    Sq8 = 4,
    /// IEEE 754 binary16 (`vcvt_f32_f16` / AVX-512 / F16C).
    Fp16 = 5,
    /// Full FP32 (`AVX-512F` / `AVX2+FMA` / `NEON`).
    Fp32 = 6,
}

impl HnswQuantization {
    /// Decodes a persisted quantization tag byte.
    pub fn from_tag(tag: u8) -> Result<Self, VectorError> {
        match tag {
            1 => Ok(Self::RaBitQ1),
            2 => Ok(Self::RaBitQ2),
            3 => Ok(Self::RaBitQ4),
            4 => Ok(Self::Sq8),
            5 => Ok(Self::Fp16),
            6 => Ok(Self::Fp32),
            other => Err(VectorError::InvalidHnswFormat(format!(
                "unknown HNSW quantization tag {other}"
            ))),
        }
    }
}

/// Construction parameters for [`crate::hnsw::HnswIndex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HnswConfig {
    /// Maximum bidirectional neighbors per node on upper layers (`>= 2`; layer 0 uses `2 * m`).
    pub m: usize,
    /// Dynamic candidate list size during graph construction.
    pub ef_construction: usize,
    /// Distance metric optimized by the graph.
    pub metric: DistanceMetric,
    /// Quantized representation stored once per vector in memory.
    pub quantization: HnswQuantization,
    /// Block-FHT width (`64`, `128`, or `256`) for quantized stores.
    pub block_size: usize,
    /// Deterministic PRNG seed for level generation and Block-FHT rotation.
    pub seed: u64,
    /// Number of builder worker threads (`1` guarantees strict bit-for-bit determinism).
    pub num_threads: usize,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 128,
            metric: DistanceMetric::L2,
            quantization: HnswQuantization::RaBitQ4,
            block_size: 256,
            seed: 0x51a7_0061,
            num_threads: 1,
        }
    }
}

impl HnswConfig {
    /// Layer-0 maximum neighbor count (`2 * m`).
    #[must_use]
    pub const fn m0(self) -> usize {
        self.m * 2
    }

    /// Validates configuration bounds before construction.
    pub fn validate(self) -> Result<Self, VectorError> {
        if self.m < 2 {
            return Err(VectorError::InvalidHnswConfig(format!(
                "m must be >= 2, got {}",
                self.m
            )));
        }
        if self.ef_construction == 0 {
            return Err(VectorError::InvalidHnswConfig(
                "ef_construction must be > 0".to_owned(),
            ));
        }
        if self.num_threads == 0 {
            return Err(VectorError::InvalidHnswConfig(
                "num_threads must be >= 1".to_owned(),
            ));
        }
        Ok(Self {
            ef_construction: self.ef_construction.max(self.m),
            ..self
        })
    }
}

/// OpenSearch k-NN 3.10.1.0 `RescoreContext.MIN_FIRST_PASS_RESULTS`.
pub const RESCORE_MIN_FIRST_PASS_RESULTS: usize = 100;
/// OpenSearch k-NN 3.10.1.0 `RescoreContext.MAX_FIRST_PASS_RESULTS`.
pub const RESCORE_MAX_FIRST_PASS_RESULTS: usize = 10_000;
/// OpenSearch k-NN 3.10.1.0 `RescoreContext.DIMENSION_THRESHOLD_768`.
pub const RESCORE_DIM_THRESHOLD_768: usize = 768;
/// OpenSearch k-NN 3.10.1.0 `RescoreContext.DIMENSION_THRESHOLD_1000`.
pub const RESCORE_DIM_THRESHOLD_1000: usize = 1_000;
/// OpenSearch k-NN 3.10.1.0 `RescoreContext.OVERSAMPLE_FACTOR_BELOW_768`.
pub const RESCORE_OVERSAMPLE_BELOW_768: f32 = 3.0;
/// OpenSearch k-NN 3.10.1.0 `RescoreContext.OVERSAMPLE_FACTOR_768`.
pub const RESCORE_OVERSAMPLE_768_TO_999: f32 = 2.0;
/// OpenSearch k-NN 3.10.1.0 `RescoreContext.OVERSAMPLE_FACTOR_1000`.
pub const RESCORE_OVERSAMPLE_1000_PLUS: f32 = 1.0;

/// Exact port of OpenSearch k-NN 3.10.1.0 `RescoreContext.getFirstPassK(finalK, dimension)`.
///
/// When `!user_provided && allow_override`, selects the dimension-based oversample factor
/// (`< 768 -> 3.0`, `768..1000 -> 2.0`, `>= 1000 -> 1.0`). Clamps the Stage-1 candidate count to
/// `[RESCORE_MIN_FIRST_PASS_RESULTS, RESCORE_MAX_FIRST_PASS_RESULTS]`.
#[must_use]
pub fn rescore_first_pass_k(
    final_k: usize,
    dimension: usize,
    oversample_factor: f32,
    user_provided: bool,
    allow_override: bool,
) -> usize {
    let eff_factor = if !user_provided && allow_override {
        if dimension >= RESCORE_DIM_THRESHOLD_1000 {
            RESCORE_OVERSAMPLE_1000_PLUS
        } else if dimension >= RESCORE_DIM_THRESHOLD_768 {
            RESCORE_OVERSAMPLE_768_TO_999
        } else {
            RESCORE_OVERSAMPLE_BELOW_768
        }
    } else if oversample_factor.is_finite() && oversample_factor >= 1.0 {
        oversample_factor
    } else {
        1.0
    };
    let raw = (final_k as f32 * eff_factor).ceil() as usize;
    raw.clamp(
        RESCORE_MIN_FIRST_PASS_RESULTS,
        RESCORE_MAX_FIRST_PASS_RESULTS,
    )
}

/// Query-time parameters for lock-free HNSW best-first search and oversampled rescoring.
#[derive(Debug, Clone)]
pub struct HnswSearchParams {
    /// Requested top-`k` results.
    pub k: usize,
    /// Beam width during layer-0 best-first search.
    pub ef_search: usize,
    /// Oversample multiplier for Stage-2 exact FP32 rescoring (`candidate_limit = ceil(k * f)`).
    pub oversample_factor: f32,
    /// Minimum Stage-1 candidate count when rescoring (`RESCORE_MIN_FIRST_PASS_RESULTS` = 100).
    pub min_first_pass_results: usize,
    /// Optional cooperative cancellation token checked every 64 popped candidates.
    pub cancel: Option<CancellationToken>,
}

impl HnswSearchParams {
    /// Creates default search parameters for `k` hits (`ef_search = 100`, `oversample = 3.0`).
    #[must_use]
    pub fn new(k: usize) -> Self {
        Self {
            k,
            ef_search: 100.max(k),
            oversample_factor: 3.0,
            min_first_pass_results: 0,
            cancel: None,
        }
    }

    /// Sets `ef_search`.
    #[must_use]
    pub fn with_ef_search(mut self, ef_search: usize) -> Self {
        self.ef_search = ef_search;
        self
    }

    /// Sets `oversample_factor` for Stage-2 FP32 rescoring.
    #[must_use]
    pub fn with_oversample_factor(mut self, oversample_factor: f32) -> Self {
        self.oversample_factor = oversample_factor;
        self
    }

    /// Sets the lower bound on Stage-1 candidates (`RescoreContext.MIN_FIRST_PASS_RESULTS`).
    #[must_use]
    pub fn with_min_first_pass_results(mut self, min_first_pass_results: usize) -> Self {
        self.min_first_pass_results = min_first_pass_results;
        self
    }

    /// Attaches a cooperative [`CancellationToken`].
    #[must_use]
    pub fn with_cancel(mut self, cancel: CancellationToken) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Number of Stage-1 candidates to return (`>= k` when `k > 0`).
    #[must_use]
    pub fn candidate_limit(&self) -> usize {
        if self.k == 0 {
            return 0;
        }
        let factor = if self.oversample_factor.is_finite() && self.oversample_factor > 1.0 {
            self.oversample_factor
        } else {
            1.0
        };
        let raw = (self.k as f32 * factor).ceil() as usize;
        if self.min_first_pass_results > 0 {
            raw.clamp(self.min_first_pass_results, RESCORE_MAX_FIRST_PASS_RESULTS)
                .max(self.k)
        } else {
            raw.max(self.k)
        }
    }

    /// Effective beam width used during layer-0 traversal.
    #[must_use]
    pub fn effective_ef(&self) -> usize {
        self.ef_search.max(self.candidate_limit())
    }
}

/// Bounds concurrent HNSW graph constructions to avoid merge-time CPU/RAM spikes.
#[derive(Debug)]
pub struct HnswBuildLimiter {
    max_concurrent: usize,
    active: AtomicUsize,
}

impl HnswBuildLimiter {
    /// Creates a limiter permitting at most `max_concurrent` simultaneous graph builds.
    #[must_use]
    pub const fn new(max_concurrent: usize) -> Self {
        Self {
            max_concurrent: if max_concurrent == 0 {
                1
            } else {
                max_concurrent
            },
            active: AtomicUsize::new(0),
        }
    }

    /// Maximum concurrent graph builds permitted.
    #[must_use]
    pub const fn max_concurrent(&self) -> usize {
        self.max_concurrent
    }

    /// Currently active graph builds.
    #[must_use]
    pub fn active_builds(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    /// Attempts to reserve a build slot, returning `None` if at capacity.
    #[must_use]
    pub fn try_acquire(&self) -> Option<HnswBuildPermit<'_>> {
        let mut current = self.active.load(Ordering::Acquire);
        loop {
            if current >= self.max_concurrent {
                return None;
            }
            match self.active.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(HnswBuildPermit { limiter: self }),
                Err(observed) => current = observed,
            }
        }
    }
}

/// RAII build slot permit released automatically on drop.
#[derive(Debug)]
pub struct HnswBuildPermit<'a> {
    limiter: &'a HnswBuildLimiter,
}

impl Drop for HnswBuildPermit<'_> {
    fn drop(&mut self) {
        self.limiter.active.fetch_sub(1, Ordering::Release);
    }
}

/// Node-wide shared thread budget ensuring concurrent HNSW flushes and merges never multiply
/// `knn.algo_param.index_thread_qty`.
#[derive(Debug, Default)]
pub struct HnswThreadBudget {
    in_flight: Mutex<usize>,
    available: Condvar,
}

impl HnswThreadBudget {
    /// Creates an empty thread budget with zero in-flight workers.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            in_flight: Mutex::new(0),
            available: Condvar::new(),
        }
    }

    /// Acquires `1..=max_total` worker threads so total concurrent HNSW build threads stay within
    /// `max_total`. Waits cleanly while at capacity and returns [`VectorError::Cancelled`] if
    /// `cancel` becomes `true`.
    pub fn acquire(
        &self,
        max_total: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<HnswThreadPermit<'_>, VectorError> {
        let cap = max_total.max(1);
        let mut guard = self.in_flight.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err(VectorError::Cancelled);
            }
            if *guard < cap {
                let granted = cap - *guard;
                *guard += granted;
                return Ok(HnswThreadPermit {
                    budget: self,
                    threads: granted,
                });
            }
            let (g, _) = self
                .available
                .wait_timeout(guard, Duration::from_millis(50))
                .unwrap_or_else(|p| p.into_inner());
            guard = g;
        }
    }
}

/// RAII thread-budget reservation releasing its granted worker count on drop.
#[derive(Debug)]
pub struct HnswThreadPermit<'a> {
    budget: &'a HnswThreadBudget,
    threads: usize,
}

impl HnswThreadPermit<'_> {
    /// Number of worker threads granted for this HNSW build.
    #[must_use]
    pub const fn threads(&self) -> usize {
        self.threads
    }
}

impl Drop for HnswThreadPermit<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .budget
            .in_flight
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *guard = guard.saturating_sub(self.threads);
        self.budget.available.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn thread_budget_caps_total_and_honors_cancel() {
        let default_qty = crate::default_knn_index_thread_qty();
        assert!(
            (1..=4).contains(&default_qty),
            "default qty {default_qty} out of 1..=4"
        );

        let budget = Arc::new(HnswThreadBudget::new());
        let p1 = budget.acquire(2, None).expect("first permit");
        assert_eq!(p1.threads(), 2);

        let cancel = Arc::new(AtomicBool::new(true));
        let err = budget.acquire(2, Some(&cancel)).unwrap_err();
        assert!(matches!(err, VectorError::Cancelled));

        let b2 = Arc::clone(&budget);
        let waiter = thread::spawn(move || {
            let p2 = b2.acquire(2, None).expect("second permit after release");
            assert_eq!(p2.threads(), 2);
        });
        thread::sleep(Duration::from_millis(20));
        drop(p1);
        waiter.join().expect("waiter finished");
    }
}
