//! Hayashibara Phi-Accrual failure detector.
//!
//! Uses a bounded sliding window of heartbeat inter-arrival times to estimate the normal
//! distribution of arrival delays and outputs a continuous suspicion level:
//!
//! ```text
//! phi(now_ms) = -log10(P(X >= elapsed_ms - acceptable_heartbeat_pause_ms))
//! ```
//!
//! Extreme upper-tail probabilities are computed directly in log space via the Laplace continued
//! fraction for the Mills ratio, keeping `phi` finite, accurate, and strictly monotonic without
//! ever producing `NaN` or underflowing to `0.0`.

use std::collections::VecDeque;

/// Default suspicion threshold matching OpenSearch/Akka-style Phi-Accrual detectors.
pub const DEFAULT_PHI_THRESHOLD: f64 = 8.0;
/// Default expected heartbeat interval in milliseconds.
pub const DEFAULT_HEARTBEAT_INTERVAL_MS: u64 = 1_000;
/// Default maximum number of inter-arrival samples retained in the sliding window.
pub const DEFAULT_MAX_SAMPLE_SIZE: usize = 200;
/// Default minimum standard-deviation floor in milliseconds.
///
/// Prevents low-jitter clusters from issuing false positives on transient ~100ms GC or network
/// scheduling pauses.
pub const DEFAULT_MIN_STD_DEV_MS: u64 = 100;
/// Default acceptable heartbeat pause grace buffer in milliseconds.
pub const DEFAULT_ACCEPTABLE_HEARTBEAT_PAUSE_MS: u64 = 0;

/// Configuration for [`PhiAccrualDetector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhiAccrualConfig {
    /// Suspicion threshold at which a node is considered unreachable.
    pub phi_threshold: f64,
    /// Expected interval between consecutive heartbeats in milliseconds.
    pub heartbeat_interval_ms: u64,
    /// Maximum number of inter-arrival samples kept in the sliding window.
    pub max_sample_size: usize,
    /// Lower bound on estimated standard deviation in milliseconds.
    pub min_std_dev_ms: u64,
    /// Additional grace buffer subtracted from elapsed time before computing `phi`.
    pub acceptable_heartbeat_pause_ms: u64,
}

impl Default for PhiAccrualConfig {
    fn default() -> Self {
        Self {
            phi_threshold: DEFAULT_PHI_THRESHOLD,
            heartbeat_interval_ms: DEFAULT_HEARTBEAT_INTERVAL_MS,
            max_sample_size: DEFAULT_MAX_SAMPLE_SIZE,
            min_std_dev_ms: DEFAULT_MIN_STD_DEV_MS,
            acceptable_heartbeat_pause_ms: DEFAULT_ACCEPTABLE_HEARTBEAT_PAUSE_MS,
        }
    }
}

impl PhiAccrualConfig {
    /// Returns a normalized copy with safe non-zero window size, threshold, and std-dev floor.
    #[must_use]
    pub fn sanitized(mut self) -> Self {
        if !self.phi_threshold.is_finite() || self.phi_threshold <= 0.0 {
            self.phi_threshold = DEFAULT_PHI_THRESHOLD;
        }
        if self.heartbeat_interval_ms == 0 {
            self.heartbeat_interval_ms = 1;
        }
        if self.max_sample_size == 0 {
            self.max_sample_size = 1;
        }
        if self.min_std_dev_ms == 0 {
            self.min_std_dev_ms = 1;
        }
        self
    }
}

/// Sliding-window Hayashibara Phi-Accrual failure detector for a single node.
#[derive(Debug, Clone)]
pub struct PhiAccrualDetector {
    config: PhiAccrualConfig,
    intervals: VecDeque<f64>,
    sum: f64,
    sum_sq: f64,
    last_heartbeat_ms: Option<u64>,
}

impl PhiAccrualDetector {
    /// Creates a new detector with no recorded heartbeats yet.
    #[must_use]
    pub fn new(config: PhiAccrualConfig) -> Self {
        let config = config.sanitized();
        Self {
            config,
            intervals: VecDeque::with_capacity(config.max_sample_size),
            sum: 0.0,
            sum_sq: 0.0,
            last_heartbeat_ms: None,
        }
    }

    /// Returns the sanitized configuration used by this detector.
    #[must_use]
    pub const fn config(&self) -> PhiAccrualConfig {
        self.config
    }

    /// Returns the timestamp of the most recently accepted heartbeat, if any.
    #[must_use]
    pub const fn last_heartbeat_ms(&self) -> Option<u64> {
        self.last_heartbeat_ms
    }

    /// Returns the number of inter-arrival samples currently in the sliding window.
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.intervals.len()
    }

    /// Records a heartbeat observed at `timestamp_ms`.
    ///
    /// Out-of-order or duplicate timestamps (`timestamp_ms <= last_heartbeat_ms`) are ignored so
    /// they cannot shrink the estimated mean or standard deviation.
    pub fn record_heartbeat(&mut self, timestamp_ms: u64) {
        if let Some(last) = self.last_heartbeat_ms {
            if timestamp_ms <= last {
                return;
            }
            let interval = (timestamp_ms - last) as f64;
            if self.intervals.len() == self.config.max_sample_size
                && let Some(evicted) = self.intervals.pop_front()
            {
                self.sum -= evicted;
                self.sum_sq -= evicted * evicted;
            }
            self.intervals.push_back(interval);
            self.sum += interval;
            self.sum_sq += interval * interval;
        }
        self.last_heartbeat_ms = Some(timestamp_ms);
    }

    /// Returns the current `(mean_ms, std_dev_ms)` estimate.
    ///
    /// When no inter-arrival samples have been observed yet, bootstraps from
    /// `heartbeat_interval_ms` with a std-dev of at least `min_std_dev_ms`.
    #[must_use]
    pub fn distribution(&self) -> (f64, f64) {
        let min_std_dev = self.config.min_std_dev_ms as f64;
        if self.intervals.is_empty() {
            let mean = self.config.heartbeat_interval_ms as f64;
            let std_dev = (mean / 4.0).max(min_std_dev);
            return (mean, std_dev);
        }

        let n = self.intervals.len() as f64;
        let mean = (self.sum / n).max(1.0);
        // Clamp variance to >= 0 to protect against floating-point cancellation when all samples
        // are identical.
        let variance = (self.sum_sq / n - mean * mean).max(0.0);
        let std_dev = variance.sqrt().max(min_std_dev);
        (mean, std_dev)
    }

    /// Computes the Hayashibara suspicion level `phi(now_ms)`.
    ///
    /// Returns `0.0` if no heartbeat has been recorded yet. Guaranteed to return a finite,
    /// non-negative value (never `NaN` or `inf`).
    #[must_use]
    pub fn phi(&self, now_ms: u64) -> f64 {
        let Some(last) = self.last_heartbeat_ms else {
            return 0.0;
        };

        let elapsed_ms = now_ms.saturating_sub(last) as f64;
        let adjusted_ms = elapsed_ms - self.config.acceptable_heartbeat_pause_ms as f64;
        let (mean, std_dev) = self.distribution();
        let z = (adjusted_ms - mean) / std_dev;
        let phi = neg_log10_normal_upper_tail(z);

        if phi.is_finite() && phi > 0.0 {
            phi
        } else {
            0.0
        }
    }

    /// Returns `true` when `self.phi(now_ms) >= self.config.phi_threshold`.
    #[must_use]
    pub fn is_unavailable(&self, now_ms: u64) -> bool {
        self.phi(now_ms) >= self.config.phi_threshold
    }
}

/// Computes `-log10(1.0 - CDF(z))` for a standard normal variable `Z ~ N(0, 1)`.
///
/// For `z < 2.0`, uses Abramowitz & Stegun formula 26.2.17 (max absolute error `< 7.5e-8`).
/// For `z >= 2.0`, computes the log upper tail directly using the Laplace continued fraction for
/// the Mills ratio `R(z) = P(Z >= z) / phi(z)` so extreme values remain finite, accurate, and
/// strictly monotonic without underflowing to `0.0`.
#[must_use]
pub fn neg_log10_normal_upper_tail(z: f64) -> f64 {
    if z.is_nan() {
        return 0.0;
    }
    if z >= 2.0 {
        // Compute ln(R(z)) where R(z) = 1 / (z + 1 / (z + 2 / (z + ...))) via backward evaluation.
        const STEPS: usize = 32;
        let mut cf = 0.0_f64;
        for k in (1..=STEPS).rev() {
            cf = (k as f64) / (z + cf);
        }
        let mills = 1.0 / (z + cf);
        let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
        let ln_tail = -0.5 * z * z - half_ln_2pi + mills.ln();
        let phi = -ln_tail / std::f64::consts::LN_10;
        return if phi.is_finite() && phi > 0.0 {
            phi
        } else {
            0.0
        };
    }

    let abs_z = z.abs();
    let t = 1.0 / (1.0 + 0.231_641_9 * abs_z);
    let poly = t
        * (0.319_381_530
            + t * (-0.356_563_782
                + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let pdf = inv_sqrt_2pi * (-0.5 * abs_z * abs_z).exp();
    let tail = if z >= 0.0 {
        pdf * poly
    } else {
        1.0 - pdf * poly
    };

    let clamped = tail.clamp(f64::MIN_POSITIVE, 1.0);
    let phi = -clamped.log10();
    if phi.is_finite() && phi > 0.0 {
        phi
    } else {
        0.0
    }
}
