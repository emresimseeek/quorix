//! Bounded lock-free Count-Min Sketch frequency admission gate.
//!
//! Prevents one-off scan queries from polluting S3-FIFO caches by requiring an entry key hash to
//! reach `min_hits_to_admit` (default: `2`) before admission into the backing cache.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Default minimum access count before a key is admitted to the cache.
pub const DEFAULT_MIN_HITS_TO_ADMIT: u8 = 2;

/// Default width (number of 1-byte saturating counters per row) of the Count-Min Sketch.
pub const DEFAULT_SKETCH_WIDTH: usize = 4096;

/// Default number of independent hash rows in the Count-Min Sketch.
pub const DEFAULT_SKETCH_ROWS: usize = 4;

/// Configuration for [`FrequencyAdmission`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionConfig {
    /// Minimum observed hits (inclusive) required before admitting a key.
    ///
    /// A value of `0` or `1` admits on the first observation. The default is `2`, rejecting
    /// one-off scan queries on their first sight and admitting on their second.
    pub min_hits_to_admit: u8,
    /// Number of counters per sketch row (rounded up to a power of two, minimum `16`).
    pub width: usize,
    /// Number of independent hash rows in the sketch (minimum `1`).
    pub rows: usize,
    /// Total observations before halving all counters (TinyLFU-style aging).
    pub reset_after_observations: u64,
}

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            min_hits_to_admit: DEFAULT_MIN_HITS_TO_ADMIT,
            width: DEFAULT_SKETCH_WIDTH,
            rows: DEFAULT_SKETCH_ROWS,
            reset_after_observations: (DEFAULT_SKETCH_WIDTH as u64) * 16,
        }
    }
}

impl AdmissionConfig {
    /// Creates an admission config requiring `min_hits_to_admit` observations before admitting.
    #[must_use]
    pub fn with_min_hits(mut self, min_hits_to_admit: u8) -> Self {
        self.min_hits_to_admit = min_hits_to_admit;
        self
    }

    /// Sets the counter width per row.
    #[must_use]
    pub fn with_width(mut self, width: usize) -> Self {
        self.width = width;
        self
    }

    /// Sets the number of independent hash rows.
    #[must_use]
    pub fn with_rows(mut self, rows: usize) -> Self {
        self.rows = rows;
        self
    }

    /// Sets the observation interval for counter halving.
    #[must_use]
    pub fn with_reset_interval(mut self, reset_after_observations: u64) -> Self {
        self.reset_after_observations = reset_after_observations;
        self
    }
}

/// Fixed-memory, lock-free Count-Min Sketch used to gate cache admission on repeated accesses.
///
/// Memory usage is strictly bounded to `rows * width.next_power_of_two()` bytes (16 KiB with
/// defaults). Every counter uses saturating `u8` arithmetic and is periodically halved every
/// `reset_after_observations` accesses so stale hot keys decay naturally.
#[derive(Debug)]
pub struct FrequencyAdmission {
    min_hits_to_admit: u8,
    width: usize,
    width_mask: usize,
    rows: usize,
    reset_after_observations: u64,
    counters: Box<[AtomicU8]>,
    observations: AtomicU64,
    admissions: AtomicU64,
    rejections: AtomicU64,
}

impl FrequencyAdmission {
    /// Builds a new [`FrequencyAdmission`] gate from `config`.
    #[must_use]
    pub fn new(config: AdmissionConfig) -> Self {
        let width = config.width.max(16).next_power_of_two();
        let rows = config.rows.max(1);
        let total = width.checked_mul(rows).expect("sketch dimensions overflow");
        let counters = (0..total)
            .map(|_| AtomicU8::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let reset_after_observations = config
            .reset_after_observations
            .max((width as u64).saturating_mul(2));

        Self {
            min_hits_to_admit: config.min_hits_to_admit,
            width,
            width_mask: width - 1,
            rows,
            reset_after_observations,
            counters,
            observations: AtomicU64::new(0),
            admissions: AtomicU64::new(0),
            rejections: AtomicU64::new(0),
        }
    }

    /// Returns the configured minimum hits threshold.
    #[must_use]
    pub const fn min_hits_to_admit(&self) -> u8 {
        self.min_hits_to_admit
    }

    /// Returns the bounded backing counter memory in bytes.
    #[must_use]
    pub fn table_bytes(&self) -> usize {
        self.counters.len()
    }

    /// Returns total observations recorded since creation or the last [`Self::reset`].
    #[must_use]
    pub fn observations(&self) -> u64 {
        self.observations.load(Ordering::Relaxed)
    }

    /// Returns total times [`Self::record_and_should_admit`] returned `true`.
    #[must_use]
    pub fn admissions(&self) -> u64 {
        self.admissions.load(Ordering::Relaxed)
    }

    /// Returns total times [`Self::record_and_should_admit`] returned `false`.
    #[must_use]
    pub fn rejections(&self) -> u64 {
        self.rejections.load(Ordering::Relaxed)
    }

    /// Records one access for `key_hash` and returns `true` iff the estimated frequency has
    /// reached `min_hits_to_admit`.
    #[must_use]
    pub fn record_and_should_admit(&self, key_hash: u64) -> bool {
        let count = self.increment_and_estimate(key_hash);
        let obs = self.observations.fetch_add(1, Ordering::Relaxed) + 1;
        if obs.is_multiple_of(self.reset_after_observations) {
            self.halve_counters();
        }
        let admit = count >= self.min_hits_to_admit;
        if admit {
            self.admissions.fetch_add(1, Ordering::Relaxed);
        } else {
            self.rejections.fetch_add(1, Ordering::Relaxed);
        }
        admit
    }

    /// Estimates the current access count for `key_hash` without mutating counters.
    #[must_use]
    pub fn estimate(&self, key_hash: u64) -> u8 {
        let mut min_count = u8::MAX;
        for row in 0..self.rows {
            let idx = self.cell_index(row, key_hash);
            let value = self.counters[idx].load(Ordering::Relaxed);
            if value < min_count {
                min_count = value;
            }
        }
        min_count
    }

    /// Halves all counters in place to age out stale entries.
    pub fn halve_counters(&self) {
        for counter in &self.counters {
            let mut cur = counter.load(Ordering::Relaxed);
            while cur != 0 {
                let next = cur >> 1;
                match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed)
                {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    /// Clears all counters and telemetry back to zero.
    pub fn reset(&self) {
        for counter in &self.counters {
            counter.store(0, Ordering::Relaxed);
        }
        self.observations.store(0, Ordering::Relaxed);
        self.admissions.store(0, Ordering::Relaxed);
        self.rejections.store(0, Ordering::Relaxed);
    }

    fn increment_and_estimate(&self, key_hash: u64) -> u8 {
        let mut min_after = u8::MAX;
        for row in 0..self.rows {
            let idx = self.cell_index(row, key_hash);
            let counter = &self.counters[idx];
            let mut cur = counter.load(Ordering::Relaxed);
            let next = loop {
                if cur == u8::MAX {
                    break u8::MAX;
                }
                let candidate = cur + 1;
                match counter.compare_exchange_weak(
                    cur,
                    candidate,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break candidate,
                    Err(actual) => cur = actual,
                }
            };
            if next < min_after {
                min_after = next;
            }
        }
        min_after
    }

    #[inline]
    fn cell_index(&self, row: usize, key_hash: u64) -> usize {
        let mixed = splitmix64(key_hash ^ ((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        row * self.width + ((mixed as usize) & self.width_mask)
    }
}

/// Deterministic, fast 64-bit integer mixer (SplitMix64 finalizer).
#[inline]
pub(crate) const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_first_seen_scan_and_admits_repeated_key() {
        let gate = FrequencyAdmission::new(AdmissionConfig::default());
        assert_eq!(gate.min_hits_to_admit(), 2);
        assert_eq!(
            gate.table_bytes(),
            DEFAULT_SKETCH_ROWS * DEFAULT_SKETCH_WIDTH
        );

        // One-off scan keys should be rejected on their first occurrence.
        for key in 1..=512u64 {
            assert!(
                !gate.record_and_should_admit(key),
                "first access of {key} should be rejected"
            );
        }
        assert_eq!(gate.rejections(), 512);
        assert_eq!(gate.admissions(), 0);

        // Repeated access should be admitted.
        assert!(gate.record_and_should_admit(42));
        assert!(gate.record_and_should_admit(42));
        assert!(gate.estimate(42) >= 3);
        assert_eq!(gate.admissions(), 2);
    }

    #[test]
    fn min_hits_one_admits_immediately() {
        let gate = FrequencyAdmission::new(AdmissionConfig::default().with_min_hits(1));
        assert!(gate.record_and_should_admit(99));
        assert_eq!(gate.admissions(), 1);
        assert_eq!(gate.rejections(), 0);
    }

    #[test]
    fn halving_ages_out_old_counts_and_reset_clears_state() {
        let gate = FrequencyAdmission::new(
            AdmissionConfig::default()
                .with_width(64)
                .with_rows(2)
                .with_reset_interval(1024),
        );
        for _ in 0..8 {
            let _ = gate.record_and_should_admit(7);
        }
        let before = gate.estimate(7);
        assert!(before >= 8);

        gate.halve_counters();
        let after = gate.estimate(7);
        assert_eq!(after, before / 2);

        gate.reset();
        assert_eq!(gate.estimate(7), 0);
        assert_eq!(gate.observations(), 0);
        assert_eq!(gate.admissions(), 0);
        assert_eq!(gate.rejections(), 0);
    }
}
