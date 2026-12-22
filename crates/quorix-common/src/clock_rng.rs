//! Deterministic and production clock and PRNG abstractions for Quorix.
//!
//! Production code uses [`SystemClock`] and [`OsRng`], while deterministic simulation tests (DST)
//! inject [`SimClock`] and seeded [`SimRng`] for 100% reproducible execution.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const NANOS_PER_MILLI: u64 = 1_000_000;

/// Monotonic counter mixed into [`OsRng`] seeding so consecutive instances always diverge.
static OS_RNG_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Time source abstraction supporting both OS wall/monotonic clocks and deterministic DST clocks.
pub trait QuorixClock: Send + Sync {
    /// Returns current Unix epoch time in milliseconds.
    fn now_unix_ms(&self) -> u64;

    /// Returns current Unix epoch time in nanoseconds.
    fn now_unix_nanos(&self) -> u128;

    /// Returns monotonically non-decreasing elapsed nanoseconds since clock creation.
    fn monotonic_nanos(&self) -> u64;
}

/// Production clock backed by `std::time::SystemTime` and `std::time::Instant`.
#[derive(Debug, Clone)]
pub struct SystemClock {
    origin: Instant,
}

impl SystemClock {
    /// Creates a new [`SystemClock`] whose monotonic origin is the current instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl QuorixClock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO)
            .as_millis();
        millis.min(u128::from(u64::MAX)) as u64
    }

    fn now_unix_nanos(&self) -> u128 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or(Duration::ZERO)
            .as_nanos()
    }

    fn monotonic_nanos(&self) -> u64 {
        self.origin.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
    }
}

/// Deterministic atomic simulation clock for DST runs.
///
/// Wall-clock Unix time (`unix_nanos`) and monotonic elapsed time (`mono_nanos`) are tracked
/// separately so tests can simulate backward or forward NTP wall-clock jumps via [`Self::set_unix_ms`]
/// without violating monotonicity of [`QuorixClock::monotonic_nanos`].
#[derive(Debug)]
pub struct SimClock {
    unix_nanos: AtomicU64,
    mono_nanos: AtomicU64,
}

impl SimClock {
    /// Creates a [`SimClock`] initialized to `initial_unix_ms` (saturated on nanosecond overflow)
    /// and `0` monotonic nanoseconds.
    #[must_use]
    pub fn new(initial_unix_ms: u64) -> Self {
        Self::from_unix_nanos(initial_unix_ms.saturating_mul(NANOS_PER_MILLI))
    }

    /// Creates a [`SimClock`] initialized to `initial_unix_nanos` and `0` monotonic nanoseconds.
    #[must_use]
    pub fn from_unix_nanos(initial_unix_nanos: u64) -> Self {
        Self {
            unix_nanos: AtomicU64::new(initial_unix_nanos),
            mono_nanos: AtomicU64::new(0),
        }
    }

    /// Advances both Unix wall-clock time and monotonic time by `delta_ms` milliseconds (saturating).
    pub fn advance_ms(&self, delta_ms: u64) {
        self.advance_nanos(delta_ms.saturating_mul(NANOS_PER_MILLI));
    }

    /// Advances both Unix wall-clock time and monotonic time by `delta_nanos` nanoseconds (saturating).
    pub fn advance_nanos(&self, delta_nanos: u64) {
        let _ = self
            .unix_nanos
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
                Some(cur.saturating_add(delta_nanos))
            });
        let _ = self
            .mono_nanos
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
                Some(cur.saturating_add(delta_nanos))
            });
    }

    /// Sets Unix wall-clock time to `unix_ms` milliseconds without altering monotonic time.
    pub fn set_unix_ms(&self, unix_ms: u64) {
        self.unix_nanos
            .store(unix_ms.saturating_mul(NANOS_PER_MILLI), Ordering::SeqCst);
    }
}

impl Default for SimClock {
    fn default() -> Self {
        Self::from_unix_nanos(0)
    }
}

impl QuorixClock for SimClock {
    fn now_unix_ms(&self) -> u64 {
        self.unix_nanos.load(Ordering::SeqCst) / NANOS_PER_MILLI
    }

    fn now_unix_nanos(&self) -> u128 {
        u128::from(self.unix_nanos.load(Ordering::SeqCst))
    }

    fn monotonic_nanos(&self) -> u64 {
        self.mono_nanos.load(Ordering::SeqCst)
    }
}

/// Random number generator trait supporting deterministic seeded DST runs and production entropy.
pub trait QuorixRng {
    /// Returns the next pseudorandom `u64`.
    fn next_u64(&mut self) -> u64;

    /// Returns the next pseudorandom `u32` (upper 32 bits of [`Self::next_u64`]).
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Fills `dest` with pseudorandom bytes using little-endian 64-bit chunks.
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let (chunks, remainder) = dest.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }
        if !remainder.is_empty() {
            let tail = self.next_u64().to_le_bytes();
            remainder.copy_from_slice(&tail[..remainder.len()]);
        }
    }

    /// Generates an unbiased uniformly distributed integer in `0..upper_bound`.
    ///
    /// # Panics
    ///
    /// Panics if `upper_bound == 0`.
    fn gen_range_u64(&mut self, upper_bound: u64) -> u64 {
        assert!(upper_bound > 0, "upper_bound must be greater than zero");
        let threshold = upper_bound.wrapping_neg() % upper_bound;
        loop {
            let v = self.next_u64();
            if v >= threshold {
                return v % upper_bound;
            }
        }
    }
}

/// Advances a SplitMix64 state and returns the mixed 64-bit output.
#[inline]
const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic `Xoshiro256PlusPlus` PRNG seeded via `SplitMix64`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimRng {
    state: [u64; 4],
}

impl SimRng {
    /// Creates a deterministic [`SimRng`] from a 64-bit seed using `SplitMix64` state expansion.
    #[must_use]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [
            splitmix64_next(&mut sm),
            splitmix64_next(&mut sm),
            splitmix64_next(&mut sm),
            splitmix64_next(&mut sm),
        ];
        // Xoshiro256++ requires a non-zero 256-bit state.
        if state == [0; 4] {
            state = [
                0x9e37_79b9_7f4a_7c15,
                0xbf58_476d_1ce4_e5b9,
                0x94d0_49bb_1331_11eb,
                0x0123_4567_89ab_cdef,
            ];
        }
        Self { state }
    }

    /// Creates a [`SimRng`] directly from a raw 256-bit state, recovering safely if all zero.
    #[must_use]
    pub(crate) fn from_state(state: [u64; 4]) -> Self {
        if state == [0; 4] {
            Self::from_seed(0)
        } else {
            Self { state }
        }
    }
}

impl QuorixRng for SimRng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }
}

/// Safe, zero-dependency production RNG seeded from OS-backed `RandomState` entropy and an atomic
/// sequence counter, mixed with `SplitMix64` into an internal `Xoshiro256PlusPlus` generator.
///
/// Uses 100% safe `std` APIs so it executes cleanly under Miri as well as production targets.
#[derive(Debug, Clone)]
pub struct OsRng {
    inner: SimRng,
}

impl OsRng {
    /// Creates a new [`OsRng`] instance seeded with fresh entropy.
    #[must_use]
    pub fn new() -> Self {
        let counter = OS_RNG_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut state = [0u64; 4];
        for (slot_index, word) in state.iter_mut().enumerate() {
            let random_state = RandomState::new();
            let mut hasher = random_state.build_hasher();
            hasher.write_u64(counter);
            hasher.write_usize(slot_index);
            let mut raw = hasher.finish();
            *word = splitmix64_next(&mut raw);
        }
        Self {
            inner: SimRng::from_state(state),
        }
    }
}

impl Default for OsRng {
    fn default() -> Self {
        Self::new()
    }
}

impl QuorixRng for OsRng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_clock_send_sync<T: QuorixClock>() {}

    #[test]
    fn sim_clock_determinism_and_ntp_jump() {
        assert_clock_send_sync::<SimClock>();
        assert_clock_send_sync::<SystemClock>();

        let clock = SimClock::new(1_700_000_000_000);
        assert_eq!(clock.now_unix_ms(), 1_700_000_000_000);
        assert_eq!(clock.now_unix_nanos(), 1_700_000_000_000_000_000);
        assert_eq!(clock.monotonic_nanos(), 0);

        clock.advance_ms(250);
        assert_eq!(clock.now_unix_ms(), 1_700_000_000_250);
        assert_eq!(clock.monotonic_nanos(), 250_000_000);

        clock.advance_nanos(500_000);
        assert_eq!(clock.now_unix_ms(), 1_700_000_000_250);
        assert_eq!(clock.now_unix_nanos(), 1_700_000_000_250_500_000);
        assert_eq!(clock.monotonic_nanos(), 250_500_000);

        // Simulate backward NTP wall-clock jump: monotonic_nanos must remain preserved.
        clock.set_unix_ms(1_600_000_000_000);
        assert_eq!(clock.now_unix_ms(), 1_600_000_000_000);
        assert_eq!(clock.monotonic_nanos(), 250_500_000);

        // Saturation check near u64::MAX.
        let near_max = SimClock::from_unix_nanos(u64::MAX - 10);
        near_max.advance_nanos(100);
        assert_eq!(near_max.now_unix_nanos(), u128::from(u64::MAX));
        assert_eq!(near_max.monotonic_nanos(), 100);

        let default_clock = SimClock::default();
        assert_eq!(default_clock.now_unix_ms(), 0);
        assert_eq!(default_clock.monotonic_nanos(), 0);
    }

    #[cfg(not(miri))]
    #[test]
    fn system_clock_reports_valid_times() {
        let clock = SystemClock::default();
        let ms = clock.now_unix_ms();
        let nanos = clock.now_unix_nanos();
        assert!(ms > 1_577_836_800_000, "unix ms unexpectedly low: {ms}");
        assert!(nanos >= u128::from(ms) * 1_000_000);
        let m1 = clock.monotonic_nanos();
        let m2 = clock.monotonic_nanos();
        assert!(m2 >= m1);
    }

    #[test]
    fn sim_rng_reproducible_and_divergent() {
        let mut a = SimRng::from_seed(42);
        let mut b = SimRng::from_seed(42);
        let mut c = SimRng::from_seed(43);

        for _ in 0..32 {
            assert_eq!(a.next_u64(), b.next_u64());
        }

        let seq_a: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let seq_c: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
        assert_ne!(seq_a, seq_c);

        // Zero-state guard
        let mut zero_recovered = SimRng::from_state([0; 4]);
        assert_ne!(zero_recovered.next_u64(), 0);
    }

    #[test]
    fn sim_rng_fill_bytes_and_ranges() {
        let mut r1 = SimRng::from_seed(0xdead_beef);
        let mut r2 = SimRng::from_seed(0xdead_beef);

        for len in 0..=33 {
            let mut b1 = vec![0u8; len];
            let mut b2 = vec![0u8; len];
            r1.fill_bytes(&mut b1);
            r2.fill_bytes(&mut b2);
            assert_eq!(b1, b2);
        }

        for bound in [1u64, 2, 7, 100, u64::MAX] {
            for _ in 0..64 {
                let val = r1.gen_range_u64(bound);
                assert!(val < bound, "value {val} >= {bound}");
            }
        }

        let _ = r1.next_u32();
    }

    #[test]
    #[should_panic(expected = "upper_bound must be greater than zero")]
    fn sim_rng_gen_range_zero_panics() {
        let mut rng = SimRng::from_seed(1);
        let _ = rng.gen_range_u64(0);
    }

    #[test]
    fn os_rng_produces_distinct_streams_and_fills_bytes() {
        let mut r1 = OsRng::new();
        let mut r2 = OsRng::default();

        let s1: [u64; 4] = [r1.next_u64(), r1.next_u64(), r1.next_u64(), r1.next_u64()];
        let s2: [u64; 4] = [r2.next_u64(), r2.next_u64(), r2.next_u64(), r2.next_u64()];
        assert_ne!(s1, s2);

        let mut buf = [0u8; 29];
        r1.fill_bytes(&mut buf);
        assert!(buf.iter().any(|&b| b != 0));
    }
}
