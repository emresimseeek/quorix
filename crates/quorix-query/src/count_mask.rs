//! Bit-sliced clause counting over 1024-doc windows and the exact `f32` bound used to decide
//! how many clauses a document must match to still compete.
//!
//! A window holds one presence mask per clause. [`SlicedCounter`] adds those masks into five
//! bit planes (one counter of up to 31 per lane), so "at least `t` clauses" becomes a handful of
//! word operations instead of a per-document counter array.
//!
//! [`min_competitive_count`] evaluates the best score a document with exactly `c` matching
//! clauses can reach. Scores are summed in canonical clause order in `f64` and narrowed once, as
//! Lucene sums the scores of a disjunction; `f64` addition and the narrowing are monotone in both
//! operands, so for every `c` the largest sum over all subsets of `c` clauses follows from a
//! dynamic program that keeps the largest accumulator per subset size.

use crate::batch::MICRO_BATCH_WORDS;

/// Number of bit planes of a [`SlicedCounter`].
const PLANES: usize = 5;

/// Largest number of clauses a [`SlicedCounter`] can add without overflowing.
pub(crate) const MAX_SLICED_CLAUSES: usize = (1 << PLANES) - 1;

/// One 5-bit counter per document lane of a 1024-doc window, stored as bit planes.
#[derive(Debug, Clone)]
pub(crate) struct SlicedCounter {
    planes: [[u64; MICRO_BATCH_WORDS]; PLANES],
}

impl SlicedCounter {
    /// Creates a counter with every lane at zero.
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            planes: [[0; MICRO_BATCH_WORDS]; PLANES],
        }
    }

    /// Adds one to every lane whose bit is set in `words`.
    ///
    /// At most [`MAX_SLICED_CLAUSES`] masks may be added; a 32nd would wrap lanes at 31.
    #[inline]
    pub(crate) fn add(&mut self, words: &[u64; MICRO_BATCH_WORDS]) {
        for (w, &word) in words.iter().enumerate() {
            let mut carry = word;
            for plane in &mut self.planes {
                let next = plane[w] & carry;
                plane[w] ^= carry;
                carry = next;
                if carry == 0 {
                    break;
                }
            }
        }
    }

    /// Writes the lanes whose count is at least `t` into `out` (`t == 0` selects every lane,
    /// `t > MAX_SLICED_CLAUSES` none).
    #[inline]
    pub(crate) fn at_least(&self, t: usize, out: &mut [u64; MICRO_BATCH_WORDS]) {
        if t == 0 {
            out.fill(u64::MAX);
            return;
        }
        if t > MAX_SLICED_CLAUSES {
            out.fill(0);
            return;
        }
        for (w, dst) in out.iter_mut().enumerate() {
            let mut greater = 0_u64;
            let mut equal = u64::MAX;
            for p in (0..PLANES).rev() {
                let plane = self.planes[p][w];
                if (t >> p) & 1 == 1 {
                    equal &= plane;
                } else {
                    greater |= equal & plane;
                    equal &= !plane;
                }
            }
            *dst = greater | equal;
        }
    }
}

/// Smallest `c` in `min_c.max(1)..=bounds.len()` for which a document matching exactly `c`
/// clauses can still compete, or `bounds.len() + 1` when none can.
///
/// `bounds` are the clause score bounds of the clauses present in the window in canonical
/// clause order. `competitive` receives the largest canonical-order sum (narrowed to `f32`)
/// reachable with `c` clauses and says whether a score bounded by it can still enter the top-k; it must be
/// monotone in its argument.
///
/// Without a sound answer (an invalid bound or more than [`MAX_SLICED_CLAUSES`] clauses) the
/// result is `min_c.max(1)`, which prunes nothing.
pub(crate) fn min_competitive_count(
    bounds: &[f32],
    min_c: usize,
    mut competitive: impl FnMut(f32) -> bool,
) -> usize {
    let first = min_c.max(1);
    let n = bounds.len();
    if n > MAX_SLICED_CLAUSES || bounds.iter().any(|b| !b.is_finite() || *b < 0.0) {
        return first;
    }
    // `best[c]`: largest accumulator over subsets of `c` of the clauses seen so far.
    let mut best = [f64::NEG_INFINITY; MAX_SLICED_CLAUSES + 1];
    best[0] = 0.0;
    for (j, &b) in bounds.iter().enumerate() {
        for c in (1..=j + 1).rev() {
            let candidate = best[c - 1] + f64::from(b);
            if candidate > best[c] {
                best[c] = candidate;
            }
        }
    }
    (first..=n)
        .find(|&c| competitive(best[c] as f32))
        .unwrap_or(n + 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(bits: &[usize]) -> [u64; MICRO_BATCH_WORDS] {
        let mut w = [0_u64; MICRO_BATCH_WORDS];
        for &b in bits {
            w[b >> 6] |= 1 << (b & 63);
        }
        w
    }

    fn lanes(words: &[u64; MICRO_BATCH_WORDS]) -> Vec<usize> {
        (0..MICRO_BATCH_WORDS * 64)
            .filter(|&i| words[i >> 6] >> (i & 63) & 1 == 1)
            .collect()
    }

    #[test]
    fn sliced_counter_selects_lanes_by_count() {
        let mut counter = SlicedCounter::new();
        counter.add(&words(&[0, 1, 63, 64, 1023]));
        counter.add(&words(&[1, 63, 64, 500]));
        counter.add(&words(&[63, 64]));
        let mut out = [0_u64; MICRO_BATCH_WORDS];
        counter.at_least(1, &mut out);
        assert_eq!(lanes(&out), vec![0, 1, 63, 64, 500, 1023]);
        counter.at_least(2, &mut out);
        assert_eq!(lanes(&out), vec![1, 63, 64]);
        counter.at_least(3, &mut out);
        assert_eq!(lanes(&out), vec![63, 64]);
        counter.at_least(4, &mut out);
        assert!(lanes(&out).is_empty());
        counter.at_least(0, &mut out);
        assert_eq!(lanes(&out).len(), 1024);
        counter.at_least(32, &mut out);
        assert!(lanes(&out).is_empty());
    }

    #[test]
    fn sliced_counter_counts_up_to_the_maximum() {
        let mut counter = SlicedCounter::new();
        for _ in 0..MAX_SLICED_CLAUSES {
            counter.add(&words(&[7]));
        }
        counter.add(&words(&[]));
        let mut out = [0_u64; MICRO_BATCH_WORDS];
        counter.at_least(MAX_SLICED_CLAUSES, &mut out);
        assert_eq!(lanes(&out), vec![7]);
        counter.at_least(MAX_SLICED_CLAUSES + 1, &mut out);
        assert!(lanes(&out).is_empty());
        for t in 1..=MAX_SLICED_CLAUSES {
            counter.at_least(t, &mut out);
            assert_eq!(lanes(&out), vec![7], "t={t}");
        }
    }

    #[test]
    fn sliced_counter_matches_a_scalar_count() {
        let masks: Vec<[u64; MICRO_BATCH_WORDS]> = (0..9_u64)
            .map(|k| {
                let mut w = [0_u64; MICRO_BATCH_WORDS];
                for (i, dst) in w.iter_mut().enumerate() {
                    *dst = (i as u64 + 1)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .rotate_left((k * 7) as u32)
                        ^ k.wrapping_mul(0xD1B5_4A32_D192_ED03);
                }
                w
            })
            .collect();
        let mut counter = SlicedCounter::new();
        for m in &masks {
            counter.add(m);
        }
        for t in 0..=10 {
            let mut out = [0_u64; MICRO_BATCH_WORDS];
            counter.at_least(t, &mut out);
            for lane in 0..1024 {
                let count = masks
                    .iter()
                    .filter(|m| m[lane >> 6] >> (lane & 63) & 1 == 1)
                    .count();
                let got = out[lane >> 6] >> (lane & 63) & 1 == 1;
                assert_eq!(got, count >= t, "lane={lane} t={t}");
            }
        }
    }

    /// Largest canonical-order `f64` sum (narrowed once) over all subsets of `c` bounds.
    fn brute_best(bounds: &[f32], c: usize) -> f32 {
        let n = bounds.len();
        let mut best = f64::NEG_INFINITY;
        for subset in 0_u32..(1 << n) {
            if subset.count_ones() as usize != c {
                continue;
            }
            let mut acc = 0.0_f64;
            for (i, &b) in bounds.iter().enumerate() {
                if subset >> i & 1 == 1 {
                    acc += f64::from(b);
                }
            }
            best = best.max(acc);
        }
        best as f32
    }

    #[test]
    fn min_competitive_count_uses_the_exact_best_subset_sum() {
        // Large and tiny terms in a rounding-sensitive order.
        let bounds = [3.0_f32, 1.0e8, 5.0, 4.0, 1.0e-3, 7.5e7];
        for c in 1..=bounds.len() {
            let want = brute_best(&bounds, c);
            let mut seen = None;
            let got = min_competitive_count(&bounds, c, |fold| {
                seen = Some(fold);
                true
            });
            assert_eq!(got, c);
            assert_eq!(seen.map(f32::to_bits), Some(want.to_bits()), "c={c}");
        }
    }

    #[test]
    fn min_competitive_count_finds_the_first_competitive_size() {
        let bounds = [2.0_f32, 3.0, 4.0];
        // Sizes reach 4.0, 7.0 and 9.0.
        assert_eq!(min_competitive_count(&bounds, 1, |f| f > 3.9), 1);
        assert_eq!(min_competitive_count(&bounds, 1, |f| f > 4.0), 2);
        assert_eq!(min_competitive_count(&bounds, 1, |f| f > 8.9), 3);
        assert_eq!(min_competitive_count(&bounds, 1, |f| f > 9.0), 4);
        assert_eq!(min_competitive_count(&bounds, 3, |_| false), 4);
        assert_eq!(min_competitive_count(&bounds, 0, |f| f > 0.0), 1);
        assert_eq!(min_competitive_count(&[], 1, |_| true), 1);
    }

    #[test]
    fn min_competitive_count_prunes_nothing_without_sound_bounds() {
        assert_eq!(min_competitive_count(&[1.0, f32::NAN], 2, |_| false), 2);
        assert_eq!(min_competitive_count(&[1.0, -1.0], 1, |_| false), 1);
        let many = vec![1.0_f32; MAX_SLICED_CLAUSES + 1];
        assert_eq!(min_competitive_count(&many, 3, |_| false), 3);
    }
}
