//! Lucene 10 Pareto-optimal `(max_tf, min_norm)` impact frontiers for Block-Max WAND
//!.
//!
//! Smaller unsigned `norm: u8` represents a shorter document length and strictly higher BM25
//! score (`norm == 0` is shortest). An entry `(f1, n1)` dominates `(f2, n2)` iff
//! `f1 >= f2 && n1 <= n2`. Canonical [`ImpactFrontier`] entries are kept strictly ascending
//! in BOTH `freq` and `norm`, guaranteeing at most `256` entries per frontier.

use core::fmt;

use quorix_common::QuorixError;

use crate::postings::varint::{
    VarintError, decode_varint_u32, encode_varint_u32, encoded_varint_u32_len,
};

/// Mathematical ceiling on canonical frontier entries since `norm: u8` is strictly ascending.
pub const MAX_IMPACT_FRONTIER_LEN: usize = 256;

/// Single Lucene 10 `(max_tf, min_norm)` upper-bound impact entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Impact {
    /// Maximum term frequency represented by this upper-bound point.
    pub freq: u32,
    /// Minimum unsigned 1-byte Lucene norm (`0` = shortest doc = highest BM25 score).
    pub norm: u8,
}

impl Impact {
    /// Constructs a new [`Impact`] entry.
    #[must_use]
    #[inline]
    pub const fn new(freq: u32, norm: u8) -> Self {
        Self { freq, norm }
    }

    /// Returns `true` iff `self` Pareto-dominates `other` (`self.freq >= other.freq && self.norm <= other.norm`).
    #[must_use]
    #[inline]
    pub const fn dominates(self, other: Self) -> bool {
        self.freq >= other.freq && self.norm <= other.norm
    }
}

/// Errors returned while decoding or validating serialized [`ImpactFrontier`] data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImpactError {
    /// Nested varint decoding failure.
    Varint(VarintError),
    /// Input ended before completing the frontier payload.
    UnexpectedEof,
    /// Encoded entry count exceeded [`MAX_IMPACT_FRONTIER_LEN`].
    TooManyEntries {
        /// Invalid entry count decoded from wire bytes.
        count: usize,
    },
    /// Decoded entries violated strictly ascending `(freq, norm)` canonical ordering.
    NonCanonicalOrder,
    /// Delta-decoded `freq` overflowed `u32`.
    FreqOverflow,
}

impl fmt::Display for ImpactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Varint(err) => write!(f, "impact varint decode error: {err}"),
            Self::UnexpectedEof => f.write_str("unexpected EOF while decoding impact frontier"),
            Self::TooManyEntries { count } => write!(
                f,
                "impact frontier count {count} exceeds maximum {MAX_IMPACT_FRONTIER_LEN}"
            ),
            Self::NonCanonicalOrder => {
                f.write_str("impact frontier entries must have strictly ascending freq and norm")
            }
            Self::FreqOverflow => f.write_str("impact frontier freq delta overflowed u32"),
        }
    }
}

impl std::error::Error for ImpactError {}

impl From<VarintError> for ImpactError {
    fn from(err: VarintError) -> Self {
        Self::Varint(err)
    }
}

impl From<ImpactError> for QuorixError {
    fn from(err: ImpactError) -> Self {
        Self::StorageCorruption {
            reason: err.to_string(),
            caused_by: None,
        }
    }
}

/// Canonical non-dominated set of [`Impact`] upper bounds sorted strictly ascending in both
/// `freq` and `norm`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImpactFrontier {
    entries: Vec<Impact>,
}

impl ImpactFrontier {
    /// Creates an empty [`ImpactFrontier`].
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns `true` if the frontier contains no entries.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of canonical non-dominated entries (`0..=256`).
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Borrows the canonical slice sorted strictly ascending in both `freq` and `norm`.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[Impact] {
        &self.entries
    }

    /// Inserts `(freq, norm)` while preserving canonical Pareto non-dominance.
    pub fn push(&mut self, freq: u32, norm: u8) {
        match self.entries.binary_search_by_key(&freq, |e| e.freq) {
            Ok(idx) => {
                if self.entries[idx].norm <= norm {
                    return;
                }
                self.entries[idx].norm = norm;
                let first_dom = self.entries[..idx].partition_point(|e| e.norm < norm);
                if first_dom < idx {
                    self.entries.drain(first_dom..idx);
                }
            }
            Err(idx) => {
                if idx < self.entries.len() && self.entries[idx].norm <= norm {
                    return;
                }
                let first_dom = self.entries[..idx].partition_point(|e| e.norm < norm);
                if first_dom < idx {
                    self.entries[first_dom] = Impact { freq, norm };
                    if first_dom + 1 < idx {
                        self.entries.drain((first_dom + 1)..idx);
                    }
                } else {
                    self.entries.insert(idx, Impact { freq, norm });
                }
            }
        }
        debug_assert!(self.verify_invariants());
    }

    /// Merges all entries from `other` into `self` (used to build L1 superblock upper bounds).
    pub fn merge(&mut self, other: &Self) {
        for &entry in &other.entries {
            self.push(entry.freq, entry.norm);
        }
    }

    /// Returns a new [`ImpactFrontier`] combining `a` and `b`.
    #[must_use]
    pub fn merged(a: &Self, b: &Self) -> Self {
        let mut out = a.clone();
        out.merge(b);
        out
    }

    /// Returns `true` iff at least one entry in `self` dominates `(freq, norm)`.
    #[must_use]
    #[inline]
    pub fn dominates(&self, freq: u32, norm: u8) -> bool {
        let idx = self.entries.partition_point(|e| e.freq < freq);
        idx < self.entries.len() && self.entries[idx].norm <= norm
    }

    /// Returns `true` iff `self` obeys `len <= 256` and strictly ascending `freq` and `norm`.
    #[must_use]
    pub fn verify_invariants(&self) -> bool {
        if self.entries.len() > MAX_IMPACT_FRONTIER_LEN {
            return false;
        }
        self.entries
            .windows(2)
            .all(|w| w[0].freq < w[1].freq && w[0].norm < w[1].norm)
    }

    /// Returns `true` iff `self` satisfies canonical invariants and dominates every `(tf, norm)`.
    #[must_use]
    pub fn verify_dominates_all<I: IntoIterator<Item = (u32, u8)>>(&self, pairs: I) -> bool {
        self.verify_invariants() && pairs.into_iter().all(|(tf, norm)| self.dominates(tf, norm))
    }

    /// Computes the exact serialized wire length in bytes.
    #[must_use]
    pub fn encoded_len(&self) -> usize {
        let mut total = encoded_varint_u32_len(self.entries.len() as u32);
        let mut prev_freq = 0_u32;
        for (idx, entry) in self.entries.iter().enumerate() {
            let freq_val = if idx == 0 {
                entry.freq
            } else {
                entry.freq - prev_freq
            };
            total += encoded_varint_u32_len(freq_val) + 1;
            prev_freq = entry.freq;
        }
        total
    }

    /// Appends the canonical varint-encoded representation of `self` to `out`.
    pub fn encode(&self, out: &mut Vec<u8>) -> usize {
        debug_assert!(self.verify_invariants());
        let start = out.len();
        encode_varint_u32(self.entries.len() as u32, out);
        let mut prev_freq = 0_u32;
        for (idx, entry) in self.entries.iter().enumerate() {
            let freq_val = if idx == 0 {
                entry.freq
            } else {
                entry.freq - prev_freq
            };
            encode_varint_u32(freq_val, out);
            out.push(entry.norm);
            prev_freq = entry.freq;
        }
        out.len() - start
    }

    /// Decodes a canonical [`ImpactFrontier`] from `input`, returning `(frontier, bytes_consumed)`.
    pub fn decode(input: &[u8]) -> Result<(Self, usize), ImpactError> {
        let (count_u32, mut pos) = decode_varint_u32(input)?;
        let count = count_u32 as usize;
        if count > MAX_IMPACT_FRONTIER_LEN {
            return Err(ImpactError::TooManyEntries { count });
        }

        let mut entries = Vec::with_capacity(count);
        let mut prev_freq = 0_u32;
        let mut prev_norm = 0_u8;

        for idx in 0..count {
            let (raw_freq, used) = decode_varint_u32(&input[pos..])?;
            pos += used;
            if pos >= input.len() {
                return Err(ImpactError::UnexpectedEof);
            }
            let norm = input[pos];
            pos += 1;

            let freq = if idx == 0 {
                raw_freq
            } else {
                if raw_freq == 0 || norm <= prev_norm {
                    return Err(ImpactError::NonCanonicalOrder);
                }
                prev_freq
                    .checked_add(raw_freq)
                    .ok_or(ImpactError::FreqOverflow)?
            };

            entries.push(Impact { freq, norm });
            prev_freq = freq;
            prev_norm = norm;
        }

        Ok((Self { entries }, pos))
    }
}

#[cfg(test)]
mod tests {
    use quorix_common::{QuorixRng, SimRng};

    use super::*;

    #[test]
    fn pareto_dominance_eviction_and_merge_laws() {
        let mut frontier = ImpactFrontier::new();
        assert!(frontier.is_empty());
        assert!(frontier.verify_invariants());

        frontier.push(2, 10);
        frontier.push(5, 20);
        frontier.push(10, 30);
        assert_eq!(
            frontier.as_slice(),
            &[Impact::new(2, 10), Impact::new(5, 20), Impact::new(10, 30)]
        );

        // Dominated insertions are ignored.
        frontier.push(2, 10);
        frontier.push(2, 15);
        frontier.push(4, 20);
        frontier.push(5, 25);
        frontier.push(9, 30);
        assert_eq!(frontier.len(), 3);

        // Equal freq with smaller norm evicts left dominated entries.
        frontier.push(5, 10);
        assert_eq!(
            frontier.as_slice(),
            &[Impact::new(5, 10), Impact::new(10, 30)]
        );

        // Strictly interior non-dominated entry inserts cleanly.
        frontier.push(7, 15);
        assert_eq!(
            frontier.as_slice(),
            &[Impact::new(5, 10), Impact::new(7, 15), Impact::new(10, 30)]
        );

        // Stronger new entry evicts multiple weaker left entries.
        frontier.push(8, 5);
        assert_eq!(
            frontier.as_slice(),
            &[Impact::new(8, 5), Impact::new(10, 30)]
        );

        // Shortest-doc / highest-freq dominates everything.
        frontier.push(20, 0);
        assert_eq!(frontier.as_slice(), &[Impact::new(20, 0)]);
        assert!(frontier.dominates(1, 255));
        assert!(frontier.dominates(20, 0));
        assert!(!frontier.dominates(21, 0));

        // Merge commutativity and associativity.
        let mut rng = SimRng::from_seed(0xA1B2_C3D4_E5F6_0718);
        let mut a = ImpactFrontier::new();
        let mut b = ImpactFrontier::new();
        let mut c = ImpactFrontier::new();
        let mut raw_pairs = Vec::new();
        for group in 0..3 {
            let target = match group {
                0 => &mut a,
                1 => &mut b,
                _ => &mut c,
            };
            for _ in 0..40 {
                let freq = (rng.next_u32() % 500) + 1;
                let norm = (rng.next_u32() % 256) as u8;
                target.push(freq, norm);
                raw_pairs.push((freq, norm));
            }
        }

        let ab = ImpactFrontier::merged(&a, &b);
        let ba = ImpactFrontier::merged(&b, &a);
        assert_eq!(ab, ba);

        let ab_c = ImpactFrontier::merged(&ab, &c);
        let a_bc = ImpactFrontier::merged(&a, &ImpactFrontier::merged(&b, &c));
        assert_eq!(ab_c, a_bc);
        assert!(ab_c.verify_dominates_all(raw_pairs));
    }

    #[test]
    fn max_256_entry_frontier_wire_round_trip_and_errors() {
        let mut frontier = ImpactFrontier::new();
        for n in 0..=u8::MAX {
            frontier.push(u32::from(n) * 3 + 1, n);
        }
        assert_eq!(frontier.len(), MAX_IMPACT_FRONTIER_LEN);
        assert!(frontier.verify_invariants());

        let mut buf = Vec::new();
        let written = frontier.encode(&mut buf);
        assert_eq!(written, frontier.encoded_len());
        assert_eq!(written, buf.len());

        let (decoded, used) = ImpactFrontier::decode(&buf).expect("decode 256 frontier");
        assert_eq!(used, written);
        assert_eq!(decoded, frontier);

        // Empty frontier round-trip.
        let empty = ImpactFrontier::new();
        let mut ebuf = Vec::new();
        let ew = empty.encode(&mut ebuf);
        assert_eq!(ew, empty.encoded_len());
        let (edec, eused) = ImpactFrontier::decode(&ebuf).expect("decode empty");
        assert_eq!(eused, ew);
        assert!(edec.is_empty());

        // Count > 256 rejected.
        let mut too_many = Vec::new();
        encode_varint_u32(257, &mut too_many);
        assert_eq!(
            ImpactFrontier::decode(&too_many),
            Err(ImpactError::TooManyEntries { count: 257 })
        );

        // Truncated entry rejected.
        let trunc = [1_u8, 5_u8];
        assert_eq!(
            ImpactFrontier::decode(&trunc),
            Err(ImpactError::UnexpectedEof)
        );

        // Non-canonical freq delta == 0 rejected.
        let bad_freq = [2_u8, 5, 10, 0, 20];
        assert_eq!(
            ImpactFrontier::decode(&bad_freq),
            Err(ImpactError::NonCanonicalOrder)
        );

        // Non-canonical norm <= prev_norm rejected.
        let bad_norm = [2_u8, 5, 10, 1, 10];
        assert_eq!(
            ImpactFrontier::decode(&bad_norm),
            Err(ImpactError::NonCanonicalOrder)
        );

        // Freq overflow rejected.
        let mut ovf = Vec::new();
        encode_varint_u32(2, &mut ovf);
        encode_varint_u32(u32::MAX, &mut ovf);
        ovf.push(1);
        encode_varint_u32(1, &mut ovf);
        ovf.push(2);
        assert_eq!(ImpactFrontier::decode(&ovf), Err(ImpactError::FreqOverflow));

        assert!(matches!(
            QuorixError::from(ImpactError::NonCanonicalOrder),
            QuorixError::StorageCorruption { .. }
        ));
    }
}
