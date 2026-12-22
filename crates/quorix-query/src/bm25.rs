//! Lucene 10 / OpenSearch 3.10.1 shard-level SIMD BM25.
//!
//! # Exact formula
//!
//! Lucene 8+ (`LUCENE-8563`) removed the `(k1 + 1)` numerator constant, so per-document scores are
//!
//! ```text
//! idf      = ln(1 + (N - df + 0.5) / (df + 0.5))                      (f64)
//! avgdl    = sum_total_term_freq / N   (1.0 when empty / non-positive) (f64)
//! weight   = boost * idf                                              (narrowed to f32)
//! norm_lut = k1 * (1 - b + b * byte4_to_int(byte) / avgdl)            (f64 -> f32, 256 entries)
//! score    = weight * tf / (tf + norm_lut[norm_byte])                 (f32)
//! ```
//!
//! `N` / `df` / `sum_total_term_freq` are **shard** statistics (or cluster statistics for
//! `dfs_query_then_fetch`) that, exactly like Lucene, still count unmerged deleted documents.
//!
//! # Gather-free SIMD inner loop
//!
//! `norm_lut[norms[doc]]` lookups are NEVER lowered to `vgatherdps` (3-10x slower under Intel
//! Downfall / GDS mitigation, and absent on ARM64 NEON). Instead each group of 16 documents is
//! staged with 16-way unrolled scalar loads into 64B-aligned `[f32; 16]` buffers
//! ([`NormStagingBuf`], [`TfStagingBuf`]) and scored with `pulp::WithSimd` native vector division
//! (`vdivps` on AVX2/AVX-512, `fdiv v.4s` on NEON). Because multiplication, addition and division
//! are all correctly rounded IEEE-754 operations (no FMA is used), every SIMD back-end is
//! **bit-exact** with [`Bm25Scorer::score_single`] and with `Arch::Scalar`.
//!
//! Everything here is 100% safe Rust.

use pulp::{Arch, Simd, WithSimd};
use quorix_common::{QuorixError, QuorixResult};
use quorix_index::{FieldBm25Stats, Impact, ImpactFrontier, byte4_to_int, int_to_byte4};

use crate::batch::{
    ActiveDocIds, Bm25NormLut, MICRO_BATCH_DOCS, NORM_LUT_LEN, ScoreBuffer, default_simd_arch,
};

/// Multiplicative slack making [`Bm25Scorer::max_score_upper_bound`] provably conservative.
pub const UPPER_BOUND_SLACK: f64 = 1.0 + 1.0 / 2_097_152.0;

/// Number of documents staged per SIMD scoring step (one AVX-512 `f32x16` register).
pub const STAGING_LANES: usize = 16;

/// Lucene `SmallFloat::int_to_byte4(1)`: the norm byte Lucene scores with when a field is indexed
/// with `norms: false` (`norm = 1L`, i.e. a constant field length of one token).
pub const OMITTED_NORM_BYTE: u8 = 1;

const _: () = assert!(int_to_byte4(1) == OMITTED_NORM_BYTE);
const _: () = assert!(MICRO_BATCH_DOCS.is_multiple_of(STAGING_LANES));
const _: () = assert!(NORM_LUT_LEN == 256);

/// Okapi BM25 tuning parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Params {
    /// Term-frequency saturation (`k1 >= 0`, finite). Lucene / OpenSearch default `1.2`.
    pub k1: f32,
    /// Document-length normalization (`0.0..=1.0`, finite). Lucene / OpenSearch default `0.75`.
    pub b: f32,
}

impl Bm25Params {
    /// Lucene / OpenSearch default `k1`.
    pub const DEFAULT_K1: f32 = 1.2;
    /// Lucene / OpenSearch default `b`.
    pub const DEFAULT_B: f32 = 0.75;

    /// Creates validated parameters (`k1 >= 0 && k1.is_finite()`, `b in 0..=1 && b.is_finite()`).
    pub fn new(k1: f32, b: f32) -> QuorixResult<Self> {
        let params = Self { k1, b };
        params.validate()?;
        Ok(params)
    }

    /// Returns `true` iff both parameters are within Lucene's accepted ranges.
    #[must_use]
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.k1 >= 0.0 && self.k1.is_finite() && (0.0..=1.0).contains(&self.b) && self.b.is_finite()
    }

    /// Validates both parameters, returning `illegal_argument_exception` on failure.
    pub fn validate(&self) -> QuorixResult<()> {
        if !(self.k1 >= 0.0 && self.k1.is_finite()) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "illegal k1 value: {}, must be a non-negative finite value",
                    self.k1
                ),
            });
        }
        if !((0.0..=1.0).contains(&self.b) && self.b.is_finite()) {
            return Err(QuorixError::IllegalArgument {
                reason: format!("illegal b value: {}, must be between 0 and 1", self.b),
            });
        }
        Ok(())
    }
}

impl Default for Bm25Params {
    #[inline]
    fn default() -> Self {
        Self {
            k1: Self::DEFAULT_K1,
            b: Self::DEFAULT_B,
        }
    }
}

/// Per-field similarity read from the segment (`FIELD_INFOS.similarity`).
///
/// The default keeps the request-level [`Bm25Params`]; the other variants come from the
/// `similarity` mapping parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FieldSimilarity {
    kind: SimilarityMode,
    k1_bits: u32,
    b_bits: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SimilarityMode {
    #[default]
    Inherit,
    Bm25,
    LegacyBm25,
    Boolean,
}

impl FieldSimilarity {
    /// Parses `FIELD_INFOS.similarity`; plain `BM25` and unknown text keep the defaults.
    #[must_use]
    pub fn from_segment_string(text: &str) -> Self {
        let (name, rest) = text.split_once(':').unwrap_or((text, ""));
        let kind = match name {
            "boolean" => {
                return Self {
                    kind: SimilarityMode::Boolean,
                    k1_bits: 0.0_f32.to_bits(),
                    b_bits: 0.0_f32.to_bits(),
                };
            }
            "BM25" if !rest.is_empty() => SimilarityMode::Bm25,
            "LegacyBM25" => SimilarityMode::LegacyBm25,
            _ => return Self::default(),
        };
        let mut k1 = Bm25Params::DEFAULT_K1;
        let mut b = Bm25Params::DEFAULT_B;
        for part in rest.split(',') {
            match part.split_once('=') {
                Some(("k1", v)) => k1 = v.parse().unwrap_or(k1),
                Some(("b", v)) => b = v.parse().unwrap_or(b),
                _ => {}
            }
        }
        Self {
            kind,
            k1_bits: k1.to_bits(),
            b_bits: b.to_bits(),
        }
    }

    /// The parameters this field scores with, given the request-level `base`.
    #[must_use]
    pub fn params(&self, base: Bm25Params) -> Bm25Params {
        match self.kind {
            SimilarityMode::Inherit => base,
            _ => Bm25Params {
                k1: f32::from_bits(self.k1_bits),
                b: f32::from_bits(self.b_bits),
            },
        }
    }

    /// Whether the field scores every match with just the boost.
    #[must_use]
    pub const fn is_boolean(&self) -> bool {
        matches!(self.kind, SimilarityMode::Boolean)
    }

    /// Boost factor of the `LegacyBM25` similarity (`1 + k1`), `1.0` for the others.
    #[must_use]
    pub fn boost_factor(&self) -> f32 {
        if matches!(self.kind, SimilarityMode::LegacyBm25) {
            1.0 + f32::from_bits(self.k1_bits)
        } else {
            1.0
        }
    }
}

/// Shard-level (or cluster-level for DFS) per-field collection statistics.
///
/// Mirrors Lucene `CollectionStatistics`: unmerged deleted documents remain counted in
/// [`Self::doc_count`] and [`Self::sum_total_term_freq`] until their segments are merged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShardFieldStats {
    /// Number of documents with at least one term in the field (`docCount`).
    pub doc_count: u64,
    /// Sum of all term frequencies in the field (`sumTotalTermFreq`).
    pub sum_total_term_freq: i64,
    /// Similarity the field is mapped with.
    pub similarity: FieldSimilarity,
}

impl ShardFieldStats {
    /// Creates shard statistics from raw totals.
    #[must_use]
    #[inline]
    pub const fn new(doc_count: u64, sum_total_term_freq: i64) -> Self {
        Self {
            doc_count,
            sum_total_term_freq,
            similarity: FieldSimilarity {
                kind: SimilarityMode::Inherit,
                k1_bits: 0,
                b_bits: 0,
            },
        }
    }

    /// Returns these statistics scored with `similarity`.
    #[must_use]
    pub const fn with_similarity(mut self, similarity: FieldSimilarity) -> Self {
        self.similarity = similarity;
        self
    }

    /// Aggregates per-segment [`FieldBm25Stats`] of one field into shard statistics.
    ///
    /// Segment statistics are summed verbatim — documents tombstoned in a `.del` file but not yet
    /// merged away stay counted, matching Lucene (`IndexReader.getSumTotalTermFreq` /
    /// `Terms.getDocCount` are not deletion-aware). Sums saturate instead of wrapping.
    #[must_use]
    pub fn from_segment_stats<'a>(stats: impl IntoIterator<Item = &'a FieldBm25Stats>) -> Self {
        let mut doc_count = 0_u64;
        let mut sum_total_term_freq = 0_u64;
        for seg in stats {
            doc_count = doc_count.saturating_add(seg.doc_count);
            sum_total_term_freq = sum_total_term_freq.saturating_add(seg.sum_total_term_freq);
        }
        Self::new(
            doc_count,
            i64::try_from(sum_total_term_freq).unwrap_or(i64::MAX),
        )
    }

    /// Average field length in `f64` (see [`compute_avgdl`]).
    #[must_use]
    #[inline]
    pub fn avgdl(&self) -> f64 {
        compute_avgdl(self.sum_total_term_freq, self.doc_count)
    }

    /// BM25 `idf` of a term with shard document frequency `doc_freq` (see [`compute_idf`]).
    #[must_use]
    #[inline]
    pub fn idf(&self, doc_freq: u64) -> f64 {
        compute_idf(self.doc_count, doc_freq)
    }
}

/// Largest per-document term frequency assumed by [`Bm25Scorer::score_cap`] (4,194,304
/// occurrences of one term in one field value).
pub const SCORE_CAP_MAX_TF: u32 = 1 << 22;

/// Per-term BM25 inputs: shard field statistics, term document frequency and query boost.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TermBm25Stats {
    /// Shard-level field statistics.
    pub field: ShardFieldStats,
    /// Shard-level document frequency of the term (`docFreq`, `<= field.doc_count`).
    pub doc_freq: u64,
    /// Query-time boost (`>= 0`, finite).
    pub boost: f32,
}

impl TermBm25Stats {
    /// Creates per-term statistics.
    #[must_use]
    #[inline]
    pub const fn new(field: ShardFieldStats, doc_freq: u64, boost: f32) -> Self {
        Self {
            field,
            doc_freq,
            boost,
        }
    }

    /// Validates `boost` and `doc_freq` invariants.
    pub fn validate(&self) -> QuorixResult<()> {
        if !(self.boost >= 0.0 && self.boost.is_finite()) {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "illegal boost value: {}, must be a non-negative finite value",
                    self.boost
                ),
            });
        }
        if self.doc_freq > self.field.doc_count {
            return Err(QuorixError::IllegalArgument {
                reason: format!(
                    "doc_freq ({}) must not exceed field doc_count ({})",
                    self.doc_freq, self.field.doc_count
                ),
            });
        }
        Ok(())
    }
}

/// Exact Lucene 10 BM25 `idf` in `f64`: `ln(1 + (N - df + 0.5) / (df + 0.5))`.
#[must_use]
#[inline]
pub fn compute_idf(doc_count: u64, doc_freq: u64) -> f64 {
    let n = doc_count as f64;
    let df = doc_freq as f64;
    (1.0_f64 + (n - df + 0.5_f64) / (df + 0.5_f64)).ln()
}

/// Exact Lucene 10 average field length in `f64`, returning `1.0` for empty fields
/// (`sum_total_term_freq <= 0 || doc_count == 0`) so scoring can never produce `NaN`.
#[must_use]
#[inline]
pub fn compute_avgdl(sum_total_term_freq: i64, doc_count: u64) -> f64 {
    if sum_total_term_freq <= 0 || doc_count == 0 {
        1.0_f64
    } else {
        sum_total_term_freq as f64 / doc_count as f64
    }
}

impl Bm25NormLut {
    /// Precomputes the 256-entry norm table `k1 * (1 - b + b * byte4_to_int(byte) / avgdl)` in
    /// `f64` and narrows each entry to `f32` (Lucene `BM25Similarity` `cache[]` parity).
    ///
    /// The table is monotonically non-decreasing in the norm byte.
    #[must_use]
    pub fn from_params(params: Bm25Params, avgdl: f64) -> Self {
        let k1 = f64::from(params.k1);
        let b = f64::from(params.b);
        let one_minus_b = 1.0_f64 - b;
        let mut lut = [0.0_f32; NORM_LUT_LEN];
        for (byte, slot) in lut.iter_mut().enumerate() {
            let doc_len = f64::from(byte4_to_int(byte as u8));
            *slot = (k1 * (one_minus_b + b * doc_len / avgdl)) as f32;
        }
        Self(lut)
    }
}

/// 64B-aligned staging buffer for 16 `norm_lut` values gathered by unrolled scalar loads.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormStagingBuf(pub [f32; STAGING_LANES]);

/// 64B-aligned staging buffer for 16 term frequencies converted to `f32`.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TfStagingBuf(pub [f32; STAGING_LANES]);

/// 64B-aligned staging buffer for 16 freshly computed scores prior to scatter/merge.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
struct ScoreStagingBuf([f32; STAGING_LANES]);

impl NormStagingBuf {
    /// Creates a buffer filled with `1.0` (a harmless padding value).
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self([1.0_f32; STAGING_LANES])
    }
}

impl Default for NormStagingBuf {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl TfStagingBuf {
    /// Creates a buffer filled with `1.0` (a harmless padding value).
    #[must_use]
    #[inline]
    pub const fn new() -> Self {
        Self([1.0_f32; STAGING_LANES])
    }
}

impl Default for TfStagingBuf {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Exact `f64` Lucene 10 BM25 oracle (full-precision `weight * tf / (tf + norm)`).
#[must_use]
pub fn score_oracle_f64(params: Bm25Params, stats: TermBm25Stats, tf: u32, norm_byte: u8) -> f64 {
    let idf = stats.field.idf(stats.doc_freq);
    let avgdl = stats.field.avgdl();
    let weight = f64::from(stats.boost) * idf;
    let k1 = f64::from(params.k1);
    let b = f64::from(params.b);
    let doc_len = f64::from(byte4_to_int(norm_byte));
    let norm = k1 * (1.0_f64 - b + b * doc_len / avgdl);
    let freq = f64::from(tf);
    weight * freq / (freq + norm)
}

/// Exact Lucene 10 `f32` oracle: `f64` `idf` / `avgdl`, `f32` `weight` and norm table entry, then a
/// single `f32` `weight * freq / (freq + norm)` evaluation.
#[must_use]
pub fn score_oracle_lucene10_f32(
    params: Bm25Params,
    stats: TermBm25Stats,
    tf: u32,
    norm_byte: u8,
) -> f32 {
    let idf = stats.field.idf(stats.doc_freq);
    let avgdl = stats.field.avgdl();
    let weight = (f64::from(stats.boost) * idf) as f32;
    let norm = (f64::from(params.k1)
        * (1.0_f64 - f64::from(params.b)
            + f64::from(params.b) * f64::from(byte4_to_int(norm_byte)) / avgdl))
        as f32;
    let freq = tf as f32;
    weight * freq / (freq + norm)
}

/// Shard-level SIMD BM25 scorer for one query term (`weight`, `norm_lut`, runtime-dispatched
/// `pulp::Arch`).
///
/// Every batch method requires `tf >= 1` for each scored document. With `k1 == 0` and `tf == 0`
/// the Lucene formula evaluates `0 / 0 = NaN`; posting lists never contain `tf == 0`.
#[derive(Debug, Clone)]
pub struct Bm25Scorer {
    params: Bm25Params,
    stats: TermBm25Stats,
    idf: f64,
    avgdl: f64,
    weight: f32,
    norm_lut: Bm25NormLut,
    arch: Arch,
}

impl Bm25Scorer {
    /// Creates a scorer using [`default_simd_arch`] (`Arch::Scalar` under Miri).
    pub fn new(params: Bm25Params, stats: TermBm25Stats) -> QuorixResult<Self> {
        Self::with_arch(params, stats, default_simd_arch())
    }

    /// Creates a scorer pinned to an explicit `pulp::Arch` (e.g. `Arch::Scalar` for parity tests).
    pub fn with_arch(params: Bm25Params, stats: TermBm25Stats, arch: Arch) -> QuorixResult<Self> {
        let similarity = stats.field.similarity;
        let params = similarity.params(params);
        params.validate()?;
        stats.validate()?;
        let (idf, weight) = if similarity.is_boolean() {
            (1.0, stats.boost)
        } else {
            let idf = stats.field.idf(stats.doc_freq);
            let boost = stats.boost * similarity.boost_factor();
            (idf, (f64::from(boost) * idf) as f32)
        };
        let avgdl = stats.field.avgdl();
        let norm_lut = Bm25NormLut::from_params(params, avgdl);
        Ok(Self {
            params,
            stats,
            idf,
            avgdl,
            weight,
            norm_lut,
            arch,
        })
    }

    /// Returns a copy sharing identical `weight` / `norm_lut` but dispatching through `arch`.
    #[must_use]
    pub fn rebind_arch(&self, arch: Arch) -> Self {
        let mut copy = self.clone();
        copy.arch = arch;
        copy
    }

    /// BM25 parameters.
    #[must_use]
    #[inline]
    pub const fn params(&self) -> Bm25Params {
        self.params
    }

    /// Term statistics this scorer was built from.
    #[must_use]
    #[inline]
    pub const fn stats(&self) -> TermBm25Stats {
        self.stats
    }

    /// Full-precision `f64` `idf`.
    #[must_use]
    #[inline]
    pub const fn idf(&self) -> f64 {
        self.idf
    }

    /// Full-precision `f64` `avgdl`.
    #[must_use]
    #[inline]
    pub const fn avgdl(&self) -> f64 {
        self.avgdl
    }

    /// `boost * idf` narrowed to `f32`.
    #[must_use]
    #[inline]
    pub const fn weight(&self) -> f32 {
        self.weight
    }

    /// Upper bound on `score_single(tf, norm)` for every `tf` that can occur and every norm byte,
    /// usable where only the scorer (not a block's `(freq, norm)` impact) is known.
    ///
    /// The score is `fl(fl(weight * tf) / fl(tf + norm))` with `norm >= norm_lut[0]`. When the
    /// denominator rounds strictly above `tf` the quotient is strictly below `weight` and the cap
    /// is exactly `weight`, which keeps exact score ties skippable. When `norm` is small enough
    /// relative to `tf` (for example `k1 == 0`) the denominator collapses to `tf` and the two
    /// roundings can push the score one ULP above `weight`; the cap is then the next `f32` above
    /// `weight`.
    ///
    /// The largest `tf` considered is `min(sum_total_term_freq, `[`SCORE_CAP_MAX_TF`]`)`: the
    /// exact-`weight` cap assumes no single document field holds a term more than that many
    /// times (the field-wide total is far looser than any real per-document frequency).
    /// The norm used is the smallest one a matching document can have, `norm_lut[1]`
    /// (a document containing the term has length `>= 1`).
    #[must_use]
    pub fn score_cap(&self) -> f32 {
        let w = self.weight;
        if w.is_nan() || w == f32::INFINITY {
            return f32::INFINITY;
        }
        if w <= 0.0 {
            return 0.0;
        }
        let ttf = self.stats.field.sum_total_term_freq;
        let max_tf = if ttf <= 0 {
            SCORE_CAP_MAX_TF
        } else {
            u32::try_from(ttf).unwrap_or(u32::MAX).min(SCORE_CAP_MAX_TF)
        };
        let max_tf_f = max_tf as f32;
        let exponent = i32::try_from((max_tf_f.to_bits() >> 23) & 0xff).unwrap_or(0) - 127;
        // `tf + norm` rounds strictly above `tf` for every `tf <= max_tf` iff `norm` exceeds half
        // an ULP of `max_tf` (ties-to-even may round back down on equality).
        let half_ulp = 2.0_f64.powi(exponent - 24);
        if f64::from(self.norm_lut.get(OMITTED_NORM_BYTE)) > half_ulp {
            w
        } else {
            f32::from_bits(w.to_bits() + 1)
        }
    }

    /// 256-entry norm table.
    #[must_use]
    #[inline]
    pub const fn norm_lut(&self) -> &Bm25NormLut {
        &self.norm_lut
    }

    /// Dispatch architecture used by batch methods.
    #[must_use]
    #[inline]
    pub const fn arch(&self) -> Arch {
        self.arch
    }

    /// Scores one `(tf, norm_byte)` pair: `weight * tf / (tf + norm_lut[norm_byte])`.
    #[must_use]
    #[inline]
    pub fn score_single(&self, tf: u32, norm_byte: u8) -> f32 {
        let freq = tf as f32;
        self.weight * freq / (freq + self.norm_lut.get(norm_byte))
    }

    /// Scores a Lucene [`Impact`] `(freq, norm)` pair.
    #[must_use]
    #[inline]
    pub fn score_impact(&self, impact: Impact) -> f32 {
        self.score_single(impact.freq, impact.norm)
    }

    /// Block-Max WAND upper bound over `impacts` (`0.0` when empty): the maximum of
    /// [`Self::max_score_upper_bound`] for every `(freq, norm)` entry, so it bounds the score of
    /// any document dominated by at least one impact.
    #[must_use]
    pub fn max_score_from_impacts(&self, impacts: &[Impact]) -> f32 {
        impacts.iter().fold(0.0_f32, |acc, &impact| {
            acc.max(self.max_score_upper_bound(impact.freq, impact.norm))
        })
    }

    /// Upper bound over a canonical [`ImpactFrontier`] (`0.0` when empty); see
    /// [`Self::max_score_from_impacts`].
    #[must_use]
    #[inline]
    pub fn max_score_from_frontier(&self, frontier: &ImpactFrontier) -> f32 {
        self.max_score_from_impacts(frontier.as_slice())
    }

    /// Block-Max WAND upper bound for every document with `tf <= max_tf` and
    /// `norm_byte >= min_norm_byte`: `score_single(tf, norm_byte) <= bound`.
    ///
    /// Mathematically the BM25 score is increasing in `tf` and decreasing in the norm byte (the
    /// norm table is monotone). In `f32`, however, `weight * tf / (tf + norm)` accumulates up to
    /// three correctly rounded operations, so two adjacent `tf` values can differ by one ULP in
    /// the wrong direction near saturation. The corner `(max_tf, min_norm_byte)` is therefore
    /// evaluated in `f64` from the same `f32` `weight` / table entry and inflated by
    /// [`UPPER_BOUND_SLACK`] (`1 + 2^-21`, far above the `~6 * 2^-24` accumulated rounding error
    /// and far below anything that affects pruning), which keeps the bound strictly
    /// conservative.
    #[must_use]
    #[inline]
    pub fn max_score_upper_bound(&self, max_tf: u32, min_norm_byte: u8) -> f32 {
        let freq = f64::from(max_tf as f32);
        let norm = f64::from(self.norm_lut.get(min_norm_byte));
        let exact = f64::from(self.weight) * freq / (freq + norm);
        let bound = (exact * UPPER_BOUND_SLACK) as f32;
        bound.max(self.score_single(max_tf, min_norm_byte))
    }

    /// Tight, provably sound upper bound for every document with `tf <= max_tf` and
    /// `norm_byte >= min_norm_byte`.
    ///
    /// For any fixed `tf >= 1`, `score_single(tf, norm_byte)` is monotone non-increasing in
    /// `norm_byte` under IEEE-754 round-to-nearest-even `f32` (since `norm_lut` is non-decreasing).
    /// Evaluating the exact maximum over `1..=max_tf` for small `max_tf` (`<= 8`) removes
    /// [`UPPER_BOUND_SLACK`] so blocks whose true max score equals the heap threshold can be
    /// skipped on exact score ties. Larger `max_tf` values fall back to
    /// [`Self::max_score_upper_bound`].
    #[must_use]
    #[inline]
    pub fn tight_upper_bound(&self, max_tf: u32, min_norm_byte: u8) -> f32 {
        if !self.weight.is_finite() || self.weight < 0.0 {
            return f32::INFINITY;
        }
        if max_tf == 0 {
            return 0.0;
        }
        if max_tf <= 8 {
            let mut best = self.score_single(1, min_norm_byte);
            for tf in 2..=max_tf {
                best = best.max(self.score_single(tf, min_norm_byte));
            }
            return best;
        }
        self.max_score_upper_bound(max_tf, min_norm_byte)
    }

    /// Scores a dense 1024-doc window, overwriting `scores[i] = score(tfs[i], norms[i])`.
    #[inline]
    pub fn score_dense_1024(
        &self,
        norms: &[u8; MICRO_BATCH_DOCS],
        tfs: &[u32; MICRO_BATCH_DOCS],
        scores: &mut ScoreBuffer,
    ) {
        self.run_dense::<false>(norms, tfs, scores);
    }

    /// Scores a dense 1024-doc window, accumulating `scores[i] += score(tfs[i], norms[i])`.
    #[inline]
    pub fn score_dense_1024_accum(
        &self,
        norms: &[u8; MICRO_BATCH_DOCS],
        tfs: &[u32; MICRO_BATCH_DOCS],
        scores: &mut ScoreBuffer,
    ) {
        self.run_dense::<true>(norms, tfs, scores);
    }

    /// Scores the `active_len` docs listed in `active_docs` (relative IDs `0..1024`), writing
    /// `scores[rel] = score(active_tfs[i], window_norms[rel])`. Inactive slots are untouched.
    ///
    /// # Panics
    ///
    /// Panics if `active_len > 1024`, `active_tfs.len() < active_len`, or a relative ID is
    /// `>= 1024`.
    #[inline]
    pub fn score_window_1024_masked(
        &self,
        active_docs: &ActiveDocIds,
        active_len: usize,
        window_norms: &[u8; MICRO_BATCH_DOCS],
        active_tfs: &[u32],
        scores: &mut ScoreBuffer,
    ) {
        self.run_masked::<false>(
            active_docs,
            active_len,
            window_norms,
            active_tfs,
            &mut scores.0,
        );
    }

    /// Like [`Self::score_window_1024_masked`] but accumulates `scores[rel] += score`.
    #[inline]
    pub fn score_window_1024_masked_accum(
        &self,
        active_docs: &ActiveDocIds,
        active_len: usize,
        window_norms: &[u8; MICRO_BATCH_DOCS],
        active_tfs: &[u32],
        scores: &mut ScoreBuffer,
    ) {
        self.run_masked::<true>(
            active_docs,
            active_len,
            window_norms,
            active_tfs,
            &mut scores.0,
        );
    }

    /// Like [`Self::score_window_1024_masked_accum`] but accumulates straight into a caller-owned
    /// 1024-lane array.
    #[inline]
    pub fn score_window_1024_masked_accum_into(
        &self,
        active_docs: &ActiveDocIds,
        active_len: usize,
        window_norms: &[u8; MICRO_BATCH_DOCS],
        active_tfs: &[u32],
        scores: &mut [f32; MICRO_BATCH_DOCS],
    ) {
        self.run_masked::<true>(active_docs, active_len, window_norms, active_tfs, scores);
    }

    /// Scores the `active_len` listed docs with one constant `tf` (all-`tf == 1` / constant-tf
    /// blocks), writing `scores[rel] = score(tf, window_norms[rel])`.
    ///
    /// # Panics
    ///
    /// Panics if `active_len > 1024` or a relative ID is `>= 1024`.
    #[inline]
    pub fn score_window_constant_tf(
        &self,
        active_docs: &ActiveDocIds,
        active_len: usize,
        window_norms: &[u8; MICRO_BATCH_DOCS],
        tf: u32,
        scores: &mut ScoreBuffer,
    ) {
        self.run_constant_tf::<false>(active_docs, active_len, window_norms, tf, scores);
    }

    /// Like [`Self::score_window_constant_tf`] but accumulates `scores[rel] += score`.
    #[inline]
    pub fn score_window_constant_tf_accum(
        &self,
        active_docs: &ActiveDocIds,
        active_len: usize,
        window_norms: &[u8; MICRO_BATCH_DOCS],
        tf: u32,
        scores: &mut ScoreBuffer,
    ) {
        self.run_constant_tf::<true>(active_docs, active_len, window_norms, tf, scores);
    }

    /// Scores up to 1024 decoded `doc_ids` against segment-wide `segment_norms`, writing
    /// `scores[i] = score(tfs[i], segment_norms[doc_ids[i]])` (output lane `i` ↔ `doc_ids[i]`).
    ///
    /// # Panics
    ///
    /// Panics if `doc_ids.len() != tfs.len()`, `doc_ids.len() > 1024`, or a doc ID is out of
    /// bounds of `segment_norms`.
    #[inline]
    pub fn score_indexed_batch(
        &self,
        doc_ids: &[u32],
        segment_norms: &[u8],
        tfs: &[u32],
        scores: &mut ScoreBuffer,
    ) {
        self.run_indexed::<false>(doc_ids, segment_norms, tfs, scores);
    }

    /// Like [`Self::score_indexed_batch`] but accumulates `scores[i] += score`.
    #[inline]
    pub fn score_indexed_batch_accum(
        &self,
        doc_ids: &[u32],
        segment_norms: &[u8],
        tfs: &[u32],
        scores: &mut ScoreBuffer,
    ) {
        self.run_indexed::<true>(doc_ids, segment_norms, tfs, scores);
    }

    #[inline]
    fn run_dense<const ACCUM: bool>(
        &self,
        norms: &[u8; MICRO_BATCH_DOCS],
        tfs: &[u32; MICRO_BATCH_DOCS],
        scores: &mut ScoreBuffer,
    ) {
        self.arch.dispatch(ScoreKernel::<_, ACCUM, false> {
            weight: self.weight,
            lut: &self.norm_lut.0,
            lanes: DenseLanes { norms, tfs },
            rel: &[],
            out: &mut scores.0,
        });
    }

    #[inline]
    fn run_masked<const ACCUM: bool>(
        &self,
        active_docs: &ActiveDocIds,
        active_len: usize,
        window_norms: &[u8; MICRO_BATCH_DOCS],
        active_tfs: &[u32],
        scores: &mut [f32; MICRO_BATCH_DOCS],
    ) {
        assert!(
            active_len <= MICRO_BATCH_DOCS,
            "active_len {active_len} exceeds {MICRO_BATCH_DOCS}"
        );
        assert!(
            active_tfs.len() >= active_len,
            "active_tfs.len() {} < active_len {active_len}",
            active_tfs.len()
        );
        let rel = &active_docs.0[..active_len];
        self.arch.dispatch(ScoreKernel::<_, ACCUM, true> {
            weight: self.weight,
            lut: &self.norm_lut.0,
            lanes: MaskedLanes {
                rel,
                window_norms,
                tfs: &active_tfs[..active_len],
            },
            rel,
            out: scores,
        });
    }

    #[inline]
    fn run_constant_tf<const ACCUM: bool>(
        &self,
        active_docs: &ActiveDocIds,
        active_len: usize,
        window_norms: &[u8; MICRO_BATCH_DOCS],
        tf: u32,
        scores: &mut ScoreBuffer,
    ) {
        assert!(
            active_len <= MICRO_BATCH_DOCS,
            "active_len {active_len} exceeds {MICRO_BATCH_DOCS}"
        );
        let rel = &active_docs.0[..active_len];
        self.arch.dispatch(ScoreKernel::<_, ACCUM, true> {
            weight: self.weight,
            lut: &self.norm_lut.0,
            lanes: ConstantTfLanes {
                rel,
                window_norms,
                tf,
            },
            rel,
            out: &mut scores.0,
        });
    }

    #[inline]
    fn run_indexed<const ACCUM: bool>(
        &self,
        doc_ids: &[u32],
        segment_norms: &[u8],
        tfs: &[u32],
        scores: &mut ScoreBuffer,
    ) {
        assert_eq!(doc_ids.len(), tfs.len(), "doc_ids/tfs length mismatch");
        assert!(
            doc_ids.len() <= MICRO_BATCH_DOCS,
            "batch of {} docs exceeds {MICRO_BATCH_DOCS}",
            doc_ids.len()
        );
        self.arch.dispatch(ScoreKernel::<_, ACCUM, false> {
            weight: self.weight,
            lut: &self.norm_lut.0,
            lanes: IndexedLanes {
                doc_ids,
                segment_norms,
                tfs,
            },
            rel: &[],
            out: &mut scores.0[..doc_ids.len()],
        });
    }
}

/// Per-lane `(norm_byte, tf)` source feeding the staging buffers.
trait Lanes {
    /// Total number of lanes (documents) to score.
    fn len(&self) -> usize;

    /// Norm byte of `lane` (used for ragged tails).
    fn norm_byte(&self, lane: usize) -> u8;

    /// Term frequency of `lane` (used for ragged tails).
    fn tf(&self, lane: usize) -> u32;

    /// Loads the 16 norm bytes and 16 term frequencies of `[base, base + 16)`.
    fn load16(&self, base: usize) -> ([u8; STAGING_LANES], [u32; STAGING_LANES]);
}

struct DenseLanes<'a> {
    norms: &'a [u8; MICRO_BATCH_DOCS],
    tfs: &'a [u32; MICRO_BATCH_DOCS],
}

impl Lanes for DenseLanes<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        MICRO_BATCH_DOCS
    }

    #[inline(always)]
    fn norm_byte(&self, lane: usize) -> u8 {
        self.norms[lane]
    }

    #[inline(always)]
    fn tf(&self, lane: usize) -> u32 {
        self.tfs[lane]
    }

    #[inline(always)]
    fn load16(&self, base: usize) -> ([u8; STAGING_LANES], [u32; STAGING_LANES]) {
        (
            load_array(&self.norms[base..]),
            load_array(&self.tfs[base..]),
        )
    }
}

struct IndexedLanes<'a> {
    doc_ids: &'a [u32],
    segment_norms: &'a [u8],
    tfs: &'a [u32],
}

impl Lanes for IndexedLanes<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.doc_ids.len()
    }

    #[inline(always)]
    fn norm_byte(&self, lane: usize) -> u8 {
        self.segment_norms[self.doc_ids[lane] as usize]
    }

    #[inline(always)]
    fn tf(&self, lane: usize) -> u32 {
        self.tfs[lane]
    }

    #[inline(always)]
    fn load16(&self, base: usize) -> ([u8; STAGING_LANES], [u32; STAGING_LANES]) {
        let ids: [u32; STAGING_LANES] = load_array(&self.doc_ids[base..]);
        let norms = unrolled::<u8>(|k| self.segment_norms[ids[k] as usize]);
        (norms, load_array(&self.tfs[base..]))
    }
}

struct MaskedLanes<'a> {
    rel: &'a [u16],
    window_norms: &'a [u8; MICRO_BATCH_DOCS],
    tfs: &'a [u32],
}

impl Lanes for MaskedLanes<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.rel.len()
    }

    #[inline(always)]
    fn norm_byte(&self, lane: usize) -> u8 {
        self.window_norms[self.rel[lane] as usize]
    }

    #[inline(always)]
    fn tf(&self, lane: usize) -> u32 {
        self.tfs[lane]
    }

    #[inline(always)]
    fn load16(&self, base: usize) -> ([u8; STAGING_LANES], [u32; STAGING_LANES]) {
        let rel: [u16; STAGING_LANES] = load_array(&self.rel[base..]);
        let norms = unrolled::<u8>(|k| self.window_norms[usize::from(rel[k])]);
        (norms, load_array(&self.tfs[base..]))
    }
}

struct ConstantTfLanes<'a> {
    rel: &'a [u16],
    window_norms: &'a [u8; MICRO_BATCH_DOCS],
    tf: u32,
}

impl Lanes for ConstantTfLanes<'_> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.rel.len()
    }

    #[inline(always)]
    fn norm_byte(&self, lane: usize) -> u8 {
        self.window_norms[self.rel[lane] as usize]
    }

    #[inline(always)]
    fn tf(&self, _lane: usize) -> u32 {
        self.tf
    }

    #[inline(always)]
    fn load16(&self, base: usize) -> ([u8; STAGING_LANES], [u32; STAGING_LANES]) {
        let rel: [u16; STAGING_LANES] = load_array(&self.rel[base..]);
        let norms = unrolled::<u8>(|k| self.window_norms[usize::from(rel[k])]);
        (norms, [self.tf; STAGING_LANES])
    }
}

/// Copies the first 16 elements of `src` with a single bounds check.
#[inline(always)]
fn load_array<T: Copy>(src: &[T]) -> [T; STAGING_LANES] {
    let (head, _) = src.split_at(STAGING_LANES);
    let mut out = [head[0]; STAGING_LANES];
    out.copy_from_slice(head);
    out
}

/// Builds `[f(0), f(1), ..., f(15)]` from 16 explicitly unrolled evaluations.
#[inline(always)]
fn unrolled<T>(f: impl Fn(usize) -> T) -> [T; STAGING_LANES] {
    [
        f(0),
        f(1),
        f(2),
        f(3),
        f(4),
        f(5),
        f(6),
        f(7),
        f(8),
        f(9),
        f(10),
        f(11),
        f(12),
        f(13),
        f(14),
        f(15),
    ]
}

/// Stages 16 full lanes starting at `base` with unrolled scalar LUT loads (never a gather).
#[inline(always)]
fn stage_full<L: Lanes>(
    lanes: &L,
    base: usize,
    lut: &[f32; NORM_LUT_LEN],
    norm_stage: &mut NormStagingBuf,
    tf_stage: &mut TfStagingBuf,
) {
    let (norm_bytes, tfs) = lanes.load16(base);
    norm_stage.0 = unrolled(|k| lut[usize::from(norm_bytes[k])]);
    tf_stage.0 = unrolled(|k| tfs[k] as f32);
}

/// Stages the final `< 16` lanes, padding the remainder with harmless `1.0` values.
#[inline(always)]
fn stage_partial<L: Lanes>(
    lanes: &L,
    base: usize,
    valid: usize,
    lut: &[f32; NORM_LUT_LEN],
    norm_stage: &mut NormStagingBuf,
    tf_stage: &mut TfStagingBuf,
) {
    *norm_stage = NormStagingBuf::new();
    *tf_stage = TfStagingBuf::new();
    for k in 0..valid {
        norm_stage.0[k] = lut[usize::from(lanes.norm_byte(base + k))];
        tf_stage.0[k] = lanes.tf(base + k) as f32;
    }
}

/// `out[k] (+)= weight * tf[k] / (tf[k] + norm[k])` for 16 lanes via native SIMD division.
#[inline(always)]
fn compute16<S: Simd, const ACCUM: bool>(
    simd: S,
    weight: f32,
    weight_v: S::f32s,
    tf_stage: &TfStagingBuf,
    norm_stage: &NormStagingBuf,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), STAGING_LANES);
    let (tf_vecs, tf_tail) = S::as_simd_f32s(&tf_stage.0);
    let (norm_vecs, norm_tail) = S::as_simd_f32s(&norm_stage.0);
    let (out_vecs, out_tail) = S::as_mut_simd_f32s(out);

    for ((&tf_v, &norm_v), out_v) in tf_vecs.iter().zip(norm_vecs).zip(out_vecs.iter_mut()) {
        let num = simd.mul_f32s(weight_v, tf_v);
        let den = simd.add_f32s(tf_v, norm_v);
        let score = simd.div_f32s(num, den);
        *out_v = if ACCUM {
            simd.add_f32s(*out_v, score)
        } else {
            score
        };
    }
    for ((&tf, &norm), out) in tf_tail.iter().zip(norm_tail).zip(out_tail.iter_mut()) {
        let score = weight * tf / (tf + norm);
        if ACCUM {
            *out += score;
        } else {
            *out = score;
        }
    }
}

/// Generic 16-lane staged scoring kernel.
///
/// `SCATTER == false`: lane `i` is written to `out[i]`. `SCATTER == true`: lane `i` is written to
/// `out[rel[i]]`. `ACCUM` selects overwrite (`=`) versus accumulate (`+=`).
struct ScoreKernel<'a, L: Lanes, const ACCUM: bool, const SCATTER: bool> {
    weight: f32,
    lut: &'a [f32; NORM_LUT_LEN],
    lanes: L,
    rel: &'a [u16],
    out: &'a mut [f32],
}

impl<L: Lanes, const ACCUM: bool, const SCATTER: bool> WithSimd
    for ScoreKernel<'_, L, ACCUM, SCATTER>
{
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let Self {
            weight,
            lut,
            lanes,
            rel,
            out,
        } = self;
        let weight_v = simd.splat_f32s(weight);
        let total = lanes.len();
        let full = total - total % STAGING_LANES;

        let mut norm_stage = NormStagingBuf::new();
        let mut tf_stage = TfStagingBuf::new();
        let mut score_stage = ScoreStagingBuf([0.0_f32; STAGING_LANES]);

        let mut base = 0;
        while base < full {
            stage_full(&lanes, base, lut, &mut norm_stage, &mut tf_stage);
            if SCATTER {
                compute16::<S, false>(
                    simd,
                    weight,
                    weight_v,
                    &tf_stage,
                    &norm_stage,
                    &mut score_stage.0,
                );
                merge_scatter::<ACCUM>(&rel[base..base + STAGING_LANES], &score_stage.0, out);
            } else {
                compute16::<S, ACCUM>(
                    simd,
                    weight,
                    weight_v,
                    &tf_stage,
                    &norm_stage,
                    &mut out[base..base + STAGING_LANES],
                );
            }
            base += STAGING_LANES;
        }

        if full < total {
            let valid = total - full;
            stage_partial(&lanes, full, valid, lut, &mut norm_stage, &mut tf_stage);
            compute16::<S, false>(
                simd,
                weight,
                weight_v,
                &tf_stage,
                &norm_stage,
                &mut score_stage.0,
            );
            if SCATTER {
                merge_scatter::<ACCUM>(&rel[full..], &score_stage.0[..valid], out);
            } else {
                merge_dense::<ACCUM>(&mut out[full..], &score_stage.0[..valid]);
            }
        }
    }
}

#[inline(always)]
fn merge_scatter<const ACCUM: bool>(rel: &[u16], scores: &[f32], out: &mut [f32]) {
    for (&slot, &score) in rel.iter().zip(scores) {
        let dst = &mut out[usize::from(slot)];
        if ACCUM {
            *dst += score;
        } else {
            *dst = score;
        }
    }
}

#[inline(always)]
fn merge_dense<const ACCUM: bool>(out: &mut [f32], scores: &[f32]) {
    for (dst, &score) in out.iter_mut().zip(scores) {
        if ACCUM {
            *dst += score;
        } else {
            *dst = score;
        }
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use super::*;

    fn stats(doc_count: u64, doc_freq: u64, sum: i64, boost: f32) -> TermBm25Stats {
        TermBm25Stats::new(ShardFieldStats::new(doc_count, sum), doc_freq, boost)
    }

    #[test]
    fn score_cap_bounds_every_score_for_zero_k1() {
        let mut exceeded_weight = false;
        for doc_freq in 1_u64..=400 {
            let st = stats(
                1_000_000,
                doc_freq,
                5_000_000,
                1.0 + doc_freq as f32 * 0.0137,
            );
            for k1 in [0.0_f32, 1.0e-9, 0.01] {
                let params = Bm25Params::new(k1, 0.75).unwrap();
                let s = Bm25Scorer::new(params, st).unwrap();
                let cap = s.score_cap();
                assert!(cap >= s.weight());
                for tf in 1..=300_u32 {
                    for norm in [0_u8, 1, 40, 255] {
                        let score = s.score_single(tf, norm);
                        assert!(score <= cap, "k1={k1} tf={tf} score={score} cap={cap}");
                        exceeded_weight |= score > s.weight();
                    }
                }
            }
        }
        assert!(
            exceeded_weight,
            "search space never hit the one-ULP overshoot"
        );
    }

    #[test]
    fn score_cap_is_exact_weight_for_default_params() {
        let st = stats(1_000_000, 1_000, 50_000_000, 2.0);
        let s = Bm25Scorer::new(Bm25Params::default(), st).unwrap();
        assert_eq!(s.score_cap(), s.weight());
        let unknown = stats(1_000_000, 1_000, 0, 2.0);
        let s = Bm25Scorer::new(Bm25Params::default(), unknown).unwrap();
        assert_eq!(s.score_cap(), s.weight());
        let k0 = Bm25Scorer::new(Bm25Params::new(0.0, 0.75).unwrap(), st).unwrap();
        assert!(k0.score_cap() > k0.weight());
    }

    #[test]
    fn tight_upper_bound_covers_every_score_for_zero_k1() {
        for doc_freq in 1_u64..=200 {
            let st = stats(
                1_000_000,
                doc_freq,
                5_000_000,
                1.0 + doc_freq as f32 * 0.0137,
            );
            let s = Bm25Scorer::new(Bm25Params::new(0.0, 0.75).unwrap(), st).unwrap();
            for max_tf in [1_u32, 3, 8, 9, 40, 300] {
                let ub = s.tight_upper_bound(max_tf, 0);
                for tf in 1..=max_tf {
                    assert!(
                        s.score_single(tf, 0) <= ub,
                        "df={doc_freq} tf={tf} max_tf={max_tf}"
                    );
                }
            }
        }
    }

    #[test]
    fn staging_buffers_are_cache_line_aligned() {
        assert_eq!(size_of::<NormStagingBuf>(), 64);
        assert_eq!(size_of::<TfStagingBuf>(), 64);
        assert_eq!(align_of::<NormStagingBuf>(), 64);
        assert_eq!(align_of::<TfStagingBuf>(), 64);
    }

    #[test]
    fn omitted_norm_byte_decodes_to_length_one() {
        assert_eq!(OMITTED_NORM_BYTE, 1);
        assert_eq!(byte4_to_int(OMITTED_NORM_BYTE), 1);
    }

    #[test]
    fn params_validation() {
        assert!(Bm25Params::default().is_valid());
        assert!(Bm25Params::new(0.0, 0.0).is_ok());
        assert!(Bm25Params::new(1.2, 1.0).is_ok());
        for (k1, b) in [
            (-0.1, 0.5),
            (f32::NAN, 0.5),
            (f32::INFINITY, 0.5),
            (1.2, -0.01),
            (1.2, 1.01),
            (1.2, f32::NAN),
        ] {
            assert!(Bm25Params::new(k1, b).is_err(), "k1={k1} b={b}");
        }
    }

    #[test]
    fn scorer_rejects_invalid_inputs() {
        let p = Bm25Params::default();
        assert!(Bm25Scorer::new(p, stats(10, 11, 100, 1.0)).is_err());
        assert!(Bm25Scorer::new(p, stats(10, 1, 100, -1.0)).is_err());
        assert!(Bm25Scorer::new(p, stats(10, 1, 100, f32::NAN)).is_err());
        assert!(Bm25Scorer::new(Bm25Params { k1: -1.0, b: 0.5 }, stats(10, 1, 100, 1.0)).is_err());
    }

    #[test]
    fn single_matches_oracle_for_sample() {
        let p = Bm25Params::default();
        let st = stats(1_000, 10, 9_000, 1.0);
        let scorer = Bm25Scorer::new(p, st).expect("valid scorer");
        let got = scorer.score_single(3, 12);
        let want = score_oracle_f64(p, st, 3, 12);
        assert!((f64::from(got) - want).abs() < 1e-5);
    }

    #[test]
    fn from_segment_stats_sums_verbatim() {
        let segs = [
            FieldBm25Stats {
                field_id: 1,
                doc_count: 10,
                sum_total_term_freq: 100,
                sum_doc_freq: 50,
            },
            FieldBm25Stats {
                field_id: 1,
                doc_count: 5,
                sum_total_term_freq: 25,
                sum_doc_freq: 10,
            },
        ];
        let shard = ShardFieldStats::from_segment_stats(&segs);
        assert_eq!(shard, ShardFieldStats::new(15, 125));
        assert_eq!(
            ShardFieldStats::from_segment_stats(core::iter::empty()),
            ShardFieldStats::default()
        );
    }
}
