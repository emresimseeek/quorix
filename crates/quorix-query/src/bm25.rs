//! Lucene 10 / OpenSearch 3.10.1 shard-level SIMD BM25.
//!
//! # Exact formula
//!
//! Scores follow Lucene 10 `BM25Similarity` operation for operation, in 32-bit floats:
//!
//! ```text
//! idf      = (f32) ln(1 + (N - df + 0.5) / (df + 0.5))               (ln in f64, narrowed)
//! avgdl    = (f32) (sum_total_term_freq / N)   (1.0 when empty)       (division in f64)
//! weight   = boost * idf                                              (f32)
//! inv[byte] = 1 / (k1 * ((1 - b) + b * byte4_to_int(byte) / avgdl))   (f32, 256 entries)
//! score    = weight - weight / (1 + freq * inv[norm_byte])            (f32)
//! ```
//!
//! No fused multiply-add is used anywhere, so the scalar path and every SIMD back-end produce
//! the same bits, and the same bits as Lucene. `N` / `df` / `sum_total_term_freq` are **shard**
//! statistics (or cluster statistics for `dfs_query_then_fetch`) that, exactly like Lucene,
//! still count unmerged deleted documents.
//!
//! # Monotonicity and bounds
//!
//! `freq * inv`, `1 + x`, `weight / y` and `weight - z` are each monotone under round-to-nearest,
//! so the score is non-decreasing in `freq` and non-increasing in the norm byte (`inv` is
//! non-increasing in it) in `f32` itself. The best score of a block is therefore the score at its
//! largest frequency and smallest norm, and no score exceeds `weight` (`weight - z` with
//! `z >= 0`). The bounds of this module are exact, without any slack.
//!
//! # Sums over clauses
//!
//! Where Lucene adds the scores of several clauses (disjunction, conjunction, `MaxScore` and
//! boolean windows) it sums the `f32` scores in a `double` and narrows once. Adding two scores
//! is the same in `f32` (the `f64` sum of two `f32` values is exact). Only the sums of three or
//! more scores need an `f64` accumulator; see [`Bm25Scorer::score_window_1024_masked_accum_f64`].
//!
//! # Gather-free SIMD inner loop
//!
//! `inv[norms[doc]]` lookups are NEVER lowered to `vgatherdps` (3-10x slower under Intel
//! Downfall / GDS mitigation, and absent on ARM64 NEON). Instead each group of 16 documents is
//! staged with 16-way unrolled scalar loads into 64B-aligned `[f32; 16]` buffers
//! ([`NormStagingBuf`], [`TfStagingBuf`]) and scored with `pulp::WithSimd` native vector division
//! (`vdivps` on AVX2/AVX-512, `fdiv v.4s` on NEON), one division per document.
//!
//! Everything here is 100% safe Rust.

use pulp::{Arch, Simd, WithSimd};
use quorix_common::similarity_model::{SimModel, SimStats};
use quorix_common::{QuorixError, QuorixResult};
use quorix_index::{FieldBm25Stats, Impact, ImpactFrontier, byte4_to_int, int_to_byte4};

use crate::batch::{
    ActiveDocIds, Bm25NormLut, MICRO_BATCH_DOCS, NORM_LUT_LEN, ScoreBuffer, default_simd_arch,
};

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
    model: Option<SimModel>,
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
                    model: None,
                };
            }
            "BM25" if !rest.is_empty() => SimilarityMode::Bm25,
            "LegacyBM25" => SimilarityMode::LegacyBm25,
            _ => {
                return Self {
                    model: SimModel::from_segment_string(text),
                    ..Self::default()
                };
            }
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
            model: None,
        }
    }

    /// The scoring model of a `DFR`, `DFI`, `IB` or language model similarity.
    #[must_use]
    pub const fn model(&self) -> Option<SimModel> {
        self.model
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
    /// Occurrences of the term being scored in all documents (`totalTermFreq`), `0` when the
    /// statistics are not those of a term or the count is unknown.
    pub term_total_freq: u64,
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
                model: None,
            },
            term_total_freq: 0,
        }
    }

    /// Returns these statistics scored with `similarity`.
    #[must_use]
    pub const fn with_similarity(mut self, similarity: FieldSimilarity) -> Self {
        self.similarity = similarity;
        self
    }

    /// Returns these statistics for a term that occurs `total_term_freq` times in all documents.
    #[must_use]
    pub const fn with_term_total_freq(mut self, total_term_freq: u64) -> Self {
        self.term_total_freq = total_term_freq;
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
    /// Precomputes the 256-entry table of inverse norms
    /// `1 / (k1 * ((1 - b) + b * byte4_to_int(byte) / avgdl))` in `f32` arithmetic with the
    /// `f32` average length, exactly like the `cache` of Lucene's `BM25Similarity`.
    ///
    /// The table is monotonically non-increasing in the norm byte; with `k1 == 0` every entry is
    /// infinite, which scores every match with the plain weight.
    #[must_use]
    pub fn from_params(params: Bm25Params, avgdl: f64) -> Self {
        let k1 = params.k1;
        let b = params.b;
        let avgdl = avgdl as f32;
        let one_minus_b = 1.0_f32 - b;
        let mut lut = [0.0_f32; NORM_LUT_LEN];
        for (byte, slot) in lut.iter_mut().enumerate() {
            let doc_len = byte4_to_int(byte as u8) as f32;
            *slot = 1.0_f32 / (k1 * (one_minus_b + b * doc_len / avgdl));
        }
        Self(lut)
    }
}

/// 64B-aligned staging buffer for 16 inverse-norm table values gathered by unrolled scalar loads.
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

/// Mathematical `f64` BM25 value `weight * tf / (tf + norm)` without any narrowing, for checking
/// the `f32` scores within a rounding budget.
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

/// Lucene 10 `BM25Similarity` score, evaluated straight from the statistics with no table:
/// `f32` `idf`, `avgdl` and `weight`, `1 / (k1 * ((1 - b) + b * dl / avgdl))` in `f32`, then
/// `weight - weight / (1 + freq * normInverse)`.
#[must_use]
pub fn score_oracle_lucene10_f32(
    params: Bm25Params,
    stats: TermBm25Stats,
    tf: u32,
    norm_byte: u8,
) -> f32 {
    let idf = stats.field.idf(stats.doc_freq) as f32;
    let avgdl = stats.field.avgdl() as f32;
    let weight = stats.boost * idf;
    let doc_len = byte4_to_int(norm_byte) as f32;
    let norm_inverse = 1.0_f32 / (params.k1 * ((1.0_f32 - params.b) + params.b * doc_len / avgdl));
    let freq = tf as f32;
    weight - weight / (1.0_f32 + freq * norm_inverse)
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
    model: Option<ModelState>,
}

/// Statistics a [`SimModel`] scores one term with; without a known `totalTermFreq` the document
/// frequency stands in for it.
#[must_use]
pub(crate) fn term_sim_stats(field: &ShardFieldStats, doc_freq: u64, boost: f32) -> SimStats {
    let ttf = if field.term_total_freq == 0 {
        doc_freq
    } else {
        field.term_total_freq
    };
    SimStats::new(
        boost,
        i64::try_from(field.doc_count.max(1)).unwrap_or(i64::MAX),
        field.sum_total_term_freq.max(1),
        i64::try_from(doc_freq).unwrap_or(i64::MAX),
        i64::try_from(ttf).unwrap_or(i64::MAX),
    )
}

/// Field length of every norm byte.
#[must_use]
pub(crate) fn norm_lengths() -> [f32; NORM_LUT_LEN] {
    let mut lengths = [0.0_f32; NORM_LUT_LEN];
    for (byte, slot) in lengths.iter_mut().enumerate() {
        *slot = byte4_to_int(byte as u8) as f32;
    }
    lengths
}

/// A non-BM25 model with the statistics of one term and the field length of every norm byte.
#[derive(Debug, Clone)]
struct ModelState {
    model: SimModel,
    stats: SimStats,
    lengths: [f32; NORM_LUT_LEN],
}

impl ModelState {
    #[inline]
    fn score(&self, tf: u32, norm_byte: u8) -> f32 {
        self.model
            .score(&self.stats, tf as f32, self.lengths[usize::from(norm_byte)])
    }

    #[allow(clippy::needless_range_loop)]
    fn run<L: Lanes, const ACCUM: bool, const SCATTER: bool>(
        &self,
        lanes: &L,
        rel: &[u16],
        out: &mut [f32],
    ) {
        for lane in 0..lanes.len() {
            let score = self.score(lanes.tf(lane), lanes.norm_byte(lane));
            let slot = if SCATTER {
                usize::from(rel[lane])
            } else {
                lane
            };
            if ACCUM {
                out[slot] += score;
            } else {
                out[slot] = score;
            }
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn run_f64<L: Lanes>(&self, lanes: &L, rel: &[u16], out: &mut [f64; MICRO_BATCH_DOCS]) {
        for lane in 0..lanes.len() {
            let score = self.score(lanes.tf(lane), lanes.norm_byte(lane));
            out[usize::from(rel[lane])] += f64::from(score);
        }
    }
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
        let model = similarity.model().map(|model| ModelState {
            model,
            stats: term_sim_stats(&stats.field, stats.doc_freq, stats.boost),
            lengths: norm_lengths(),
        });
        let (idf, weight) = if similarity.is_boolean() {
            (1.0, stats.boost)
        } else {
            let idf = stats.field.idf(stats.doc_freq);
            let boost = stats.boost * similarity.boost_factor();
            (idf, boost * (idf as f32))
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
            model,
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

    /// `boost * idf` with `idf` narrowed to `f32` first, as Lucene computes it.
    #[must_use]
    #[inline]
    pub const fn weight(&self) -> f32 {
        self.weight
    }

    /// Upper bound on `score_single(tf, norm)` for every `tf` and every norm byte, usable where
    /// only the scorer (not a block's `(freq, norm)` impact) is known: the weight itself.
    ///
    /// `score = fl(weight - z)` with `z = fl(weight / y) >= 0`, and rounding never takes
    /// `weight - z` above `weight`, so `score <= weight` for every input. With `k1 == 0` the
    /// score equals `weight`, so the cap is also attained.
    #[must_use]
    pub fn score_cap(&self) -> f32 {
        if self.model.is_some() {
            return f32::INFINITY;
        }
        let w = self.weight;
        if w.is_nan() || w == f32::INFINITY {
            f32::INFINITY
        } else {
            w.max(0.0)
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

    /// Scores one `(tf, norm_byte)` pair: `weight - weight / (1 + tf * inv[norm_byte])`, the
    /// exact `f32` operations of Lucene's `BM25Similarity`.
    #[must_use]
    #[inline]
    pub fn score_single(&self, tf: u32, norm_byte: u8) -> f32 {
        if let Some(m) = &self.model {
            return m.score(tf, norm_byte);
        }
        let freq = tf as f32;
        self.weight - self.weight / (1.0_f32 + freq * self.norm_lut.get(norm_byte))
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
    /// `norm_byte >= min_norm_byte`: the score of the corner `(max_tf, min_norm_byte)`.
    ///
    /// Exact, not merely conservative: `score_single` is non-decreasing in `tf` and
    /// non-increasing in the norm byte (see the module documentation), so no covered document
    /// scores above the corner, and a block whose best score equals the heap threshold can be
    /// skipped. A non-finite or negative weight has no bound (`INFINITY`).
    #[must_use]
    #[inline]
    pub fn max_score_upper_bound(&self, max_tf: u32, min_norm_byte: u8) -> f32 {
        if self.model.is_some() || !self.weight.is_finite() || self.weight < 0.0 {
            return f32::INFINITY;
        }
        if max_tf == 0 {
            return 0.0;
        }
        self.score_single(max_tf, min_norm_byte)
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

    /// Like [`Self::score_window_1024_masked_accum_into`] but adds the `f32` scores into an `f64`
    /// accumulator, as Lucene sums the scores of three or more clauses before narrowing once.
    ///
    /// # Panics
    ///
    /// Panics if `active_len > 1024`, `active_tfs.len() < active_len`, or a relative ID is
    /// `>= 1024`.
    #[inline]
    pub fn score_window_1024_masked_accum_f64(
        &self,
        active_docs: &ActiveDocIds,
        active_len: usize,
        window_norms: &[u8; MICRO_BATCH_DOCS],
        active_tfs: &[u32],
        acc: &mut [f64; MICRO_BATCH_DOCS],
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
        if let Some(m) = &self.model {
            let lanes = MaskedLanes {
                rel,
                window_norms,
                tfs: &active_tfs[..active_len],
            };
            m.run_f64(&lanes, rel, acc);
            return;
        }
        self.arch.dispatch(ScoreKernelF64 {
            weight: self.weight,
            lut: &self.norm_lut.0,
            lanes: MaskedLanes {
                rel,
                window_norms,
                tfs: &active_tfs[..active_len],
            },
            rel,
            out: acc,
        });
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
        if let Some(m) = &self.model {
            m.run::<_, ACCUM, false>(&DenseLanes { norms, tfs }, &[], &mut scores.0);
            return;
        }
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
        if let Some(m) = &self.model {
            let lanes = MaskedLanes {
                rel,
                window_norms,
                tfs: &active_tfs[..active_len],
            };
            m.run::<_, ACCUM, true>(&lanes, rel, scores);
            return;
        }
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
        if let Some(m) = &self.model {
            let lanes = ConstantTfLanes {
                rel,
                window_norms,
                tf,
            };
            m.run::<_, ACCUM, true>(&lanes, rel, &mut scores.0);
            return;
        }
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
        if let Some(m) = &self.model {
            let lanes = IndexedLanes {
                doc_ids,
                segment_norms,
                tfs,
            };
            m.run::<_, ACCUM, false>(&lanes, &[], &mut scores.0[..doc_ids.len()]);
            return;
        }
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

/// `out[k] (+)= weight - weight / (1 + tf[k] * inv[k])` for 16 lanes via native SIMD division.
///
/// Multiplication, addition, division and subtraction are separate correctly rounded operations
/// (never fused), so every back-end agrees bit for bit with [`Bm25Scorer::score_single`].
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
    let one_v = simd.splat_f32s(1.0);

    for ((&tf_v, &inv_v), out_v) in tf_vecs.iter().zip(norm_vecs).zip(out_vecs.iter_mut()) {
        let x = simd.mul_f32s(tf_v, inv_v);
        let den = simd.add_f32s(one_v, x);
        let z = simd.div_f32s(weight_v, den);
        let score = simd.sub_f32s(weight_v, z);
        *out_v = if ACCUM {
            simd.add_f32s(*out_v, score)
        } else {
            score
        };
    }
    for ((&tf, &inv), out) in tf_tail.iter().zip(norm_tail).zip(out_tail.iter_mut()) {
        let score = weight - weight / (1.0_f32 + tf * inv);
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

/// Scatter kernel that adds the scores into an `f64` accumulator (`acc[rel[i]] += score`).
struct ScoreKernelF64<'a, L: Lanes> {
    weight: f32,
    lut: &'a [f32; NORM_LUT_LEN],
    lanes: L,
    rel: &'a [u16],
    out: &'a mut [f64; MICRO_BATCH_DOCS],
}

impl<L: Lanes> WithSimd for ScoreKernelF64<'_, L> {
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
            compute16::<S, false>(
                simd,
                weight,
                weight_v,
                &tf_stage,
                &norm_stage,
                &mut score_stage.0,
            );
            add_scatter_f64(&rel[base..base + STAGING_LANES], &score_stage.0, out);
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
            add_scatter_f64(&rel[full..], &score_stage.0[..valid], out);
        }
    }
}

#[inline(always)]
fn add_scatter_f64(rel: &[u16], scores: &[f32], out: &mut [f64; MICRO_BATCH_DOCS]) {
    for (&slot, &score) in rel.iter().zip(scores) {
        out[usize::from(slot)] += f64::from(score);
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

    // Golden values computed from the Lucene formula with every operation rounded to 32 bits
    // (`weight - weight / (1 + freq * normInverse)`).
    const GOLDEN_A: [(u32, u8, u32); 5] = [
        (1, 1, 0x4050_565d),
        (3, 12, 0x4042_72be),
        (2, 40, 0x3fb9_3052),
        (7, 5, 0x4082_e0ec),
        (1, 12, 0x3fe9_567e),
    ];
    const GOLDEN_B: [(u32, u8, u32); 5] = [
        (1, 1, 0x414b_4006),
        (3, 12, 0x4164_91d3),
        (2, 40, 0x4131_6806),
        (7, 5, 0x417d_bf0e),
        (1, 12, 0x4130_b448),
    ];

    #[test]
    fn single_scores_match_lucene_bits() {
        for (st, weight_bits, golden) in [
            (stats(1_000, 10, 9_000, 1.0), 0x4091_d60e_u32, GOLDEN_A),
            (
                stats(1_000_000, 1_234, 50_000_000, 2.5),
                0x4185_f11a,
                GOLDEN_B,
            ),
        ] {
            let s = Bm25Scorer::with_arch(Bm25Params::default(), st, Arch::Scalar).unwrap();
            assert_eq!(s.weight().to_bits(), weight_bits);
            for (tf, norm, bits) in golden {
                assert_eq!(
                    s.score_single(tf, norm).to_bits(),
                    bits,
                    "tf={tf} norm={norm}"
                );
                assert_eq!(
                    score_oracle_lucene10_f32(Bm25Params::default(), st, tf, norm).to_bits(),
                    bits
                );
            }
        }
    }

    #[test]
    fn kernel_matches_score_single_bit_for_bit() {
        let st = stats(1_000_000, 1_234, 50_000_000, 2.5);
        let simd = Bm25Scorer::new(Bm25Params::default(), st).unwrap();
        let scalar = simd.rebind_arch(Arch::Scalar);
        let mut docs = ActiveDocIds::new();
        let mut norms = [0_u8; MICRO_BATCH_DOCS];
        let n = 301;
        let mut tfs = Vec::new();
        for (i, slot) in docs.0.iter_mut().enumerate().take(n) {
            *slot = (i * 3) as u16;
            tfs.push(1 + (i as u32 * 7) % 40);
        }
        for (i, norm) in norms.iter_mut().enumerate() {
            *norm = (i * 5 % 256) as u8;
        }
        let mut a = [0.0_f32; MICRO_BATCH_DOCS];
        let mut b = [0.0_f32; MICRO_BATCH_DOCS];
        let mut wide = [0.0_f64; MICRO_BATCH_DOCS];
        simd.score_window_1024_masked_accum_into(&docs, n, &norms, &tfs, &mut a);
        scalar.score_window_1024_masked_accum_into(&docs, n, &norms, &tfs, &mut b);
        simd.score_window_1024_masked_accum_f64(&docs, n, &norms, &tfs, &mut wide);
        for (i, &tf) in tfs.iter().enumerate() {
            let rel = usize::from(docs.0[i]);
            let want = scalar.score_single(tf, norms[rel]);
            assert_eq!(a[rel].to_bits(), want.to_bits());
            assert_eq!(b[rel].to_bits(), want.to_bits());
            assert_eq!(wide[rel], f64::from(want));
        }
    }

    #[test]
    fn sum_of_three_scores_narrowed_once_matches_lucene() {
        // Three terms of one field, one document with freq 1 and norm byte 12 each. The `f32`
        // sum is one ULP above the sum Lucene narrows from `double`.
        let mut acc = [0.0_f64; MICRO_BATCH_DOCS];
        let mut docs = ActiveDocIds::new();
        docs.0[0] = 0;
        let norms = [12_u8; MICRO_BATCH_DOCS];
        let mut float_sum = 0.0_f32;
        for df in [10, 37, 411] {
            let s = Bm25Scorer::new(Bm25Params::default(), stats(1_000, df, 9_000, 1.0)).unwrap();
            s.score_window_1024_masked_accum_f64(&docs, 1, &norms, &[1], &mut acc);
            float_sum += s.score_single(1, 12);
        }
        assert_eq!(float_sum.to_bits(), 0x405f_81c8);
        assert_eq!((acc[0] as f32).to_bits(), 0x405f_81c7);
    }

    #[test]
    fn score_cap_is_the_weight_and_bounds_every_score() {
        for doc_freq in [1_u64, 7, 400, 999_999] {
            let st = stats(
                1_000_000,
                doc_freq,
                5_000_000,
                1.0 + doc_freq as f32 * 0.0137,
            );
            for k1 in [0.0_f32, 1.0e-9, 0.01, 1.2, 100.0] {
                let params = Bm25Params::new(k1, 0.75).unwrap();
                let s = Bm25Scorer::new(params, st).unwrap();
                assert_eq!(s.score_cap(), s.weight());
                for tf in [1_u32, 2, 3, 300, 1 << 20, u32::MAX] {
                    for norm in [0_u8, 1, 40, 255] {
                        assert!(s.score_single(tf, norm) <= s.score_cap());
                    }
                }
            }
        }
        let k0 = Bm25Scorer::new(
            Bm25Params::new(0.0, 0.75).unwrap(),
            stats(1_000, 10, 9_000, 1.0),
        )
        .unwrap();
        assert_eq!(k0.score_single(5, 40), k0.weight());
    }

    #[test]
    fn upper_bound_is_the_corner_score_and_covers_the_block() {
        for k1 in [0.0_f32, 0.3, 1.2] {
            let st = stats(1_000_000, 1_234, 50_000_000, 2.5);
            let s = Bm25Scorer::new(Bm25Params::new(k1, 0.75).unwrap(), st).unwrap();
            for max_tf in [1_u32, 2, 9, 40, 5_000] {
                for min_norm in [0_u8, 1, 30, 120, 255] {
                    let ub = s.max_score_upper_bound(max_tf, min_norm);
                    assert_eq!(ub.to_bits(), s.score_single(max_tf, min_norm).to_bits());
                    for tf in 1..=max_tf.min(60) {
                        for norm in [min_norm, min_norm.saturating_add(1), 255] {
                            assert!(s.score_single(tf, norm.max(min_norm)) <= ub);
                        }
                    }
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
