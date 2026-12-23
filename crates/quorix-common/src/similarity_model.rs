//! Term similarities other than BM25: the divergence-from-randomness family (`DFR`), divergence
//! from independence (`DFI`), information based (`IB`) and the two language models. Each model
//! turns `(freq, field length)` and the term statistics into a score, in the same operation
//! order as the Lucene `SimilarityBase` subclasses.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::suboptimal_flops
)]

use std::f64::consts::LN_2;

use serde::{Deserialize, Serialize};

/// Statistics a [`SimModel`] scores with (`BasicStats` of Lucene).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimStats {
    /// Query boost.
    pub boost: f64,
    /// Documents with the field (`docCount`).
    pub num_docs: i64,
    /// Tokens of the field in all documents (`sumTotalTermFreq`).
    pub num_tokens: i64,
    /// Average field length.
    pub avg_field_length: f64,
    /// Documents with the term.
    pub doc_freq: i64,
    /// Occurrences of the term in all documents.
    pub total_term_freq: i64,
}

impl SimStats {
    /// Builds the statistics of one term from field and term counts.
    #[must_use]
    pub fn new(boost: f32, doc_count: i64, sum_ttf: i64, doc_freq: i64, ttf: i64) -> Self {
        Self {
            boost: f64::from(boost),
            num_docs: doc_count,
            num_tokens: sum_ttf,
            avg_field_length: sum_ttf as f64 / doc_count as f64,
            doc_freq,
            total_term_freq: ttf,
        }
    }
}

/// Basic model of `DFR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BasicModel {
    /// Geometric approximation of Bose-Einstein (`g`).
    G,
    /// Inverse term frequency (`if`).
    If,
    /// Inverse document frequency (`in`).
    In,
    /// Inverse expected document frequency (`ine`).
    Ine,
}

/// After effect of `DFR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AfterEffect {
    /// Bernoulli (`b`).
    B,
    /// Laplace (`l`).
    L,
}

/// Term frequency normalization with its hyper-parameter (bits of an `f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Norm {
    /// `no`.
    No,
    /// `h1` with `c`.
    H1(u32),
    /// `h2` with `c`.
    H2(u32),
    /// `h3` with `mu`.
    H3(u32),
    /// `z` with `z`.
    Z(u32),
}

/// Independence measure of `DFI`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Independence {
    /// `standardized`.
    Standardized,
    /// `saturated`.
    Saturated,
    /// `chisquared`.
    ChiSquared,
}

/// Distribution of `IB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Distribution {
    /// Log-logistic (`ll`).
    Ll,
    /// Smoothed power law (`spl`).
    Spl,
}

/// Lambda of `IB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Lambda {
    /// Document frequency based (`df`).
    Df,
    /// Total term frequency based (`ttf`).
    Ttf,
}

/// A scoring model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SimModel {
    /// Divergence from randomness.
    Dfr {
        /// Basic model.
        basic: BasicModel,
        /// After effect.
        after: AfterEffect,
        /// Normalization.
        norm: Norm,
    },
    /// Divergence from independence.
    Dfi(Independence),
    /// Information based.
    Ib {
        /// Distribution.
        dist: Distribution,
        /// Lambda.
        lambda: Lambda,
        /// Normalization.
        norm: Norm,
    },
    /// Language model with Dirichlet smoothing; `mu` as `f32` bits.
    LmDirichlet(u32),
    /// Language model with Jelinek-Mercer smoothing; `lambda` as `f32` bits.
    LmJelinekMercer(u32),
}

fn log2(x: f64) -> f64 {
    x.ln() / LN_2
}

impl Norm {
    fn tfn(self, st: &SimStats, tf: f64, len: f64) -> f64 {
        match self {
            Self::No => tf,
            Self::H1(c) => tf * f64::from(f32::from_bits(c)) * (st.avg_field_length / len),
            Self::H2(c) => {
                tf * log2(1.0 + f64::from(f32::from_bits(c)) * st.avg_field_length / len)
            }
            Self::H3(mu) => {
                let mu = f32::from_bits(mu);
                let ratio =
                    (st.total_term_freq as f32 + 1.0_f32) / (st.num_tokens as f32 + 1.0_f32);
                let smoothed = mu * ratio;
                (tf + f64::from(smoothed)) / (len + f64::from(mu)) * f64::from(mu)
            }
            Self::Z(z) => tf * (st.avg_field_length / len).powf(f64::from(f32::from_bits(z))),
        }
    }

    fn text(self) -> String {
        match self {
            Self::No => "no".to_owned(),
            Self::H1(c) => format!("h1/{:?}", f32::from_bits(c)),
            Self::H2(c) => format!("h2/{:?}", f32::from_bits(c)),
            Self::H3(c) => format!("h3/{:?}", f32::from_bits(c)),
            Self::Z(c) => format!("z/{:?}", f32::from_bits(c)),
        }
    }

    fn from_text(text: &str) -> Option<Self> {
        let (name, arg) = text.split_once('/').unwrap_or((text, ""));
        let bits = || arg.parse::<f32>().ok().map(f32::to_bits);
        Some(match name {
            "no" => Self::No,
            "h1" => Self::H1(bits()?),
            "h2" => Self::H2(bits()?),
            "h3" => Self::H3(bits()?),
            "z" => Self::Z(bits()?),
            _ => return None,
        })
    }
}

impl SimModel {
    /// Score of a document with `freq` occurrences in a field of `len` tokens, narrowed to
    /// `f32` the way the Lucene scorer does.
    #[must_use]
    pub fn score(&self, st: &SimStats, freq: f32, len: f32) -> f32 {
        self.score_f64(st, f64::from(freq), f64::from(len)) as f32
    }

    fn score_f64(&self, st: &SimStats, freq: f64, len: f64) -> f64 {
        match *self {
            Self::Dfr { basic, after, norm } => {
                let tfn = norm.tfn(st, freq, len);
                let ae = match after {
                    AfterEffect::B => {
                        let f = st.total_term_freq + 1;
                        let n = st.doc_freq + 1;
                        (f as f64 + 1.0) / n as f64
                    }
                    AfterEffect::L => 1.0,
                };
                st.boost * basic.score(st, tfn, ae)
            }
            Self::Dfi(measure) => {
                let expected = (st.total_term_freq + 1) as f64 * len / (st.num_tokens + 1) as f64;
                if freq <= expected {
                    return 0.0;
                }
                let m = match measure {
                    Independence::Standardized => (freq - expected) / expected.sqrt(),
                    Independence::Saturated => (freq - expected) / expected,
                    Independence::ChiSquared => (freq - expected) * (freq - expected) / expected,
                };
                st.boost * log2(m + 1.0)
            }
            Self::Ib { dist, lambda, norm } => {
                let lambda = match lambda {
                    Lambda::Df => {
                        let l = ((st.doc_freq as f64 + 1.0) / (st.num_docs as f64 + 1.0)) as f32;
                        if l == 1.0 { l.next_down() } else { l }
                    }
                    Lambda::Ttf => {
                        let l =
                            ((st.total_term_freq as f64 + 1.0) / (st.num_docs as f64 + 1.0)) as f32;
                        if l == 1.0 { l.next_up() } else { l }
                    }
                };
                let tfn = norm.tfn(st, freq, len);
                st.boost * dist.score(tfn, f64::from(lambda))
            }
            Self::LmDirichlet(mu) => {
                let mu = f64::from(f32::from_bits(mu));
                let p = (st.total_term_freq as f64 + 1.0) / (st.num_tokens as f64 + 1.0);
                let score = st.boost * ((1.0 + freq / (mu * p)).ln() + (mu / (len + mu)).ln());
                if score > 0.0 { score } else { 0.0 }
            }
            Self::LmJelinekMercer(lambda) => {
                let lambda = f32::from_bits(lambda);
                let p = (st.total_term_freq as f64 + 1.0) / (st.num_tokens as f64 + 1.0);
                let one_minus = f64::from(1.0_f32 - lambda);
                st.boost * (1.0 + (one_minus * freq / len) / (f64::from(lambda) * p)).ln()
            }
        }
    }

    /// Compact text kept in a segment.
    #[must_use]
    pub fn to_segment_string(&self) -> String {
        match *self {
            Self::Dfr { basic, after, norm } => {
                let b = match basic {
                    BasicModel::G => "g",
                    BasicModel::If => "if",
                    BasicModel::In => "in",
                    BasicModel::Ine => "ine",
                };
                let a = match after {
                    AfterEffect::B => "b",
                    AfterEffect::L => "l",
                };
                format!("DFR:b={b},a={a},n={}", norm.text())
            }
            Self::Dfi(m) => format!(
                "DFI:m={}",
                match m {
                    Independence::Standardized => "s",
                    Independence::Saturated => "t",
                    Independence::ChiSquared => "c",
                }
            ),
            Self::Ib { dist, lambda, norm } => format!(
                "IB:d={},l={},n={}",
                match dist {
                    Distribution::Ll => "ll",
                    Distribution::Spl => "spl",
                },
                match lambda {
                    Lambda::Df => "df",
                    Lambda::Ttf => "ttf",
                },
                norm.text()
            ),
            Self::LmDirichlet(mu) => format!("LMD:mu={:?}", f32::from_bits(mu)),
            Self::LmJelinekMercer(l) => format!("LMJM:l={:?}", f32::from_bits(l)),
        }
    }

    /// Parses [`Self::to_segment_string`] output; `None` for any other text.
    #[must_use]
    pub fn from_segment_string(text: &str) -> Option<Self> {
        let (name, rest) = text.split_once(':')?;
        let get = |key: &str| {
            rest.split(',')
                .find_map(|p| p.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
        };
        match name {
            "DFR" => Some(Self::Dfr {
                basic: match get("b")? {
                    "g" => BasicModel::G,
                    "if" => BasicModel::If,
                    "in" => BasicModel::In,
                    "ine" => BasicModel::Ine,
                    _ => return None,
                },
                after: match get("a")? {
                    "b" => AfterEffect::B,
                    "l" => AfterEffect::L,
                    _ => return None,
                },
                norm: Norm::from_text(get("n")?)?,
            }),
            "DFI" => Some(Self::Dfi(match get("m")? {
                "s" => Independence::Standardized,
                "t" => Independence::Saturated,
                "c" => Independence::ChiSquared,
                _ => return None,
            })),
            "IB" => Some(Self::Ib {
                dist: match get("d")? {
                    "ll" => Distribution::Ll,
                    "spl" => Distribution::Spl,
                    _ => return None,
                },
                lambda: match get("l")? {
                    "df" => Lambda::Df,
                    "ttf" => Lambda::Ttf,
                    _ => return None,
                },
                norm: Norm::from_text(get("n")?)?,
            }),
            "LMD" => Some(Self::LmDirichlet(get("mu")?.parse::<f32>().ok()?.to_bits())),
            "LMJM" => Some(Self::LmJelinekMercer(
                get("l")?.parse::<f32>().ok()?.to_bits(),
            )),
            _ => None,
        }
    }

    /// Type name of the model as `index.similarity.<name>.type` spells it.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Dfr { .. } => "DFR",
            Self::Dfi(_) => "DFI",
            Self::Ib { .. } => "IB",
            Self::LmDirichlet(_) => "LMDirichlet",
            Self::LmJelinekMercer(_) => "LMJelinekMercer",
        }
    }
}

impl BasicModel {
    fn score(self, st: &SimStats, tfn: f64, ae_times_1p_tfn: f64) -> f64 {
        let n = st.num_docs;
        match self {
            Self::G => {
                let f = (st.total_term_freq + 1) as f64;
                let lambda = f / (n as f64 + f);
                let a = log2(lambda + 1.0);
                let b = log2((1.0 + lambda) / lambda);
                (b - (b - a) / (1.0 + tfn)) * ae_times_1p_tfn
            }
            Self::If => {
                let a = log2(1.0 + (n + 1) as f64 / (st.total_term_freq as f64 + 0.5));
                a * ae_times_1p_tfn * (1.0 - 1.0 / (1.0 + tfn))
            }
            Self::In => {
                let a = log2((n + 1) as f64 / (st.doc_freq as f64 + 0.5));
                a * ae_times_1p_tfn * (1.0 - 1.0 / (1.0 + tfn))
            }
            Self::Ine => {
                let nf = n as f64;
                let ne = nf * (1.0 - ((n - 1) as f64 / nf).powf(st.total_term_freq as f64));
                let a = log2((n + 1) as f64 / (ne + 0.5));
                a * ae_times_1p_tfn * (1.0 - 1.0 / (1.0 + tfn))
            }
        }
    }
}

impl Distribution {
    fn score(self, tfn: f64, lambda: f64) -> f64 {
        match self {
            Self::Ll => -(lambda / (tfn + lambda)).ln(),
            Self::Spl => {
                let mut q = 1.0 - 1.0 / (tfn + 1.0);
                if q == 1.0 {
                    q = 1.0_f64.next_down();
                }
                let mut pow = lambda.powf(q);
                if pow == lambda {
                    pow = if lambda < 1.0 {
                        lambda.next_up()
                    } else {
                        lambda.next_down()
                    };
                }
                let fraction = (pow - lambda) / (1.0 - lambda);
                (-fraction.ln()).max(0.0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats() -> SimStats {
        SimStats::new(2.0, 1100, 3000, 100, 130)
    }

    #[test]
    fn segment_strings_round_trip() {
        let models = [
            SimModel::Dfr {
                basic: BasicModel::G,
                after: AfterEffect::L,
                norm: Norm::H2(2.5_f32.to_bits()),
            },
            SimModel::Dfi(Independence::ChiSquared),
            SimModel::Ib {
                dist: Distribution::Spl,
                lambda: Lambda::Ttf,
                norm: Norm::Z(0.3_f32.to_bits()),
            },
            SimModel::LmDirichlet(2000.0_f32.to_bits()),
            SimModel::LmJelinekMercer(0.1_f32.to_bits()),
        ];
        for m in models {
            assert_eq!(
                SimModel::from_segment_string(&m.to_segment_string()),
                Some(m)
            );
        }
        assert_eq!(SimModel::from_segment_string("BM25:k1=1.2"), None);
    }

    #[test]
    fn scores_grow_with_frequency() {
        let m = SimModel::Dfr {
            basic: BasicModel::In,
            after: AfterEffect::B,
            norm: Norm::H2(1.0_f32.to_bits()),
        };
        let a = m.score(&stats(), 1.0, 20.0);
        let b = m.score(&stats(), 5.0, 20.0);
        assert!(a > 0.0 && b > a);
    }

    #[test]
    fn dfi_scores_nothing_at_or_below_expectation() {
        let m = SimModel::Dfi(Independence::Standardized);
        assert_eq!(m.score(&stats(), 0.1, 20.0), 0.0);
        assert!(m.score(&stats(), 30.0, 20.0) > 0.0);
    }
}
