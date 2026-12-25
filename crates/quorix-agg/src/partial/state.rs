//! States of the metric aggregations: what has to be known of some documents to merge a metric
//! with the same one of other documents.

use std::collections::HashMap;

use quorix_common::QuorixResult;
use quorix_query::ScriptValue;

use super::damaged;
use crate::ast::{AggKind, MetricAggSpec, MetricResult, PercentileMethod, format_optional_value};
use crate::cardinality::HllPlusPlus;
use crate::geo_matrix::{GeoBoundsAccumulator, GeoCentroidAccumulator, MatrixStatsAccumulator};
use crate::metrics::{AnyMetricAccumulator, Render};
use crate::percentiles::{
    HdrCounts, HdrHistogram, PercentileRanksAccumulator, PercentileSketch, PercentilesAccumulator,
    TDigest, merged_absolute_deviation,
};
use crate::top_hits::SentRow;
use crate::traits::{AggMemoryTracker, MetricAccumulator};

/// The state of one metric over some documents.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum MetricState {
    /// A number of values and what was computed of them, a sum followed by its compensation.
    Numbers {
        count: u64,
        values: Vec<f64>,
    },
    /// Hashes of the distinct values.
    Hashes(Vec<u64>),
    /// Registers of a dense cardinality sketch.
    Registers(Vec<u8>),
    /// Means and weights of the centroids of every shard. Shards are merged in one pass at the
    /// end, because merging digests step by step depends on the steps.
    Digests {
        shards: Vec<Vec<(f64, f64)>>,
        /// What the only shard with values computed of its digest before it was compressed.
        value: Option<f64>,
    },
    Hdr(HdrCounts),
    /// The best rows of a `top_hits` or `top_metrics`, and what is known of all documents.
    Rows {
        total: u64,
        max_score: Option<f64>,
        rows: Vec<SentRow>,
    },
    /// The combined states of a `scripted_metric`.
    Scripts(Vec<ScriptValue>),
}

/// Rough size of a script value in memory.
fn script_bytes(value: &ScriptValue) -> usize {
    core::mem::size_of::<ScriptValue>()
        + match value {
            ScriptValue::String(text) => text.len(),
            ScriptValue::Array(items) => items.iter().map(script_bytes).sum(),
            ScriptValue::Object(map) => map
                .iter()
                .map(|(name, value)| name.len() + 24 + script_bytes(value))
                .sum(),
            _ => 0,
        }
}

fn row_bytes(row: &SentRow) -> usize {
    core::mem::size_of::<SentRow>()
        + row.keys.len() * 32
        + row.hit.source.as_ref().map_or(0, |source| source.0.len())
        + row
            .hit
            .fields
            .iter()
            .map(|(name, values)| name.len() + values.len() * 32)
            .sum::<usize>()
}

fn centroids(digest: &TDigest) -> Vec<(f64, f64)> {
    digest
        .clone()
        .centroids()
        .into_iter()
        .map(|c| (c.mean, c.weight))
        .collect()
}

impl MetricState {
    pub(crate) fn digest_of(digest: &TDigest, value: Option<f64>) -> Self {
        let shards = if digest.is_empty() {
            Vec::new()
        } else {
            vec![centroids(digest)]
        };
        Self::Digests { shards, value }
    }

    /// The state of percentiles, from the sketches of the shards.
    pub(crate) fn of_sketches<'a>(sketches: impl Iterator<Item = &'a PercentileSketch>) -> Self {
        let mut shards = Vec::new();
        let mut hdr: Option<HdrCounts> = None;
        for sketch in sketches {
            match sketch {
                PercentileSketch::TDigest(digest) if digest.is_empty() => {}
                PercentileSketch::TDigest(digest) => shards.push(centroids(digest)),
                PercentileSketch::Hdr(histogram) => match &mut hdr {
                    Some(all) => all.merge(histogram.counts()),
                    None => hdr = Some(histogram.counts()),
                },
            }
        }
        match hdr {
            Some(counts) => Self::Hdr(counts),
            None => Self::Digests {
                shards,
                value: None,
            },
        }
    }

    pub(crate) fn estimated_bytes(&self) -> u64 {
        let heap = match self {
            Self::Numbers { values, .. } => values.len() * 8,
            Self::Hashes(hashes) => hashes.len() * 8,
            Self::Registers(registers) => registers.len(),
            Self::Digests { shards, .. } => shards.iter().map(|s| s.len() * 16 + 24).sum(),
            Self::Hdr(counts) => (counts.positive.len() + counts.negative.len()) * 24,
            Self::Rows { rows, .. } => rows.iter().map(row_bytes).sum(),
            Self::Scripts(states) => states.iter().map(script_bytes).sum(),
        };
        (core::mem::size_of::<Self>() + heap) as u64
    }

    /// Merges the states of an aggregation of this `kind` over different documents.
    /// Of equal rows those of an index with a smaller number in `places` come first.
    pub(crate) fn merge(
        kind: &AggKind,
        states: Vec<Self>,
        places: &HashMap<&str, usize>,
    ) -> QuorixResult<Self> {
        let wrong = || damaged("the state of a metric belongs to another metric");
        let AggKind::Metric(spec) = kind else {
            let mut all = Vec::new();
            for state in states {
                let Self::Scripts(own) = state else {
                    return Err(wrong());
                };
                all.extend(own);
            }
            return Ok(Self::Scripts(all));
        };
        match spec {
            MetricAggSpec::TopHits(_) | MetricAggSpec::TopMetrics(_) => {
                let mut documents = 0_u64;
                let mut best: Option<f64> = None;
                let mut all = Vec::new();
                for state in states {
                    let Self::Rows {
                        total,
                        max_score,
                        rows,
                    } = state
                    else {
                        return Err(wrong());
                    };
                    documents = documents.saturating_add(total);
                    best = match (best, max_score) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        (a, b) => a.or(b),
                    };
                    all.extend(rows);
                }
                // The sort after it keeps the order of equal rows.
                if !places.is_empty() {
                    all.sort_by_key(|row| {
                        let index = row.hit.index.as_deref();
                        index
                            .and_then(|name| places.get(name))
                            .copied()
                            .unwrap_or(usize::MAX)
                    });
                }
                Ok(Self::Rows {
                    total: documents,
                    max_score: best,
                    rows: match spec {
                        MetricAggSpec::TopHits(s) => crate::top_hits::merge_hits(s, all),
                        MetricAggSpec::TopMetrics(s) => crate::top_hits::merge_metric_rows(s, all),
                        _ => all,
                    },
                })
            }
            MetricAggSpec::Cardinality(s) => {
                let mut sketch = HllPlusPlus::new(s.precision_threshold);
                for state in states {
                    sketch.merge_state(state).ok_or_else(wrong)?;
                }
                Ok(sketch.into_state())
            }
            MetricAggSpec::Percentiles(_)
            | MetricAggSpec::PercentileRanks(_)
            | MetricAggSpec::MedianAbsoluteDeviation(_) => {
                let mut states = states.into_iter();
                let mut all = states.next().ok_or_else(wrong)?;
                for state in states {
                    all.absorb_sketch(state).ok_or_else(wrong)?;
                }
                Ok(all)
            }
            _ => {
                let (count, values) = accumulate(spec, states)?.numbers().ok_or_else(wrong)?;
                Ok(Self::Numbers { count, values })
            }
        }
    }

    fn absorb_sketch(&mut self, other: Self) -> Option<()> {
        match (self, other) {
            (
                Self::Digests { shards, value },
                Self::Digests {
                    shards: more,
                    value: other_value,
                },
            ) => {
                if shards.is_empty() {
                    *value = other_value;
                } else if !more.is_empty() {
                    *value = None;
                }
                shards.extend(more);
            }
            (Self::Hdr(counts), Self::Hdr(more)) => counts.merge(more),
            _ => return None,
        }
        Some(())
    }

    /// The result that the state gives; `render` is how the field shows its values.
    pub(crate) fn finish(
        self,
        spec: &MetricAggSpec,
        render: Option<&Render>,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<MetricResult> {
        let wrong = || damaged("the state of a metric belongs to another metric");
        match spec {
            MetricAggSpec::Cardinality(s) => {
                let mut sketch = HllPlusPlus::new(s.precision_threshold);
                sketch.merge_state(self).ok_or_else(wrong)?;
                Ok(MetricResult::Cardinality {
                    value: sketch.finalize_estimate(),
                })
            }
            MetricAggSpec::TopHits(s) => match self {
                Self::Rows {
                    total,
                    max_score,
                    rows,
                } => Ok(MetricResult::TopHits(Box::new(
                    crate::top_hits::hits_of_rows(s, total, max_score, rows),
                ))),
                _ => Err(wrong()),
            },
            MetricAggSpec::TopMetrics(_) => match self {
                Self::Rows { rows, .. } => Ok(MetricResult::TopMetrics(
                    crate::top_hits::metrics_of_rows(rows),
                )),
                _ => Err(wrong()),
            },
            MetricAggSpec::Percentiles(s) => {
                let sketch = self.sketch(s.method, tracker)?.ok_or_else(wrong)?;
                Ok(PercentilesAccumulator::new(s.clone()).read(sketch))
            }
            MetricAggSpec::PercentileRanks(s) => {
                let sketch = self.sketch(s.method, tracker)?.ok_or_else(wrong)?;
                Ok(PercentileRanksAccumulator::new(s.clone()).read(sketch))
            }
            MetricAggSpec::MedianAbsoluteDeviation(s) => {
                let Self::Digests { shards, value } = self else {
                    return Err(wrong());
                };
                let value = match value {
                    Some(value) => Some(value),
                    None => merged_absolute_deviation(
                        merged_digest(&shards, s.compression)?,
                        s.compression,
                    ),
                };
                Ok(MetricResult::Single {
                    value,
                    value_as_string: format_optional_value(value, s.format.as_deref()),
                })
            }
            _ => {
                let mut acc = accumulate(spec, vec![self])?;
                if let (Accumulator::Plain(acc), Some(render)) = (&mut acc, render) {
                    acc.mark_render(render);
                }
                Ok(acc.finalize())
            }
        }
    }

    fn sketch(
        self,
        method: PercentileMethod,
        tracker: &mut AggMemoryTracker<'_>,
    ) -> QuorixResult<Option<PercentileSketch>> {
        Ok(match (method, self) {
            (PercentileMethod::TDigest { compression }, Self::Digests { shards, .. }) => Some(
                PercentileSketch::TDigest(merged_digest(&shards, compression)?),
            ),
            (
                PercentileMethod::Hdr {
                    number_of_significant_value_digits,
                },
                Self::Hdr(counts),
            ) => HdrHistogram::from_counts(number_of_significant_value_digits, &counts, tracker)?
                .map(PercentileSketch::Hdr),
            _ => None,
        })
    }
}

/// More values than all shards of an index can hold, and few enough for exact whole numbers.
const MAX_DIGEST_WEIGHT: f64 = (1_u64 << 40) as f64;

fn merged_digest(shards: &[Vec<(f64, f64)>], compression: f64) -> QuorixResult<TDigest> {
    let total: f64 = shards.iter().flatten().map(|&(_, weight)| weight).sum();
    let sound = |&(mean, weight): &(f64, f64)| mean.is_finite() && weight >= 1.0;
    if !shards.iter().flatten().all(sound) || total > MAX_DIGEST_WEIGHT {
        return Err(damaged("a digest has impossible centroids"));
    }
    let (means, weights) = shards.iter().flatten().copied().unzip();
    Ok(TDigest::from_centroids(means, weights, compression))
}

/// The accumulators whose state is a list of numbers.
enum Accumulator {
    Plain(AnyMetricAccumulator),
    GeoBounds(GeoBoundsAccumulator),
    GeoCentroid(GeoCentroidAccumulator),
    Matrix(MatrixStatsAccumulator),
}

impl Accumulator {
    fn new(spec: &MetricAggSpec) -> Self {
        match spec {
            MetricAggSpec::GeoBounds(s) => Self::GeoBounds(GeoBoundsAccumulator::new(s.clone())),
            MetricAggSpec::GeoCentroid(s) => {
                Self::GeoCentroid(GeoCentroidAccumulator::new(s.clone()))
            }
            MetricAggSpec::MatrixStats(s) => Self::Matrix(MatrixStatsAccumulator::new(s.clone())),
            _ => Self::Plain(AnyMetricAccumulator::from_spec(spec)),
        }
    }

    fn numbers(&self) -> Option<(u64, Vec<f64>)> {
        match self {
            Self::Plain(acc) => acc.numbers(),
            Self::GeoBounds(acc) => Some(acc.numbers()),
            Self::GeoCentroid(acc) => Some(acc.numbers()),
            Self::Matrix(acc) => Some(acc.numbers()),
        }
    }

    fn add_numbers(&mut self, count: u64, numbers: &[f64]) -> Option<()> {
        match self {
            Self::Plain(acc) => acc.add_numbers(count, numbers),
            Self::GeoBounds(acc) => acc.add_numbers(count, numbers),
            Self::GeoCentroid(acc) => acc.add_numbers(count, numbers),
            Self::Matrix(acc) => acc.add_numbers(count, numbers),
        }
    }

    fn finalize(&self) -> MetricResult {
        match self {
            Self::Plain(acc) => acc.finalize(),
            Self::GeoBounds(acc) => MetricAccumulator::finalize(acc),
            Self::GeoCentroid(acc) => MetricAccumulator::finalize(acc),
            Self::Matrix(acc) => MetricAccumulator::finalize(acc),
        }
    }
}

/// The accumulator of `spec` with the numbers of all `states`.
fn accumulate(spec: &MetricAggSpec, states: Vec<MetricState>) -> QuorixResult<Accumulator> {
    let mut acc = Accumulator::new(spec);
    for state in states {
        match state {
            MetricState::Numbers { count, values } => acc.add_numbers(count, &values),
            _ => None,
        }
        .ok_or_else(|| damaged("the state of a metric belongs to another metric"))?;
    }
    Ok(acc)
}
