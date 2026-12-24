//! Order of the buckets of `histogram` and `date_histogram`: by key, by count, or by a value of a
//! sub-aggregation that a path names (`sales`, `price_stats.max`, `only_paid>sales`).

use std::cmp::Ordering;
use std::collections::BTreeMap;

use quorix_common::{CausedBy, QuorixError, QuorixResult};

use crate::ast::{
    AggKind, AggResult, AggTree, DateHistogramBucket, HistogramBucket, MetricAggSpec, MetricResult,
    PercentilesResult, TermsOrderCriterion, TermsOrderDir, TermsOrderKey,
};
use crate::pipeline::single_bucket_of;

/// How far a requested percentile may be from the one of the aggregation.
const PERCENTILE_TOLERANCE: f64 = 0.001;

const NOT_SORTABLE: &str = "Buckets can only be sorted on a sub-aggregator path that is built out of zero or more single-bucket aggregations within the path and a final single-bucket or a metrics aggregation at the path end.";

/// What the order reads of a bucket.
pub(crate) trait OrderedBucket {
    fn compare_key(&self, other: &Self) -> Ordering;
    fn doc_count(&self) -> u64;
    fn sub_aggs(&self) -> &BTreeMap<String, AggResult>;
}

impl OrderedBucket for HistogramBucket {
    fn compare_key(&self, other: &Self) -> Ordering {
        self.key.total_cmp(&other.key)
    }

    fn doc_count(&self) -> u64 {
        self.doc_count
    }

    fn sub_aggs(&self) -> &BTreeMap<String, AggResult> {
        &self.sub_aggs
    }
}

impl OrderedBucket for DateHistogramBucket {
    fn compare_key(&self, other: &Self) -> Ordering {
        self.key.cmp(&other.key)
    }

    fn doc_count(&self) -> u64 {
        self.doc_count
    }

    fn sub_aggs(&self) -> &BTreeMap<String, AggResult> {
        &self.sub_aggs
    }
}

/// The order of a request with its paths resolved. Buckets that are equal in it stay in the order
/// of their keys.
pub(crate) struct BucketOrder {
    criteria: Vec<(Criterion, TermsOrderDir)>,
}

enum Criterion {
    Count,
    Key,
    Value(OrderPath),
}

impl BucketOrder {
    /// Resolves the paths of `order` against the sub-aggregations of the histogram. Pipeline
    /// aggregations run later and must not be in `sub_aggs`.
    pub(crate) fn new(order: &[TermsOrderCriterion], sub_aggs: &AggTree) -> QuorixResult<Self> {
        let criteria = order
            .iter()
            .map(|criterion| {
                let by = match &criterion.key {
                    TermsOrderKey::Count => Criterion::Count,
                    TermsOrderKey::Key => Criterion::Key,
                    TermsOrderKey::SubAgg(path) => {
                        Criterion::Value(OrderPath::resolve(path, sub_aggs)?)
                    }
                };
                Ok((by, criterion.dir))
            })
            .collect::<QuorixResult<_>>()?;
        Ok(Self { criteria })
    }

    pub(crate) fn sort<B: OrderedBucket>(&self, buckets: &mut Vec<B>) {
        let mut rows: Vec<(Vec<f64>, B)> = std::mem::take(buckets)
            .into_iter()
            .map(|bucket| (self.values(&bucket), bucket))
            .collect();
        rows.sort_by(|a, b| self.compare(a, b));
        buckets.extend(rows.into_iter().map(|(_, bucket)| bucket));
    }

    /// The values of the paths, in the order of the criteria.
    fn values<B: OrderedBucket>(&self, bucket: &B) -> Vec<f64> {
        self.criteria
            .iter()
            .filter_map(|(by, _)| match by {
                Criterion::Value(path) => Some(path.value(bucket.sub_aggs())),
                Criterion::Count | Criterion::Key => None,
            })
            .collect()
    }

    fn compare<B: OrderedBucket>(&self, a: &(Vec<f64>, B), b: &(Vec<f64>, B)) -> Ordering {
        let mut values = a.0.iter().zip(&b.0);
        for (by, dir) in &self.criteria {
            let ord = match by {
                Criterion::Count => directed(a.1.doc_count().cmp(&b.1.doc_count()), *dir),
                Criterion::Key => directed(a.1.compare_key(&b.1), *dir),
                Criterion::Value(_) => values
                    .next()
                    .map_or(Ordering::Equal, |(x, y)| compare_nan_last(*x, *y, *dir)),
            };
            if ord != Ordering::Equal {
                return ord;
            }
        }
        a.1.compare_key(&b.1)
    }
}

fn directed(ord: Ordering, dir: TermsOrderDir) -> Ordering {
    match dir {
        TermsOrderDir::Asc => ord,
        TermsOrderDir::Desc => ord.reverse(),
    }
}

/// A value that is not a number comes last in both directions.
fn compare_nan_last(a: f64, b: f64, dir: TermsOrderDir) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => directed(a.total_cmp(&b), dir),
        (a_nan, b_nan) => a_nan.cmp(&b_nan),
    }
}

/// One step of a path: `name`, `name.key` or `name[key]`. Only the last step can use the dot.
struct Step<'a> {
    text: &'a str,
    name: &'a str,
    key: Option<&'a str>,
}

/// A path that leads to one number of a bucket.
struct OrderPath {
    /// Single-bucket aggregations on the way.
    parents: Vec<String>,
    /// The aggregation that has the value.
    name: String,
    value: PathValue,
}

enum PathValue {
    DocCount,
    /// The value of a single-value metric, and what it is without documents.
    Single {
        empty: f64,
    },
    /// One value of a multi-value metric.
    Named(String),
}

impl OrderPath {
    fn resolve(path: &str, sub_aggs: &AggTree) -> QuorixResult<Self> {
        let steps = parse_steps(path)?;
        Self::locate(&steps, sub_aggs).map_err(|why| {
            let shown: Vec<&str> = steps.iter().map(|step| step.text).collect();
            QuorixError::Typed {
                status: 500,
                error_type: "aggregation_execution_exception".to_owned(),
                reason: format!(
                    "Invalid aggregation order path [{}]. {why}",
                    shown.join(">")
                ),
                caused_by: Some(Box::new(CausedBy::new("illegal_argument_exception", why))),
            }
        })
    }

    fn locate(steps: &[Step<'_>], sub_aggs: &AggTree) -> Result<Self, String> {
        let mut tree = sub_aggs;
        let mut parents = Vec::new();
        let mut steps = steps.iter().peekable();
        while let Some(step) = steps.next() {
            let Some(spec) = tree.get(step.name) else {
                return Err(format!(
                    "The provided aggregation [{}] either does not exist, or is a pipeline aggregation and cannot be used to sort the buckets.",
                    step.text
                ));
            };
            if steps.peek().is_none() {
                return Ok(Self {
                    parents,
                    name: step.name.to_owned(),
                    value: PathValue::of(&spec.kind, step)?,
                });
            }
            if step.key.is_some() {
                return Err(format!(
                    "Key only allowed on last aggregation path element but got [{}]",
                    step.text
                ));
            }
            if !is_single_bucket(&spec.kind) {
                return Err(format!(
                    "{NOT_SORTABLE} [{}] is not single-bucket.",
                    step.name
                ));
            }
            parents.push(step.name.to_owned());
            tree = &spec.sub_aggs;
        }
        Err("Invalid path []".to_owned())
    }

    /// The value for a bucket with these results; not a number when there is none.
    fn value(&self, results: &BTreeMap<String, AggResult>) -> f64 {
        let mut results = results;
        for parent in &self.parents {
            let Some((_, below)) = results.get(parent).and_then(single_bucket_of) else {
                return f64::NAN;
            };
            results = below;
        }
        let Some(result) = results.get(&self.name) else {
            return f64::NAN;
        };
        match (&self.value, result) {
            (PathValue::DocCount, result) => {
                single_bucket_of(result).map_or(f64::NAN, |(count, _)| count as f64)
            }
            (PathValue::Single { empty }, AggResult::Metric(metric)) => match metric {
                MetricResult::Single { value, .. } => value.unwrap_or(*empty),
                MetricResult::ValueCount { value } | MetricResult::Cardinality { value } => {
                    *value as f64
                }
                _ => f64::NAN,
            },
            (PathValue::Named(key), AggResult::Metric(metric)) => named_value(metric, key),
            _ => f64::NAN,
        }
    }
}

impl PathValue {
    fn of(kind: &AggKind, step: &Step<'_>) -> Result<Self, String> {
        let name = step.name;
        if is_single_bucket(kind) {
            return match step.key {
                None | Some("doc_count") => Ok(Self::DocCount),
                Some(_) => Err(format!(
                    "Ordering on a single-bucket aggregation can only be done on its doc_count. Either drop the key (a la \"{name}\") or change it to \"doc_count\" (a la \"{name}.doc_count\") or \"key\"."
                )),
            };
        }
        let AggKind::Metric(metric) = kind else {
            return Err(NOT_SORTABLE.to_owned());
        };
        let empty = match metric {
            MetricAggSpec::Min(_) => f64::INFINITY,
            MetricAggSpec::Max(_) => f64::NEG_INFINITY,
            MetricAggSpec::Avg(_)
            | MetricAggSpec::Sum(_)
            | MetricAggSpec::ValueCount(_)
            | MetricAggSpec::WeightedAvg(_)
            | MetricAggSpec::Cardinality(_)
            | MetricAggSpec::MedianAbsoluteDeviation(_) => f64::NAN,
            MetricAggSpec::Stats(_)
            | MetricAggSpec::ExtendedStats(_)
            | MetricAggSpec::Percentiles(_)
            | MetricAggSpec::PercentileRanks(_) => return Self::named(metric, step),
            MetricAggSpec::TopHits(_)
            | MetricAggSpec::TopMetrics(_)
            | MetricAggSpec::GeoBounds(_)
            | MetricAggSpec::GeoCentroid(_)
            | MetricAggSpec::MatrixStats(_)
            | MetricAggSpec::VariableWidthHistogram(_) => return Err(NOT_SORTABLE.to_owned()),
        };
        match step.key {
            None | Some("value") => Ok(Self::Single { empty }),
            Some(_) => Err(format!(
                "Ordering on a single-value metrics aggregation can only be done on its value. Either drop the key (a la \"{name}\") or change it to \"value\" (a la \"{name}.value\")"
            )),
        }
    }

    fn named(metric: &MetricAggSpec, step: &Step<'_>) -> Result<Self, String> {
        let Some(key) = step.key else {
            return Err(
                "When ordering on a multi-value metrics aggregation a metric name must be specified."
                    .to_owned(),
            );
        };
        let percents = match metric {
            MetricAggSpec::Percentiles(spec) => Some(&spec.percents),
            MetricAggSpec::PercentileRanks(spec) => Some(&spec.values),
            _ => None,
        };
        let known = match (percents, metric) {
            (Some(percents), _) => {
                let wanted: f64 = key
                    .parse()
                    .map_err(|_| format!("For input string: \"{key}\""))?;
                percents
                    .iter()
                    .any(|p| (p - wanted).abs() <= PERCENTILE_TOLERANCE)
            }
            (None, MetricAggSpec::Stats(_)) => STATS.contains(&key),
            (None, _) => STATS.contains(&key) || EXTENDED_STATS.contains(&key),
        };
        if known {
            Ok(Self::Named(key.to_owned()))
        } else {
            Err(format!(
                "Unknown metric name [{key}] on multi-value metrics aggregation [{}]",
                step.name
            ))
        }
    }
}

const STATS: [&str; 5] = ["count", "sum", "min", "max", "avg"];
const EXTENDED_STATS: [&str; 13] = [
    "sum_of_squares",
    "variance",
    "variance_population",
    "variance_sampling",
    "std_deviation",
    "std_deviation_population",
    "std_deviation_sampling",
    "std_upper",
    "std_lower",
    "std_upper_population",
    "std_lower_population",
    "std_upper_sampling",
    "std_lower_sampling",
];

fn named_value(metric: &MetricResult, key: &str) -> f64 {
    let stats = |count: u64, sum: f64, min: Option<f64>, max: Option<f64>, avg: Option<f64>| {
        Some(match key {
            "count" => count as f64,
            "sum" => sum,
            "min" => min.unwrap_or(f64::INFINITY),
            "max" => max.unwrap_or(f64::NEG_INFINITY),
            "avg" => avg.unwrap_or(f64::NAN),
            _ => return None,
        })
    };
    let value = match metric {
        MetricResult::Stats {
            count,
            min,
            max,
            avg,
            sum,
            ..
        } => stats(*count, *sum, *min, *max, *avg),
        MetricResult::ExtendedStats(ext) => {
            let bounds = &ext.std_deviation_bounds;
            stats(ext.count, ext.sum, ext.min, ext.max, ext.avg).or(match key {
                "sum_of_squares" => Some(ext.sum_of_squares.unwrap_or(0.0)),
                "variance" => ext.variance,
                "variance_population" => ext.variance_population,
                "variance_sampling" => ext.variance_sampling,
                "std_deviation" => ext.std_deviation,
                "std_deviation_population" => ext.std_deviation_population,
                "std_deviation_sampling" => ext.std_deviation_sampling,
                "std_upper" => bounds.upper,
                "std_lower" => bounds.lower,
                "std_upper_population" => bounds.upper_population,
                "std_lower_population" => bounds.lower_population,
                "std_upper_sampling" => bounds.upper_sampling,
                "std_lower_sampling" => bounds.lower_sampling,
                _ => None,
            })
        }
        MetricResult::Percentiles(percentiles) => key.parse::<f64>().ok().and_then(|wanted| {
            let near = |p: f64| (p - wanted).abs() <= PERCENTILE_TOLERANCE;
            match percentiles {
                PercentilesResult::Keyed { values, .. } => values
                    .iter()
                    .find(|(p, _)| p.parse().is_ok_and(near))
                    .and_then(|(_, value)| *value),
                PercentilesResult::Unkeyed { values } => values
                    .iter()
                    .find(|entry| near(entry.key))
                    .and_then(|entry| entry.value),
            }
        }),
        _ => None,
    };
    value.unwrap_or(f64::NAN)
}

const fn is_single_bucket(kind: &AggKind) -> bool {
    matches!(
        kind,
        AggKind::Filter(_)
            | AggKind::Missing(_)
            | AggKind::Global(_)
            | AggKind::Sampler(_)
            | AggKind::DiversifiedSampler(_)
            | AggKind::Nested(_)
            | AggKind::ReverseNested(_)
            | AggKind::Children(_)
            | AggKind::Parent(_)
    )
}

/// Checks the syntax of an order path; the error is the reason to report.
pub(crate) fn check_path(path: &str) -> Result<(), String> {
    parse_steps_raw(path).map(|_| ())
}

fn parse_steps(path: &str) -> QuorixResult<Vec<Step<'_>>> {
    parse_steps_raw(path).map_err(|reason| QuorixError::Typed {
        status: 400,
        error_type: "aggregation_execution_exception".to_owned(),
        reason,
        caused_by: None,
    })
}

fn parse_steps_raw(path: &str) -> Result<Vec<Step<'_>>, String> {
    let texts: Vec<&str> = path
        .split('>')
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect();
    let last = texts.len().saturating_sub(1);
    texts
        .iter()
        .enumerate()
        .map(|(position, text)| {
            parse_step(text, position == last)
                .ok_or_else(|| format!("Invalid path element [{text}] in path [{path}]"))
        })
        .collect()
}

fn parse_step(text: &str, last: bool) -> Option<Step<'_>> {
    let (name, key) = if let Some((name, rest)) = text.rsplit_once('[') {
        (name, Some(rest.strip_suffix(']')?))
    } else if let Some((name, key)) = text.rsplit_once('.').filter(|_| last) {
        (name, Some(key))
    } else {
        (text, None)
    };
    (!name.is_empty() && key != Some("")).then_some(Step { text, name, key })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(text: &str, last: bool) -> Option<(&str, Option<&str>)> {
        parse_step(text, last).map(|step| (step.name, step.key))
    }

    #[test]
    fn a_step_names_an_aggregation_and_maybe_a_value() {
        assert_eq!(step("s", true), Some(("s", None)));
        assert_eq!(step("s.max", true), Some(("s", Some("max"))));
        assert_eq!(step("p[99.9]", true), Some(("p", Some("99.9"))));
        assert_eq!(step("a.b.max", true), Some(("a.b", Some("max"))));
        assert_eq!(step("a.b", false), Some(("a.b", None)));
        for broken in [".max", "s.", "[1]", "s[]", "s[1"] {
            assert_eq!(step(broken, true), None, "{broken}");
        }
    }

    #[test]
    fn what_is_not_a_number_comes_last_in_both_directions() {
        for dir in [TermsOrderDir::Asc, TermsOrderDir::Desc] {
            assert_eq!(compare_nan_last(f64::NAN, 1.0, dir), Ordering::Greater);
            assert_eq!(compare_nan_last(1.0, f64::NAN, dir), Ordering::Less);
            assert_eq!(compare_nan_last(f64::NAN, f64::NAN, dir), Ordering::Equal);
        }
        let empty_max = f64::NEG_INFINITY;
        assert_eq!(
            compare_nan_last(empty_max, 1.0, TermsOrderDir::Asc),
            Ordering::Less
        );
        assert_eq!(
            compare_nan_last(empty_max, 1.0, TermsOrderDir::Desc),
            Ordering::Greater
        );
    }
}
