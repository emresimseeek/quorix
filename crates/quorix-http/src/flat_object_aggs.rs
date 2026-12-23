//! Aggregations that cannot read a path below a `flat_object`: its leaves are keywords.

use quorix_agg::{AggKind, AggTree, MetricAggSpec};
use quorix_common::{IndexMapping, QuorixError, QuorixResult};

/// Fails when an aggregation that needs numbers, dates or points names a path below a
/// `flat_object` of `mapping`.
pub(crate) fn check(mapping: &IndexMapping, aggs: &AggTree) -> QuorixResult<()> {
    for (_, spec) in aggs.iter() {
        let named: Vec<(&str, &'static str)> = match &spec.kind {
            AggKind::Metric(metric) => match metric {
                MetricAggSpec::Avg(s) => vec![(s.field.as_str(), "avg")],
                MetricAggSpec::Sum(s) => vec![(s.field.as_str(), "sum")],
                MetricAggSpec::Min(s) => vec![(s.field.as_str(), "min")],
                MetricAggSpec::Max(s) => vec![(s.field.as_str(), "max")],
                MetricAggSpec::Stats(s) => vec![(s.field.as_str(), "stats")],
                MetricAggSpec::ExtendedStats(s) => {
                    vec![(s.field_spec.field.as_str(), "extended_stats")]
                }
                MetricAggSpec::Percentiles(s) => vec![(s.field.as_str(), "percentiles")],
                MetricAggSpec::PercentileRanks(s) => vec![(s.field.as_str(), "percentile_ranks")],
                MetricAggSpec::GeoBounds(s) => vec![(s.field.as_str(), "geo_bounds")],
                MetricAggSpec::GeoCentroid(s) => vec![(s.field.as_str(), "geo_centroid")],
                _ => Vec::new(),
            },
            AggKind::Histogram(s) => vec![(s.field.as_str(), "histogram")],
            AggKind::DateHistogram(s) => vec![(s.field.as_str(), "date_histogram")],
            AggKind::Range(s) => vec![(s.field.as_str(), "range")],
            AggKind::DateRange(s) => vec![(s.field.as_str(), "date_range")],
            AggKind::GeoDistance(s) => vec![(s.field.as_str(), "geo_distance")],
            AggKind::GeohashGrid(s) => vec![(s.field.as_str(), "geohash_grid")],
            AggKind::GeotileGrid(s) => vec![(s.field.as_str(), "geotile_grid")],
            _ => Vec::new(),
        };
        for (field, name) in named {
            let leaf = mapping.get_field_path(field).is_none()
                && quorix_index::is_flat_object_ancestor(mapping, field).is_some();
            if leaf {
                return Err(QuorixError::IllegalArgument {
                    reason: format!(
                        "Field [{field}] of type [flat_object] is not supported for aggregation [{name}]"
                    ),
                });
            }
        }
        check(mapping, &spec.sub_aggs)?;
    }
    Ok(())
}
