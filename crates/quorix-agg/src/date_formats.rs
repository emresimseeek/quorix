//! The date `format` and the interval of bucket aggregations. OpenSearch builds the formatter when a shard builds
//! the aggregation, so a format it refuses fails the shards and not the parsing of the request.

use quorix_common::{QuorixError, QuorixResult};

use crate::ast::{AggKind, AggTree, CompositeSourceSpec, MetricAggSpec};

/// Fails with the reason OpenSearch gives when a date format of `tree` cannot be built.
///
/// # Errors
/// `illegal_argument_exception` for the first format that is no name and no valid pattern.
pub fn check_date_formats(tree: &AggTree) -> QuorixResult<()> {
    for (name, spec) in &tree.aggs {
        let no_ranges = match &spec.kind {
            AggKind::Range(s) => s.ranges.is_empty(),
            AggKind::DateRange(s) => s.ranges.is_empty(),
            AggKind::IpRange(s) => s.ranges.is_empty(),
            _ => false,
        };
        if no_ranges {
            return Err(QuorixError::IllegalArgument {
                reason: format!("No [ranges] specified for the [{name}] aggregation"),
            });
        }
        let format = match &spec.kind {
            AggKind::DateHistogram(s) => {
                if s.fixed_interval.is_none() && s.calendar_interval.is_none() {
                    return Err(QuorixError::IllegalArgument {
                        reason: "Invalid interval specified, must be non-null and non-empty"
                            .to_owned(),
                    });
                }
                s.format.as_deref()
            }
            AggKind::AutoDateHistogram(s) => s.format.as_deref(),
            AggKind::DateRange(s) => s.format.as_deref(),
            AggKind::Composite(s) => {
                for source in &s.sources {
                    if let CompositeSourceSpec::DateHistogram(dh) = &source.spec {
                        check(dh.format.as_deref())?;
                    }
                }
                None
            }
            _ => None,
        };
        check(format)?;
        check_date_formats(&spec.sub_aggs)?;
    }
    Ok(())
}

/// The `(field, format)` pairs of the aggregations that print their values with a `format` the
/// field type decides on: a date pattern for date fields, a number pattern for the others.
#[must_use]
pub fn value_formats(tree: &AggTree) -> Vec<(String, String)> {
    let mut out = Vec::new();
    collect_value_formats(tree, &mut out);
    out
}

fn collect_value_formats(tree: &AggTree, out: &mut Vec<(String, String)>) {
    for spec in tree.aggs.values() {
        let own = spec
            .value_sources
            .iter()
            .find(|v| v.slot == 0)
            .and_then(|v| v.format.clone());
        match &spec.kind {
            AggKind::Terms(s) => {
                if let Some(format) = own {
                    out.push((s.field.clone(), format));
                }
            }
            AggKind::Histogram(s) => {
                if let Some(format) = own {
                    out.push((s.field.clone(), format));
                }
            }
            AggKind::Metric(metric) => {
                let (field, format) = match metric {
                    MetricAggSpec::Avg(s)
                    | MetricAggSpec::Sum(s)
                    | MetricAggSpec::Min(s)
                    | MetricAggSpec::Max(s)
                    | MetricAggSpec::ValueCount(s)
                    | MetricAggSpec::Stats(s) => (&s.field, s.format.clone()),
                    MetricAggSpec::ExtendedStats(s) => {
                        (&s.field_spec.field, s.field_spec.format.clone())
                    }
                    MetricAggSpec::MedianAbsoluteDeviation(s) => (&s.field, s.format.clone()),
                    MetricAggSpec::Percentiles(s) => (&s.field, own),
                    MetricAggSpec::WeightedAvg(s) => (&s.value.field, s.format.clone()),
                    MetricAggSpec::PercentileRanks(s) => (&s.field, own),
                    _ => (&String::new(), None),
                };
                if let Some(format) = format {
                    out.push((field.clone(), format));
                }
            }
            _ => {}
        }
        collect_value_formats(&spec.sub_aggs, out);
    }
}

fn check(format: Option<&str>) -> QuorixResult<()> {
    match format {
        Some(format) => quorix_index::mapping::date_format_check::validate_date_format(format)
            .map_err(|reason| QuorixError::IllegalArgument { reason }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::check_date_formats;
    use crate::parser::parse_aggs;

    #[test]
    fn a_refused_format_parses_and_fails_when_the_formats_are_checked() {
        let tree = parse_aggs(
            r#"{"h":{"date_histogram":{"field":"d","calendar_interval":"year","format":"foo"}}}"#,
        )
        .expect("the request reads");
        let reason = check_date_formats(&tree).expect_err("the format is refused");
        assert_eq!(
            reason.formatted_reason(),
            "Invalid format: [foo]: Unknown pattern letter: f"
        );
    }

    #[test]
    fn formats_below_other_aggregations_are_checked_and_good_ones_pass() {
        let good = parse_aggs(
            r#"{"a":{"filter":{"match_all":{}},"aggs":{"h":{"date_range":{"field":"d","format":"8yyyy","ranges":[{"from":"2021"}]}}}}}"#,
        )
        .expect("the request reads");
        assert!(check_date_formats(&good).is_ok());
        let bad = parse_aggs(
            r#"{"a":{"filter":{"match_all":{}},"aggs":{"h":{"date_range":{"field":"d","format":"","ranges":[{"from":"2021"}]}}}}}"#,
        )
        .expect("the request reads");
        assert!(check_date_formats(&bad).is_err());
    }

    #[test]
    fn empty_ranges_fail_and_value_formats_are_collected() {
        let empty = parse_aggs(r#"{"r":{"date_range":{"field":"d","ranges":[]}}}"#)
            .expect("the request reads");
        let reason = check_date_formats(&empty).expect_err("no ranges");
        assert_eq!(
            reason.formatted_reason(),
            "No [ranges] specified for the [r] aggregation"
        );
        let tree = parse_aggs(r#"{"a":{"min":{"field":"d","format":"yyyy"}}}"#)
            .expect("the request reads");
        assert_eq!(
            super::value_formats(&tree),
            vec![("d".to_owned(), "yyyy".to_owned())]
        );
        for kind in ["percentiles", "median_absolute_deviation"] {
            let tree = parse_aggs(&format!(
                r#"{{"a":{{"{kind}":{{"field":"d","format":"yyyy"}}}}}}"#
            ))
            .expect("the request reads");
            assert_eq!(super::value_formats(&tree).len(), 1, "{kind}");
        }
    }
}
