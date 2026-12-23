//! The date `format` and the interval of bucket aggregations. OpenSearch builds the formatter when a shard builds
//! the aggregation, so a format it refuses fails the shards and not the parsing of the request.

use quorix_common::{QuorixError, QuorixResult};

use crate::ast::{AggKind, AggTree, CompositeSourceSpec};

/// Fails with the reason OpenSearch gives when a date format of `tree` cannot be built.
///
/// # Errors
/// `illegal_argument_exception` for the first format that is no name and no valid pattern.
pub fn check_date_formats(tree: &AggTree) -> QuorixResult<()> {
    for spec in tree.aggs.values() {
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
}
