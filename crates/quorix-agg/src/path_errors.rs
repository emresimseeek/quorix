//! The error texts OpenSearch gives when a `buckets_path` of a sibling pipeline does not end at
//! one number.

use std::collections::BTreeMap;

use quorix_common::QuorixError;

use crate::ast::{AggResult, BucketKey, MetricResult};
use crate::pipeline::{BucketsPathSegment, const_bucket_views_of};

const PREFIX: &str = "buckets_path must reference either a number value or a single value numeric metric aggregation";

pub(crate) fn class_error(class: &str, at: &str) -> QuorixError {
    QuorixError::AggregationExecution {
        reason: format!("{PREFIX}, got: [{class}] at aggregation [{at}]"),
    }
}

/// Class that OpenSearch names for the result of a bucket aggregation.
fn class_name(result: &AggResult) -> &'static str {
    match result {
        AggResult::Terms(terms) => match terms.buckets.first().map(|b| &b.key) {
            Some(BucketKey::Float(_)) => "DoubleTerms",
            Some(BucketKey::Unsigned(_)) => "UnsignedLongTerms",
            Some(BucketKey::Integer(_) | BucketKey::Bool(_)) => "LongTerms",
            _ => "StringTerms",
        },
        AggResult::RareTerms(rare) => match rare.buckets.first().map(|b| &b.key) {
            Some(BucketKey::String(_)) | None => "StringRareTerms",
            Some(_) => "LongRareTerms",
        },
        AggResult::SignificantTerms(sig) => match sig.buckets.first().map(|b| &b.key) {
            Some(BucketKey::String(_)) | None => "SignificantStringTerms",
            Some(_) => "SignificantLongTerms",
        },
        AggResult::MultiTerms(_) => "InternalMultiTerms",
        AggResult::Histogram(_) => "InternalHistogram",
        AggResult::DateHistogram(_) => "InternalDateHistogram",
        AggResult::AutoDateHistogram(_) => "InternalAutoDateHistogram",
        AggResult::Range(_) => "InternalRange",
        AggResult::DateRange(_) => "InternalDateRange",
        AggResult::IpRange(_) => "InternalBinaryRange",
        AggResult::Composite(_) => "InternalComposite",
        AggResult::Filters(_) => "InternalFilters",
        AggResult::AdjacencyMatrix(_) => "InternalAdjacencyMatrix",
        AggResult::GeoDistance(_) => "InternalGeoDistance",
        AggResult::GeohashGrid(_) => "InternalGeoHashGrid",
        AggResult::GeotileGrid(_) => "InternalGeoTileGrid",
        AggResult::GeohexGrid(_) => "InternalGeoHexGrid",
        AggResult::Filter(_) => "InternalFilter",
        AggResult::Missing(_) => "InternalMissing",
        AggResult::Global(_) => "InternalGlobal",
        AggResult::Sampler(_) => "InternalSampler",
        AggResult::Nested(_) => "InternalNested",
        AggResult::ReverseNested(_) => "InternalReverseNested",
        _ => "InternalMultiBucketAggregation",
    }
}

fn single_bucket(result: &AggResult) -> bool {
    matches!(
        result,
        AggResult::Filter(_)
            | AggResult::Missing(_)
            | AggResult::Global(_)
            | AggResult::Sampler(_)
            | AggResult::DiversifiedSampler(_)
            | AggResult::Nested(_)
            | AggResult::ReverseNested(_)
            | AggResult::Children(_)
            | AggResult::Parent(_)
    )
}

/// Looks at the first bucket of the first aggregation of a sibling path and says why the path
/// does not end at one number, in the words of OpenSearch.
pub(crate) fn explain_sibling_path(
    results: &BTreeMap<String, AggResult>,
    segments: &[BucketsPathSegment],
) -> Option<QuorixError> {
    let Some(BucketsPathSegment::Agg { name, .. }) = segments.first() else {
        return None;
    };
    let rest = segments.get(1..).filter(|rest| !rest.is_empty())?;
    let views = const_bucket_views_of(results.get(name)?)?;
    let mut aggs = views.into_iter().next()?;
    let Some(BucketsPathSegment::Agg { name: head, .. }) = rest.first() else {
        return None;
    };
    for (position, segment) in rest.iter().enumerate() {
        let BucketsPathSegment::Agg {
            name: step,
            sub_path,
        } = segment
        else {
            return None;
        };
        let last = position + 1 == rest.len();
        let result = aggs.get(step)?;
        if let AggResult::Metric(metric) = result {
            let many = matches!(
                metric,
                MetricResult::Stats { .. }
                    | MetricResult::ExtendedStats(_)
                    | MetricResult::Percentiles(_)
            );
            if last && sub_path.is_empty() && many {
                return Some(QuorixError::AggregationExecution {
                    reason: format!(
                        "{PREFIX}, but [{step}] contains multiple values. Please specify which to use."
                    ),
                });
            }
            return None;
        }
        if single_bucket(result) && !last {
            aggs = const_bucket_views_of(result)?.into_iter().next()?;
            continue;
        }
        if single_bucket(result) || const_bucket_views_of(result).is_some() {
            return Some(if last {
                class_error(class_name(result), head)
            } else {
                class_error("Object[]", head)
            });
        }
        return None;
    }
    None
}
