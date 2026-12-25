//! Failures of a query that OpenSearch finds only when a shard builds the query: the request is
//! accepted, then every shard fails with `query_shard_exception`.

use quorix_common::QuorixError;

fn is_geo_distance_validation(reason: &str) -> bool {
    reason == "couldn't validate latitude/ longitude values"
        || (reason.starts_with("Validation Failed: ") && reason.contains("[geo_distance]"))
}

fn is_geo_box_range(reason: &str) -> bool {
    (reason.starts_with("top latitude is invalid: ")
        || reason.starts_with("bottom latitude is invalid: ")
        || reason.starts_with("left longitude is invalid: ")
        || reason.starts_with("right longitude is invalid: "))
        && !reason.ends_with(": NaN")
}

fn is_geo_polygon_coord(reason: &str) -> bool {
    (reason.starts_with("illegal latitude value [")
        || reason.starts_with("illegal longitude value ["))
        && reason.ends_with(" for [geo_polygon]")
}

fn query_validation_err(reason: String) -> QuorixError {
    QuorixError::Typed {
        status: 400,
        error_type: "query_validation_exception".to_owned(),
        reason,
        caused_by: None,
    }
}

/// Whether `err`, raised while the search body was parsed, is one OpenSearch raises on the shards.
pub(crate) fn raised_on_shards(err: &QuorixError) -> bool {
    match err {
        QuorixError::IllegalArgument { reason } => {
            reason.starts_with("Failed to parse rewrite_method [")
                || is_geo_distance_validation(reason)
                || is_geo_box_range(reason)
                || is_geo_polygon_coord(reason)
        }
        QuorixError::ParseException { reason, .. } => {
            (reason.starts_with("illegal latitude value [")
                || reason.starts_with("illegal longitude value ["))
                && reason.contains(" for [GeoDistanceSort] for field [")
        }
        _ => false,
    }
}

/// The failure the shards report for a parse failure that [`raised_on_shards`] accepts.
pub(crate) fn shard_failure(err: QuorixError) -> QuorixError {
    match &err {
        // OpenSearch throws `QueryShardException` directly for geo validation errors (no
        // `failed to create query:` prefix), and `ParseException` directly for invalid
        // `_geo_distance` sort coordinates.
        QuorixError::IllegalArgument { reason } if is_geo_polygon_coord(reason) => {
            QuorixError::QueryShard {
                reason: reason.clone(),
                cause: None,
            }
        }
        QuorixError::IllegalArgument { reason }
            if is_geo_box_range(reason) || is_geo_distance_validation(reason) =>
        {
            let detail = if is_geo_box_range(reason) {
                format!("Validation Failed: 1: [geo_bounding_box] {reason};")
            } else {
                reason.clone()
            };
            QuorixError::QueryShard {
                reason: "couldn't validate latitude/ longitude values".to_owned(),
                cause: Some(Box::new(query_validation_err(detail))),
            }
        }
        QuorixError::ParseException { reason, .. }
            if (reason.starts_with("illegal latitude value [")
                || reason.starts_with("illegal longitude value ["))
                && reason.contains(" for [GeoDistanceSort] for field [") =>
        {
            err
        }
        _ => QuorixError::query_creation_failed(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_rewrite_method_failure_waits_for_the_shards() {
        let rewrite = QuorixError::IllegalArgument {
            reason: "Failed to parse rewrite_method [bogus]".to_owned(),
        };
        assert!(raised_on_shards(&rewrite));
        assert!(!raised_on_shards(&QuorixError::IllegalArgument {
            reason: "other".to_owned()
        }));
        let failure = shard_failure(rewrite);
        assert!(matches!(failure, QuorixError::QueryShard { .. }));
        assert!(raised_on_shards(&QuorixError::IllegalArgument {
            reason: "top latitude is invalid: 95.0".to_owned(),
        }));
        assert!(!raised_on_shards(&QuorixError::IllegalArgument {
            reason: "right longitude is invalid: NaN".to_owned(),
        }));
        assert!(raised_on_shards(&QuorixError::IllegalArgument {
            reason: "couldn't validate latitude/ longitude values".to_owned(),
        }));
        assert!(raised_on_shards(&QuorixError::IllegalArgument {
            reason: "Validation Failed: 1: [geo_distance] center point latitude is invalid: 91.0;"
                .to_owned(),
        }));
        assert!(raised_on_shards(&QuorixError::IllegalArgument {
            reason: "illegal latitude value [91.0] for [geo_polygon]".to_owned(),
        }));
        assert!(raised_on_shards(&QuorixError::ParseException {
            reason: "illegal longitude value [181.0] for [GeoDistanceSort] for field [g]."
                .to_owned(),
            caused_by: None,
        }));
        let bbox = shard_failure(QuorixError::IllegalArgument {
            reason: "top latitude is invalid: 95.0".to_owned(),
        });
        assert_eq!(
            bbox.formatted_reason(),
            "couldn't validate latitude/ longitude values"
        );
        let bbox_env = bbox.to_envelope().error;
        assert_eq!(
            bbox_env
                .caused_by
                .as_deref()
                .map(|c| (c.error_type.as_str(), c.reason.as_str())),
            Some((
                "query_validation_exception",
                "Validation Failed: 1: [geo_bounding_box] top latitude is invalid: 95.0;"
            ))
        );
        let poly = shard_failure(QuorixError::IllegalArgument {
            reason: "illegal latitude value [91.0] for [geo_polygon]".to_owned(),
        });
        assert!(poly.to_envelope().error.caused_by.is_none());
        let sort = shard_failure(QuorixError::ParseException {
            reason: "illegal longitude value [181.0] for [GeoDistanceSort] for field [g]."
                .to_owned(),
            caused_by: None,
        });
        assert_eq!(sort.error_type(), "parse_exception");
    }
}
