//! Failures of a query that OpenSearch finds only when a shard builds the query: the request is
//! accepted, then every shard fails with `query_shard_exception`.

use quorix_common::QuorixError;

/// Whether `err`, raised while the search body was parsed, is one OpenSearch raises on the shards.
pub(crate) fn raised_on_shards(err: &QuorixError) -> bool {
    match err {
        QuorixError::IllegalArgument { reason } => {
            let is_geo_box_range = (reason.starts_with("top latitude is invalid: ")
                || reason.starts_with("bottom latitude is invalid: ")
                || reason.starts_with("left longitude is invalid: ")
                || reason.starts_with("right longitude is invalid: "))
                && !reason.ends_with(": NaN");
            reason.starts_with("Failed to parse rewrite_method [")
                || reason == "couldn't validate latitude/ longitude values"
                || is_geo_box_range
                || ((reason.starts_with("illegal latitude value [")
                    || reason.starts_with("illegal longitude value ["))
                    && reason.ends_with(" for [geo_polygon]"))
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
    QuorixError::query_creation_failed(err)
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
            reason: "illegal latitude value [91.0] for [geo_polygon]".to_owned(),
        }));
        assert!(raised_on_shards(&QuorixError::ParseException {
            reason: "illegal longitude value [181.0] for [GeoDistanceSort] for field [g]."
                .to_owned(),
            caused_by: None,
        }));
    }
}
