//! Failures of a query that OpenSearch finds only when a shard builds the query: the request is
//! accepted, then every shard fails with `query_shard_exception`.

use quorix_common::QuorixError;

/// Whether `err`, raised while the search body was parsed, is one OpenSearch raises on the shards.
pub(crate) fn raised_on_shards(err: &QuorixError) -> bool {
    matches!(err, QuorixError::IllegalArgument { reason }
        if reason.starts_with("Failed to parse rewrite_method ["))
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
    }
}
