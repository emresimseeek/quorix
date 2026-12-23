//! Tells `slice` queries how many shards the index they run on has, so that a slice holds the
//! documents that OpenSearch puts into it.

use quorix_query::Query;

use crate::engine::SingleNodeEngine;

/// Routing shard count OpenSearch derives when `index.number_of_routing_shards` is not set.
fn default_routing_shards(num_shards: u32) -> u32 {
    let log2_shards = 32 - (num_shards.saturating_sub(1)).leading_zeros();
    let splits = 10_u32.saturating_sub(log2_shards).max(1);
    num_shards.saturating_mul(1_u32 << splits.min(20))
}

impl SingleNodeEngine {
    /// Sets the shard layout of `index` on every `slice` of `query`.
    pub(crate) fn apply_slice_shards(&self, index: &str, query: &mut Query) {
        let Ok(meta) = self.index_metadata_from_state(index) else {
            return;
        };
        let num_shards = meta.settings.number_of_shards;
        if num_shards <= 1 {
            return;
        }
        let routing_shards = crate::index_settings::setting(
            &meta.settings.extra,
            "number_of_routing_shards",
        )
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or_else(|| default_routing_shards(num_shards));
        let _ = crate::search_limits::visit_mut(query, &mut |q| {
            if let Query::Slice(slice) = q {
                slice.shards = Some((num_shards, routing_shards));
            }
            Ok(())
        });
    }
}

#[cfg(test)]
mod tests {
    use super::default_routing_shards;

    #[test]
    fn routing_shards_follow_opensearch_defaults() {
        assert_eq!(default_routing_shards(5), 640);
        assert_eq!(default_routing_shards(2), 1024);
        assert_eq!(default_routing_shards(1024), 2048);
    }
}
