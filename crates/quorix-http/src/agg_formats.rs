//! The `format` of aggregations over date fields. OpenSearch builds the formatter when a shard
//! builds the aggregation, so a format it refuses fails the shards of the indices that map the
//! field as a date.

use quorix_agg::AggTree;
use quorix_common::{FieldType, QuorixError, QuorixResult};

use crate::engine::SingleNodeEngine;

/// Fails with the reason OpenSearch gives for the first `format` of `aggs` that no date formatter
/// can be built from, for a field of `indices` that is a date.
pub(crate) fn check_value_formats(
    engine: &SingleNodeEngine,
    indices: &[String],
    aggs: &AggTree,
) -> QuorixResult<()> {
    let formats = quorix_agg::value_formats(aggs);
    if formats.is_empty() {
        return Ok(());
    }
    for index in indices {
        let Ok(meta) = engine.get_index_metadata(index) else {
            continue;
        };
        for (field, format) in &formats {
            let is_date = meta
                .mapping
                .get_field_path(field)
                .is_some_and(|f| matches!(f.field_type, FieldType::Date | FieldType::DateNanos));
            if is_date {
                quorix_index::mapping::date_format_check::validate_date_format(format)
                    .map_err(|reason| QuorixError::IllegalArgument { reason })?;
            }
        }
    }
    Ok(())
}
