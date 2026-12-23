//! The `stored_fields` search option: the values of stored fields are added to `fields` of each
//! hit, read from the document the way a stored field holds them.

#![deny(unsafe_code)]

use quorix_common::QuorixResult;
use quorix_search::FieldValue;
use serde_json::Value;

use crate::engine::{EngineSearchResult, SearchScope};

/// Whether `names` ask for stored fields of the documents.
pub(crate) fn wants_values(names: Option<&[String]>) -> bool {
    names.is_some_and(|names| {
        names
            .iter()
            .any(|n| !matches!(n.as_str(), "_none_" | "_source" | "_id" | "_routing"))
    })
}

/// Adds the stored fields among `names` to the `fields` of every hit.
pub(crate) fn populate(
    scope: &SearchScope,
    names: &[String],
    result: &mut EngineSearchResult,
) -> QuorixResult<()> {
    for hit in &mut result.response.hits {
        let Some(&index) = scope.snapshot.owners.get(hit.segment_index) else {
            continue;
        };
        let Some(shard) = scope.snapshot.shards.get(index) else {
            continue;
        };
        let mapping = shard.mapping_snapshot.load();
        let Some(source) = hit
            .full_source
            .as_deref()
            .or(hit.source.as_deref())
            .and_then(|bytes| serde_json::from_slice::<Value>(bytes).ok())
        else {
            continue;
        };
        for name in names {
            let stored = mapping
                .get_field_path(name)
                .is_some_and(|field| field.stored || field.store == Some(true));
            if !stored {
                continue;
            }
            let Some(found) = name
                .split('.')
                .try_fold(&source, |node, part| node.get(part))
            else {
                continue;
            };
            let values: Vec<FieldValue> = match found {
                Value::Null => continue,
                Value::Array(items) => items
                    .iter()
                    .filter_map(crate::fetch_fields::plain)
                    .collect(),
                other => crate::fetch_fields::plain(other).into_iter().collect(),
            };
            if !values.is_empty() {
                hit.fields.insert(name.clone(), values);
            }
        }
    }
    Ok(())
}
