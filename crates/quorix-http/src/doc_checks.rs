//! Checks of the single-document APIs that OpenSearch makes before or around the engine.

use quorix_common::{IndexMetadata, QuorixError};

/// Fields `UpdateRequest` declares in its object parser.
const UPDATE_FIELDS: &[&str] = &[
    "script",
    "_source",
    "upsert",
    "doc",
    "doc_as_upsert",
    "detect_noop",
    "scripted_upsert",
];

/// The error of an unknown field in an update body, with the suggestion OpenSearch adds.
pub(crate) fn unknown_update_field(field: &str) -> QuorixError {
    let mut near: Vec<(f32, &str)> = UPDATE_FIELDS
        .iter()
        .map(|name| (crate::index_settings::similarity(field, name), *name))
        .filter(|(score, _)| *score > 0.5)
        .collect();
    near.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    let mut reason = format!("[UpdateRequest] unknown field [{field}]");
    match near.as_slice() {
        [] => {}
        [(_, only)] => reason.push_str(&format!(" did you mean [{only}]?")),
        many => {
            let names: Vec<&str> = many.iter().map(|(_, name)| *name).collect();
            reason.push_str(&format!(" did you mean any of [{}]?", names.join(", ")));
        }
    }
    QuorixError::Parsing {
        reason,
        line: None,
        col: None,
        caused_by: None,
    }
}

/// Whether a read or write that names `request_routing` would reach another shard than the one
/// holding the document, which was written with `stored_routing`. Quorix keeps one copy of the
/// data per index, so this reproduces what the shard count of the index decides.
pub(crate) fn misrouted(
    meta: &IndexMetadata,
    id: &str,
    stored_routing: Option<&str>,
    request_routing: Option<&str>,
) -> bool {
    if meta.settings.number_of_shards <= 1 || stored_routing == request_routing {
        return false;
    }
    let shard = |routing: Option<&str>| {
        quorix_cluster::routing::compute_index_doc_shard_id(meta, id, routing).ok()
    };
    shard(stored_routing) != shard(request_routing)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn misspelled_update_field_gets_a_suggestion() {
        let QuorixError::Parsing { reason, .. } = unknown_update_field("dac") else {
            panic!("parsing error expected");
        };
        assert_eq!(
            reason,
            "[UpdateRequest] unknown field [dac] did you mean [doc]?"
        );
    }

    #[test]
    fn far_off_update_field_gets_none() {
        let QuorixError::Parsing { reason, .. } = unknown_update_field("zzzzzzzz") else {
            panic!("parsing error expected");
        };
        assert_eq!(reason, "[UpdateRequest] unknown field [zzzzzzzz]");
    }
}
