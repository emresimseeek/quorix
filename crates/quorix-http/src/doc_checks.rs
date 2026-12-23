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

/// A write with `require_alias=true` may only name an alias.
pub(crate) fn require_alias(
    engine: &crate::engine::SingleNodeEngine,
    params: &std::collections::BTreeMap<String, String>,
    index: &str,
) -> Result<(), QuorixError> {
    if crate::core_handler::param_bool(params, "require_alias", false)?
        && engine
            .metadata_store()
            .current_state()
            .alias(index)
            .is_none()
    {
        return Err(QuorixError::IndexNotFound {
            index: index.to_owned(),
            index_uuid: Some("_na_".to_owned()),
        });
    }
    Ok(())
}

/// Whether the index takes only new documents (`index.append_only.enabled`).
pub(crate) fn is_append_only(settings: &quorix_common::IndexSettings) -> bool {
    crate::index_settings::setting(&settings.extra, "append_only.enabled")
        .is_some_and(|value| value.trim() == "true")
}

/// The refusal of an append-only index for `op` (`INDEX`, `UPDATE` or `DELETE`) on `id`.
pub(crate) fn check_append_only(
    meta: &IndexMetadata,
    op: &str,
    id: Option<&str>,
) -> Result<(), QuorixError> {
    if !is_append_only(&meta.settings) {
        return Ok(());
    }
    let index = &meta.name;
    let rule = "`index.append_only.enabled` is enabled for this index";
    let reason = match (op, id) {
        ("UPDATE" | "DELETE", _) => {
            format!("Operation [{op}] is not allowed as setting {rule}: {index}")
        }
        ("INDEX", Some(id)) => format!(
            "Operation [INDEX] is not allowed with a custom document id {id} as setting {rule}: {index}"
        ),
        _ => return Ok(()),
    };
    Err(QuorixError::IndexRuleViolation {
        reason: format!("Validation Failed: 1: {reason};"),
    })
}

/// Longest `_id` OpenSearch accepts, in UTF-8 bytes.
const MAX_ID_BYTES: usize = 512;

/// The checks `BulkRequest.validate` makes before any item runs; one failing item fails the
/// whole request. Each entry is `(framing failed, needs an id, index, id)`.
pub(crate) fn validate_bulk_items<'a>(
    items: impl Iterator<Item = (bool, bool, Option<&'a str>, Option<&'a str>)>,
) -> Result<(), QuorixError> {
    let mut errors: Vec<String> = Vec::new();
    for (broken, needs_id, index, id) in items {
        if broken {
            continue;
        }
        if index.is_none() {
            errors.push("index is missing".to_owned());
        }
        match id {
            None if needs_id => errors.push("id is missing".to_owned()),
            Some(id) if id.len() > MAX_ID_BYTES => errors.push(format!(
                "id [{id}] is too long, must be no longer than {MAX_ID_BYTES} bytes but was: {}",
                id.len()
            )),
            _ => {}
        }
    }
    if errors.is_empty() {
        return Ok(());
    }
    let mut reason = String::from("Validation Failed: ");
    for (n, error) in errors.iter().enumerate() {
        reason.push_str(&format!("{}: {error};", n + 1));
    }
    Err(QuorixError::ActionRequestValidation { reason })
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
    fn bulk_validation_collects_every_failing_item() {
        let items = vec![
            (false, false, Some("i"), Some("a")),
            (false, true, None, None),
            (false, true, Some("i"), None),
            (true, true, None, None),
        ];
        let QuorixError::ActionRequestValidation { reason } =
            validate_bulk_items(items.into_iter()).unwrap_err()
        else {
            panic!("validation error expected");
        };
        assert_eq!(
            reason,
            "Validation Failed: 1: index is missing;2: id is missing;3: id is missing;"
        );
    }

    #[test]
    fn append_only_follows_the_setting() {
        let mut settings = quorix_common::IndexSettings::new(1, 0);
        assert!(!is_append_only(&settings));
        settings
            .extra
            .insert("index.append_only.enabled".to_owned(), "true".to_owned());
        assert!(is_append_only(&settings));
    }

    #[test]
    fn far_off_update_field_gets_none() {
        let QuorixError::Parsing { reason, .. } = unknown_update_field("zzzzzzzz") else {
            panic!("parsing error expected");
        };
        assert_eq!(reason, "[UpdateRequest] unknown field [zzzzzzzz]");
    }
}
