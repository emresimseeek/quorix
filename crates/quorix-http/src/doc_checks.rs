//! Checks of the single-document APIs that OpenSearch makes before or around the engine.

use quorix_common::{IndexMetadata, QuorixError};

use crate::engine::{UpdateRequest, WriteOptions};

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
        reason: format!("{}{reason}", crate::sax::parser::XCONTENT_PARSE_PREFIX),
        line: None,
        col: None,
        caused_by: None,
    }
}

fn update_refused(problems: &[&str]) -> Result<(), QuorixError> {
    if problems.is_empty() {
        return Ok(());
    }
    let mut reason = String::from("Validation Failed: ");
    for (n, problem) in problems.iter().enumerate() {
        reason.push_str(&format!("{}: {problem};", n + 1));
    }
    Err(QuorixError::ActionRequestValidation { reason })
}

/// The rules of `UpdateRequest` for its body.
pub(crate) fn validate_update(request: &UpdateRequest) -> Result<(), QuorixError> {
    let mut problems = Vec::new();
    match (&request.doc, &request.script) {
        (None, None) => problems.push("script or doc is missing"),
        (Some(_), Some(_)) => problems.push("can't provide both script and doc"),
        _ => {}
    }
    if request.doc.is_none() && request.doc_as_upsert {
        problems.push("doc must be specified if doc_as_upsert is enabled");
    }
    update_refused(&problems)
}

/// The rules of `UpdateRequest` for an update that names the version it changes.
pub(crate) fn validate_conditional_update(
    request: &UpdateRequest,
    opts: &WriteOptions,
) -> Result<(), QuorixError> {
    let mut problems = Vec::new();
    if opts.if_seq_no.is_some() {
        if request.retry_on_conflict > 0 {
            problems.push("compare and write operations can not be retried");
        }
        if request.doc_as_upsert {
            problems.push("compare and write operations can not be used with upsert");
        }
        if request.upsert.is_some() {
            problems.push("upsert requests don't support `if_seq_no` and `if_primary_term`");
        }
    }
    update_refused(&problems)
}

/// A delete looks its index up as an expression, and its error says so.
pub(crate) fn missing_index_expression(err: QuorixError) -> QuorixError {
    match err {
        QuorixError::IndexNotFound { index, .. } => QuorixError::ResourceNotFound {
            resource_type: "index_expression".to_owned(),
            reason: format!("no such index [{index}]"),
            resource_id: index,
        },
        other => other,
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
    crate::routing_ops::misrouted(meta, id, stored_routing, request_routing)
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
        for (field, expected) in [
            (
                "dac",
                format!(
                    "{}[UpdateRequest] unknown field [dac] did you mean [doc]?",
                    crate::sax::parser::XCONTENT_PARSE_PREFIX
                ),
            ),
            (
                "zzzzzzzz",
                format!(
                    "{}[UpdateRequest] unknown field [zzzzzzzz]",
                    crate::sax::parser::XCONTENT_PARSE_PREFIX
                ),
            ),
        ] {
            let QuorixError::Parsing { reason, .. } = unknown_update_field(field) else {
                panic!("parsing error expected");
            };
            assert_eq!(reason, expected);
        }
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
    fn an_append_only_index_takes_only_new_documents() {
        let mut meta = IndexMetadata {
            uuid: quorix_common::IndexUuid::from_bytes([1; 16]),
            name: "logs".to_owned(),
            settings: quorix_common::IndexSettings::new(1, 0),
            mapping: Default::default(),
            shards: std::sync::Arc::from([]),
            allocation: Default::default(),
            shard_allocations: Vec::new(),
        };
        assert!(check_append_only(&meta, "DELETE", Some("a")).is_ok());

        meta.settings
            .extra
            .insert("index.append_only.enabled".to_owned(), "true".to_owned());
        assert!(check_append_only(&meta, "INDEX", None).is_ok());
        for (op, expected) in [
            (
                "INDEX",
                "Validation Failed: 1: Operation [INDEX] is not allowed with a custom document id a as setting `index.append_only.enabled` is enabled for this index: logs;",
            ),
            (
                "UPDATE",
                "Validation Failed: 1: Operation [UPDATE] is not allowed as setting `index.append_only.enabled` is enabled for this index: logs;",
            ),
            (
                "DELETE",
                "Validation Failed: 1: Operation [DELETE] is not allowed as setting `index.append_only.enabled` is enabled for this index: logs;",
            ),
        ] {
            let Err(QuorixError::IndexRuleViolation { reason }) =
                check_append_only(&meta, op, Some("a"))
            else {
                panic!("{op} must be refused");
            };
            assert_eq!(reason, expected);
        }
    }
}
