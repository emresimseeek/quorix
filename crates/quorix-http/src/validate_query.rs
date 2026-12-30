//! Reading the request of `_validate/query` and the text of its errors.

use quorix_common::{IndexMetadata, QuorixError};
use quorix_query::Query;

use crate::sax::{DocArenaPool, parse_document_dedup};
use crate::server::HttpRequestContext;

/// The Java-style text of an error, as `explain` shows it: `ParsingException[reason]`.
pub(crate) fn exception_text(err: &QuorixError) -> String {
    let class = match err {
        QuorixError::Parsing { .. } => "ParsingException",
        QuorixError::IllegalArgument { .. } => "IllegalArgumentException",
        QuorixError::QueryShard { .. } => "QueryShardException",
        _ => "OpenSearchException",
    };
    format!("{class}[{}]", err.formatted_reason())
}

/// Fails when `query` cannot be built against the mapping of `meta`.
pub(crate) fn check_against_mapping(
    meta: &IndexMetadata,
    query: &Query,
    rules: &crate::field_rules::FieldRules<'_>,
) -> Result<(), QuorixError> {
    let visible = rules.visible_mapping_cow(&meta.mapping);
    let owned;
    let target = match visible {
        std::borrow::Cow::Borrowed(_) => meta,
        std::borrow::Cow::Owned(mapping) => {
            owned = IndexMetadata {
                mapping,
                ..meta.clone()
            };
            &owned
        }
    };
    crate::core_handler::validate_query_against_meta(target, query)?;
    quorix_query::reject_unfit_values(query, &|field| {
        if !rules.is_allowed(field) {
            return None;
        }
        meta.mapping
            .get_field_path(field)
            .map(|f| f.field_type.as_str().to_owned())
    })?;
    crate::field_query_checks::check_field_queries(target, query)
}

/// Fails a body that is an empty object when no `q` parameter stands in for the query.
pub(crate) fn require_query(ctx: &HttpRequestContext) -> Result<(), QuorixError> {
    let body = ctx.effective_body.as_ref();
    if body.iter().all(u8::is_ascii_whitespace)
        || ctx.query.extra.get("q").is_some_and(|q| !q.is_empty())
    {
        return Ok(());
    }
    let mut arena = DocArenaPool::new();
    if let Ok(parsed) = parse_document_dedup(body, &mut arena)
        && parsed.root.iter().next().is_none()
    {
        return Err(QuorixError::ActionRequestValidation {
            reason: "Validation Failed: 1: query cannot be null;".to_owned(),
        });
    }
    Ok(())
}

/// The query JSON of the request, or the message of why the request cannot be read.
///
/// A body holds only a `query`; without a body the `q` parameter or a match-all gives the query.
pub(crate) fn read_query(ctx: &HttpRequestContext) -> Result<String, String> {
    let body = ctx.effective_body.as_ref();
    if !body.iter().all(u8::is_ascii_whitespace) {
        let mut arena = DocArenaPool::new();
        let parsed = parse_document_dedup(body, &mut arena).map_err(|e| {
            exception_text(&QuorixError::Parsing {
                reason: e.to_string(),
                line: None,
                col: None,
                caused_by: None,
            })
        })?;
        let mut query = None;
        for field in parsed.root.iter() {
            if field.key != "query" {
                return Err(format!(
                    "ParsingException[request does not support [{}]]",
                    field.key
                ));
            }
            let mut out = Vec::with_capacity(body.len());
            crate::json_out::write_arena_value(&mut out, &field.value);
            query = String::from_utf8(out).ok();
        }
        if let Some(query) = query {
            return Ok(query);
        }
    }
    if let Some(dsl) =
        crate::search_dsl::query_from_q(&ctx.query.extra).map_err(|e| exception_text(&e))?
        && let Ok(text) = String::from_utf8(dsl)
    {
        return Ok(text);
    }
    Ok("{\"match_all\":{}}".to_owned())
}
