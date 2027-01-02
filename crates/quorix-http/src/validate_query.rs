//! Reading the request of `_validate/query` and the text of its errors.

use quorix_common::QuorixError;

use crate::sax::{DocArenaPool, parse_document_dedup};
use crate::server::HttpRequestContext;

pub(crate) use crate::field_query_checks::exception_text;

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
