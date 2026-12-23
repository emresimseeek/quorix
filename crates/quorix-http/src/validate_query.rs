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
) -> Result<(), QuorixError> {
    crate::core_handler::validate_query_against_meta(meta, query)?;
    crate::field_query_checks::check_field_queries(meta, query)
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
    if let Some(q) = ctx.query.extra.get("q")
        && !q.is_empty()
    {
        let mut out = String::from("{\"query_string\":{\"query\":\"");
        for ch in q.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                c => out.push(c),
            }
        }
        out.push_str("\"}}");
        return Ok(out);
    }
    Ok("{\"match_all\":{}}".to_owned())
}
