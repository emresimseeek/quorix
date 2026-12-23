//! Early check of the `inner_hits` bodies of a search: OpenSearch parses them together with the
//! query, so a malformed one fails the whole request instead of the shards.

use quorix_common::{QuorixError, QuorixResult};
use quorix_query::{InnerHitDef, Query, extract_inner_hit_defs};

use crate::sax::{ArenaValue, DocArenaPool, parse_document_dedup};
use crate::search_dsl::parse_inner_hits_body;

/// Fails with the parse error of the first malformed `inner_hits` body in `query`.
///
/// Errors that depend on the mapping or the data are left to the search itself.
pub(crate) fn check(query: &Query, max_clause_count: usize) -> QuorixResult<()> {
    let Ok(defs) = extract_inner_hit_defs(query) else {
        return Ok(());
    };
    check_defs(&defs, max_clause_count)
}

fn check_defs(defs: &[InnerHitDef], max_clause_count: usize) -> QuorixResult<()> {
    for def in defs {
        check_body(&def.spec.body, max_clause_count)?;
        check_defs(&def.children, max_clause_count)?;
    }
    Ok(())
}

fn check_body(body: &str, max_clause_count: usize) -> QuorixResult<()> {
    let mut pool = DocArenaPool::new();
    if let Ok(doc) = parse_document_dedup(body.as_bytes(), &mut pool)
        && matches!(doc.root.get("sort"), Some(ArenaValue::Str(_)))
    {
        return Err(QuorixError::Parsing {
            reason: "[inner_hits] sort doesn't support values of type: VALUE_STRING".to_owned(),
            line: None,
            col: None,
            caused_by: None,
        });
    }
    match parse_inner_hits_body(body, max_clause_count) {
        Err(err @ QuorixError::Parsing { .. }) => Err(err),
        _ => Ok(()),
    }
}
