//! Search source fields that the `script` request processor of a search pipeline can read and
//! change but that live in the parsed request instead of the engine's typed request.

#![deny(unsafe_code)]

use quorix_search::SearchRequest;
use quorix_search::quorix_query::ScriptValue;

use crate::search_dsl::ParsedSearch;

/// Copies the fields of `parsed` the script may see into `request`.
pub(crate) fn export(parsed: &ParsedSearch, request: &mut SearchRequest) {
    let extras = &mut request.pipeline_source.extras;
    extras.clear();
    if parsed.version {
        extras.insert("version".to_owned(), ScriptValue::Bool(true));
    }
    if parsed.seq_no_primary_term {
        extras.insert("seq_no_primary_term".to_owned(), ScriptValue::Bool(true));
    }
    if parsed.profile {
        extras.insert("profile".to_owned(), ScriptValue::Bool(true));
    }
    if let Some(limit) = parsed.terminate_after {
        extras.insert(
            "terminate_after".to_owned(),
            ScriptValue::Int(i64::try_from(limit).unwrap_or(i64::MAX)),
        );
    }
}

/// Reads back what the script left in `request`.
pub(crate) fn import(parsed: &mut ParsedSearch, request: &SearchRequest) {
    let extras = &request.pipeline_source.extras;
    let flag = |name: &str| matches!(extras.get(name), Some(ScriptValue::Bool(true)));
    parsed.version = flag("version");
    parsed.seq_no_primary_term = flag("seq_no_primary_term");
    parsed.profile = flag("profile");
    parsed.terminate_after = match extras.get("terminate_after") {
        Some(ScriptValue::Int(n)) => u64::try_from(*n).ok(),
        Some(ScriptValue::Float(f)) if *f >= 0.0 => Some(*f as u64),
        _ => None,
    };
}
