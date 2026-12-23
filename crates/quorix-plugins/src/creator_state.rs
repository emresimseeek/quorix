//! Text form of a job creator's [`SecurityContext`] inside durable plugin state.

use quorix_common::SecurityContext;

/// Serializes the creator context (identity, tenant and the document and field rules).
pub(crate) fn creator_to_text(sec: &SecurityContext) -> String {
    serde_json::to_string(sec).unwrap_or_default()
}

/// Restores a creator context written by [`creator_to_text`].
///
/// The live permission handle of the user cannot be stored; the rules that hide documents and
/// fields are part of the text and stay in force.
pub(crate) fn creator_from_text(text: &str) -> Result<SecurityContext, String> {
    serde_json::from_str(text).map_err(|err| format!("invalid creator context: {err}"))
}
