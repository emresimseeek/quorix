//! Structured Painless compile diagnostics mapped to OpenSearch `script_exception` envelopes.

use std::error::Error;
use std::fmt;

use quorix_common::{
    CausedBy, OpenSearchErrorBody, OpenSearchErrorEnvelope, QuorixError, RootCause, ScriptDetails,
    ScriptFailure, ScriptPosition,
};

use crate::token::Span;

/// A structured Painless lexer or parser diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileError {
    /// 1-based source line number.
    pub line: u32,
    /// 1-based source column number (counted in Unicode scalar values).
    pub col: u32,
    /// 0-based byte offset into the original source.
    pub position: usize,
    /// Human-readable explanation of the failure.
    pub reason: String,
    /// Offending source excerpt (token, literal, or line fragment).
    pub snippet: String,
}

impl CompileError {
    /// Creates a compile error from explicit diagnostic components.
    #[must_use]
    pub fn new(
        line: u32,
        col: u32,
        position: usize,
        reason: impl Into<String>,
        snippet: impl Into<String>,
    ) -> Self {
        Self {
            line,
            col,
            position,
            reason: reason.into(),
            snippet: snippet.into(),
        }
    }

    /// Creates a compile error anchored at `span`.
    #[must_use]
    pub fn from_span(span: Span, reason: impl Into<String>, snippet: impl Into<String>) -> Self {
        Self::new(span.line, span.col, span.position, reason, snippet)
    }

    /// Formats the diagnostic details shared by OpenSearch error payloads.
    #[must_use]
    pub fn detail_message(&self) -> String {
        format!(
            "compile error in script at line {}, column {}: {} [snippet: {}]",
            self.line, self.col, self.reason, self.snippet
        )
    }

    /// Converts this diagnostic into a [`QuorixError`] carrying OpenSearch
    /// `script_exception` / `compile error` details and line/column metadata.
    ///
    /// [`QuorixError`] currently has no dedicated script variant, so the closest
    /// structured variant (`Parsing`) is used with the script compile details
    /// attached in both the reason and the `caused_by` chain.
    #[must_use]
    pub fn to_script_exception(&self) -> QuorixError {
        let outer_cause = CausedBy::new("script_exception", self.detail_message())
            .with_cause(CausedBy::new("illegal_argument_exception", &self.reason));
        QuorixError::Parsing {
            reason: format!(
                "compile error: script_exception: {} (line {}, column {}, snippet [{}])",
                self.reason, self.line, self.col, self.snippet
            ),
            line: Some(self.line),
            col: Some(self.col),
            caused_by: Some(Box::new(outer_cause)),
        }
    }

    /// Builds an OpenSearch-compatible `script_exception` / `compile error` envelope.
    #[must_use]
    pub fn to_envelope(&self) -> OpenSearchErrorEnvelope {
        let mut root = RootCause::new("script_exception", "compile error");
        root.line = Some(self.line);
        root.col = Some(self.col);
        let outer_cause = CausedBy::new("script_exception", self.detail_message())
            .with_cause(CausedBy::new("illegal_argument_exception", &self.reason));
        OpenSearchErrorEnvelope {
            error: OpenSearchErrorBody::from_root_cause(root, Some(Box::new(outer_cause))),
            status: 400,
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "compile error at line {}, column {}: {} (snippet [{}])",
            self.line, self.col, self.reason, self.snippet
        )
    }
}

impl Error for CompileError {}

/// Builds the `script_exception` of a script that failed. `offset` is the character offset of the
/// failing element; the excerpt shows 25 characters on each side of it.
#[must_use]
pub fn script_failure(
    reason: &str,
    source: &str,
    lang: &str,
    offset: Option<usize>,
    cause: Option<CausedBy>,
) -> QuorixError {
    let chars: Vec<char> = source.chars().collect();
    let mut script_stack = Vec::new();
    let mut position = None;
    if let Some(offset) = offset {
        let offset = offset.min(chars.len());
        let start = offset.saturating_sub(25);
        let end = (offset + 25).min(chars.len());
        let mut snippet = String::new();
        if start > 0 {
            snippet.push_str("... ");
        }
        snippet.extend(&chars[start..end]);
        if end < chars.len() {
            snippet.push_str(" ...");
        }
        script_stack.push(snippet);
        let mut pointer = String::new();
        if start > 0 {
            pointer.push_str("    ");
        }
        pointer.extend(std::iter::repeat_n(' ', offset - start));
        pointer.push_str("^---- HERE");
        script_stack.push(pointer);
        let to_u32 = |v: usize| u32::try_from(v).unwrap_or(u32::MAX);
        position = Some(ScriptPosition {
            offset: to_u32(offset),
            start: to_u32(start),
            end: to_u32(end),
        });
    }
    QuorixError::Script(Box::new(ScriptFailure {
        reason: reason.to_owned(),
        details: ScriptDetails {
            script_stack,
            script: source.to_owned(),
            lang: lang.to_owned(),
            position,
        },
        cause,
    }))
}

impl CompileError {
    /// The `script_exception` of this error for the script `source` written in `lang`.
    #[must_use]
    pub fn to_script_failure(&self, source: &str, lang: &str) -> QuorixError {
        let offset = source
            .get(..self.position.min(source.len()))
            .map_or(0, |head| head.chars().count());
        script_failure(
            "compile error",
            source,
            lang,
            Some(offset),
            Some(CausedBy::new("illegal_argument_exception", &self.reason)),
        )
    }
}

/// Convenience result alias for Painless compilation stages.
pub type CompileResult<T> = Result<T, CompileError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_failure_shows_a_window_around_the_offset() {
        let source = "_score * foo bar + doc['myParent.weight'].value";
        let err = script_failure("compile error", source, "painless", Some(13), None);
        assert_eq!(err.error_type(), "script_exception");
        assert_eq!(err.status_code(), 400);
        let QuorixError::Script(failure) = err else {
            panic!("expected a script failure");
        };
        let position = failure.details.position.expect("position");
        assert_eq!((position.offset, position.start, position.end), (13, 0, 38));
        assert_eq!(failure.details.script_stack.len(), 2);
        assert!(failure.details.script_stack[0].ends_with(" ..."));
        assert_eq!(
            failure.details.script_stack[1],
            format!("{}^---- HERE", " ".repeat(13))
        );
    }

    #[test]
    fn compile_error_maps_to_script_exception_details() {
        let err = CompileError::new(3, 7, 42, "unexpected token ['!~']", "!~");
        assert_eq!(err.line, 3);
        assert_eq!(err.col, 7);
        assert_eq!(err.position, 42);
        assert_eq!(err.snippet, "!~");
        assert!(err.to_string().contains("line 3, column 7"));
        assert!(err.to_string().contains("unexpected token ['!~']"));

        let quorix_err = err.to_script_exception();
        assert_eq!(quorix_err.status_code(), 400);
        assert_eq!(quorix_err.error_type(), "parsing_exception");
        let display = quorix_err.to_string();
        assert!(display.contains("compile error"));
        assert!(display.contains("script_exception"));
        assert!(display.contains("line 3"));
        assert!(display.contains("column 7"));

        let json = quorix_err
            .to_envelope()
            .to_json_string()
            .expect("serialize script exception envelope");
        assert!(json.contains("script_exception"));
        assert!(json.contains("compile error"));
        assert!(json.contains("\"line\":3"));
        assert!(json.contains("\"col\":7"));

        let envelope = err.to_envelope();
        assert_eq!(envelope.status, 400);
        assert_eq!(envelope.error.error_type, "script_exception");
        assert_eq!(envelope.error.reason, "compile error");
        assert_eq!(envelope.error.line, Some(3));
        assert_eq!(envelope.error.col, Some(7));
        let envelope_json = envelope.to_json_string().expect("serialize envelope");
        assert!(envelope_json.contains("\"type\":\"script_exception\""));
        assert!(envelope_json.contains("compile error"));
    }
}
