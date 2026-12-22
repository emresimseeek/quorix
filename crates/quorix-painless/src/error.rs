//! Structured Painless compile diagnostics mapped to OpenSearch `script_exception` envelopes.

use std::error::Error;
use std::fmt;

use quorix_common::{
    CausedBy, OpenSearchErrorBody, OpenSearchErrorEnvelope, QuorixError, RootCause,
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

/// Convenience result alias for Painless compilation stages.
pub type CompileResult<T> = Result<T, CompileError>;

#[cfg(test)]
mod tests {
    use super::*;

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
