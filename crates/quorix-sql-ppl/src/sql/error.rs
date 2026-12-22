//! OpenSearch SQL error types and JSON error envelopes.

use std::error::Error;
use std::fmt;

use quorix_common::error::{CausedBy, OpenSearchErrorBody, OpenSearchErrorEnvelope, RootCause};

/// 1-based source location used in lexer, parser, and semantic diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number (in Unicode scalar values).
    pub col: u32,
    /// 0-based UTF-8 byte offset in the input string.
    pub offset: usize,
}

impl Span {
    /// Creates a new [`Span`] at the given 1-based line/column and byte offset.
    #[must_use]
    pub const fn new(line: u32, col: u32, offset: usize) -> Self {
        Self { line, col, offset }
    }

    /// Returns a span pointing at the beginning of input (`1:1`, offset `0`).
    #[must_use]
    pub const fn start() -> Self {
        Self {
            line: 1,
            col: 1,
            offset: 0,
        }
    }
}

/// OpenSearch SQL plugin exception classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlErrorKind {
    /// Lexical or syntactic error matching OpenSearch `SyntaxCheckException`.
    SyntaxCheckException,
    /// Type, arity, alias, or logical validation error matching `SemanticCheckException`.
    SemanticCheckException,
}

impl SqlErrorKind {
    /// Returns the canonical OpenSearch SQL exception type name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SyntaxCheckException => "SyntaxCheckException",
            Self::SemanticCheckException => "SemanticCheckException",
        }
    }
}

impl fmt::Display for SqlErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured error returned by the Quorix OpenSearch SQL lexer, parser, and IR lowerer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlError {
    /// Canonical OpenSearch SQL exception class.
    pub kind: SqlErrorKind,
    /// Primary human-readable error message.
    pub reason: String,
    /// Optional supplemental diagnostic details.
    pub details: Option<String>,
    /// 1-based line number where the error occurred.
    pub line: Option<u32>,
    /// 1-based column number where the error occurred.
    pub col: Option<u32>,
}

impl SqlError {
    /// Constructs a `SyntaxCheckException` error at an optional 1-based line/column.
    #[must_use]
    pub fn syntax(reason: impl Into<String>, line: Option<u32>, col: Option<u32>) -> Self {
        Self {
            kind: SqlErrorKind::SyntaxCheckException,
            reason: reason.into(),
            details: None,
            line,
            col,
        }
    }

    /// Constructs a `SyntaxCheckException` anchored at `span`.
    #[must_use]
    pub fn syntax_at(reason: impl Into<String>, span: Span) -> Self {
        Self::syntax(reason, Some(span.line), Some(span.col))
    }

    /// Constructs a `SemanticCheckException` error at an optional 1-based line/column.
    #[must_use]
    pub fn semantic(reason: impl Into<String>, line: Option<u32>, col: Option<u32>) -> Self {
        Self {
            kind: SqlErrorKind::SemanticCheckException,
            reason: reason.into(),
            details: None,
            line,
            col,
        }
    }

    /// Constructs a `SemanticCheckException` anchored at `span`.
    #[must_use]
    pub fn semantic_at(reason: impl Into<String>, span: Span) -> Self {
        Self::semantic(reason, Some(span.line), Some(span.col))
    }

    /// Attaches supplemental diagnostic details to this error.
    #[must_use]
    pub fn with_details(mut self, details: impl Into<String>) -> Self {
        self.details = Some(details.into());
        self
    }

    /// Converts this SQL error into an OpenSearch 3.10.1-compatible HTTP 400 JSON envelope.
    #[must_use]
    pub fn to_envelope(&self) -> OpenSearchErrorEnvelope {
        let mut root = RootCause::new(self.kind.as_str(), self.reason.clone());
        root.line = self.line;
        root.col = self.col;

        let caused_by = self
            .details
            .as_ref()
            .map(|details| Box::new(CausedBy::new(self.kind.as_str(), details.clone())));

        OpenSearchErrorEnvelope {
            error: OpenSearchErrorBody::from_root_cause(root, caused_by),
            status: 400,
        }
    }

    /// Serializes this error as an OpenSearch-compatible HTTP 400 JSON string.
    #[must_use]
    pub fn to_json_string(&self) -> String {
        self.to_envelope().to_json_string().unwrap_or_else(|_| {
            format!(
                "{{\"error\":{{\"type\":\"{}\",\"reason\":\"{}\"}},\"status\":400}}",
                self.kind.as_str(),
                self.reason.replace('"', "\\\"")
            )
        })
    }
}

impl fmt::Display for SqlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.as_str(), self.reason)?;
        if let (Some(line), Some(col)) = (self.line, self.col) {
            write!(f, " [line {line}, col {col}]")?;
        }
        if let Some(details) = &self.details {
            write!(f, " ({details})")?;
        }
        Ok(())
    }
}

impl Error for SqlError {}
