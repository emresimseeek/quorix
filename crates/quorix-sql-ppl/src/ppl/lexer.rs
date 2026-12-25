//! Pure-Rust lexer for OpenSearch 3.10.1 PPL (Piped Processing Language).

use crate::sql::error::{Span, SqlError};

/// Duration unit supported by OpenSearch 3.10.1 PPL span/date literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DurationUnit {
    /// Milliseconds (`ms`).
    Milliseconds,
    /// Seconds (`s`).
    Seconds,
    /// Minutes (`m`).
    Minutes,
    /// Hours (`h`).
    Hours,
    /// Days (`d`).
    Days,
    /// Weeks (`w`).
    Weeks,
    /// Months (`M`).
    Months,
    /// Years (`y`).
    Years,
}

impl DurationUnit {
    /// Parses a case-sensitive OpenSearch PPL duration suffix.
    #[must_use]
    pub fn from_suffix(s: &str) -> Option<Self> {
        match s {
            "ms" => Some(Self::Milliseconds),
            "s" => Some(Self::Seconds),
            "m" => Some(Self::Minutes),
            "h" => Some(Self::Hours),
            "d" => Some(Self::Days),
            "w" => Some(Self::Weeks),
            "M" => Some(Self::Months),
            "y" => Some(Self::Years),
            _ => None,
        }
    }

    /// Returns the canonical suffix string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Milliseconds => "ms",
            Self::Seconds => "s",
            Self::Minutes => "m",
            Self::Hours => "h",
            Self::Days => "d",
            Self::Weeks => "w",
            Self::Months => "M",
            Self::Years => "y",
        }
    }
}

/// Token variant emitted by [`tokenize`].
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    // Delimiters & operators
    Pipe,
    Eq,
    EqEq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    AndAnd,
    OrOr,
    Bang,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Dot,

    // Identifiers & literals
    /// Unquoted identifier (may start with ASCII letter, `_`, or `@`).
    Ident(String),
    /// Backtick-quoted identifier (e.g. `` `my-field` ``).
    BacktickIdent(String),
    /// Single- or double-quoted string literal.
    StringLit(String),
    /// Integer literal.
    IntLit(i64),
    /// Floating-point literal.
    FloatLit(f64),
    /// Duration literal such as `5m`, `100ms`, `1M`, `1y`.
    DurationLit(i64, DurationUnit),

    /// End-of-input sentinel.
    Eof,
}

/// A token paired with its source [`Span`] and end byte offset.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Token variant and payload.
    pub kind: TokenKind,
    /// Start location in the input string.
    pub span: Span,
    /// Exclusive UTF-8 byte offset of the token end.
    pub end_offset: usize,
}

impl Token {
    /// Returns `true` if `prev` and `self` are immediately adjacent with no intervening whitespace.
    #[must_use]
    pub const fn is_adjacent_to(&self, prev: &Self) -> bool {
        prev.end_offset == self.span.offset
    }
}

struct Lexer<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    col: u32,
}

impl<'a> Lexer<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    const fn span(&self) -> Span {
        Span::new(self.line, self.col, self.pos)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_next(&self) -> Option<u8> {
        self.bytes.get(self.pos + 1).copied()
    }

    fn bump_char(&mut self) -> Option<char> {
        let ch = self.input[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_whitespace_and_comments(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => {
                    let _ = self.bump_char();
                }
                // Support // line comments and /* */ block comments
                Some(b'/') if self.peek_next() == Some(b'/') => {
                    let _ = self.bump_char();
                    let _ = self.bump_char();
                    while let Some(c) = self.bump_char() {
                        if c == '\n' {
                            break;
                        }
                    }
                }
                Some(b'/') if self.peek_next() == Some(b'*') => {
                    let _ = self.bump_char();
                    let _ = self.bump_char();
                    while let Some(c) = self.bump_char() {
                        if c == '*' && self.peek() == Some(b'/') {
                            let _ = self.bump_char();
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    fn lex_quoted_string(&mut self, quote: char) -> Result<String, SqlError> {
        let start = self.span();
        let _ = self.bump_char(); // opening quote
        let mut out = String::new();
        loop {
            let Some(ch) = self.bump_char() else {
                return Err(SqlError::syntax_at(
                    format!("unterminated string literal starting with {quote}"),
                    start,
                ));
            };
            if ch == '\\' {
                let Some(esc) = self.bump_char() else {
                    return Err(SqlError::syntax_at(
                        "unterminated escape sequence in string literal",
                        self.span(),
                    ));
                };
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '\\' => {
                        // Preserve double backslashes as written so regex patterns in `parse`
                        // match OpenSearch's PPL string-literal semantics.
                        out.push('\\');
                        out.push('\\');
                    }
                    '\'' => out.push('\''),
                    '"' => out.push('"'),
                    // Preserve regex/grok escapes such as \d, \w, \s, \., \b, \[, etc.
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else if ch == quote {
                break;
            } else {
                out.push(ch);
            }
        }
        Ok(out)
    }

    fn lex_backtick_ident(&mut self) -> Result<String, SqlError> {
        let start = self.span();
        let _ = self.bump_char(); // opening backtick
        let mut out = String::new();
        loop {
            let Some(ch) = self.bump_char() else {
                return Err(SqlError::syntax_at(
                    "unterminated backtick identifier",
                    start,
                ));
            };
            if ch == '`' {
                if self.peek() == Some(b'`') {
                    let _ = self.bump_char();
                    out.push('`');
                } else {
                    break;
                }
            } else {
                out.push(ch);
            }
        }
        Ok(out)
    }

    fn try_lex_date_math_pattern(&mut self) -> Option<String> {
        let start_pos = self.pos;
        let save_line = self.line;
        let save_col = self.col;
        let mut angle_depth: usize = 0;
        let mut brace_depth: usize = 0;
        let mut saw_brace = false;
        while let Some(ch) = self.bump_char() {
            if ch == '\r' || ch == '\n' || (angle_depth > 0 && ch.is_ascii_whitespace()) {
                self.pos = start_pos;
                self.line = save_line;
                self.col = save_col;
                return None;
            }
            match ch {
                '<' => angle_depth += 1,
                '>' => {
                    angle_depth = angle_depth.saturating_sub(1);
                    if angle_depth == 0 {
                        break;
                    }
                }
                '{' => {
                    saw_brace = true;
                    brace_depth += 1;
                }
                '}' => {
                    brace_depth = brace_depth.saturating_sub(1);
                }
                _ => {}
            }
        }
        if angle_depth == 0 && brace_depth == 0 && saw_brace {
            Some(self.input[start_pos..self.pos].to_owned())
        } else {
            self.pos = start_pos;
            self.line = save_line;
            self.col = save_col;
            None
        }
    }

    fn lex_number_or_duration(&mut self) -> Result<TokenKind, SqlError> {
        let start = self.span();
        let start_pos = self.pos;
        while let Some(b'0'..=b'9') = self.peek() {
            let _ = self.bump_char();
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') && matches!(self.peek_next(), Some(b'0'..=b'9')) {
            is_float = true;
            let _ = self.bump_char(); // '.'
            while let Some(b'0'..=b'9') = self.peek() {
                let _ = self.bump_char();
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            let save_pos = self.pos;
            let save_line = self.line;
            let save_col = self.col;
            let _ = self.bump_char();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                let _ = self.bump_char();
            }
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                is_float = true;
                while let Some(b'0'..=b'9') = self.peek() {
                    let _ = self.bump_char();
                }
            } else {
                // Not a scientific exponent; restore so identifier parsing handles it.
                self.pos = save_pos;
                self.line = save_line;
                self.col = save_col;
            }
        }

        let num_str = &self.input[start_pos..self.pos];

        // Check for duration suffix on integer literals: ms, s, m, h, d, w, M, y.
        if !is_float && matches!(self.peek(), Some(b'a'..=b'z' | b'A'..=b'Z')) {
            let suf_start = self.pos;
            let save_line = self.line;
            let save_col = self.col;
            while matches!(self.peek(), Some(b'a'..=b'z' | b'A'..=b'Z')) {
                let _ = self.bump_char();
            }
            let suffix = &self.input[suf_start..self.pos];
            // Only treat as duration if followed by a non-identifier boundary.
            let boundary_ok = !matches!(self.peek(), Some(b'0'..=b'9' | b'_'));
            if boundary_ok && let Some(unit) = DurationUnit::from_suffix(suffix) {
                let val = num_str.parse::<i64>().map_err(|_| {
                    SqlError::syntax_at(
                        format!("invalid duration literal '{num_str}{suffix}'"),
                        start,
                    )
                })?;
                return Ok(TokenKind::DurationLit(val, unit));
            }
            // Restore suffix position; let caller lex suffix as next token.
            self.pos = suf_start;
            self.line = save_line;
            self.col = save_col;
        }

        if is_float {
            let val = num_str.parse::<f64>().map_err(|_| {
                SqlError::syntax_at(format!("invalid float literal '{num_str}'"), start)
            })?;
            Ok(TokenKind::FloatLit(val))
        } else {
            let val = num_str.parse::<i64>().map_err(|_| {
                SqlError::syntax_at(format!("invalid integer literal '{num_str}'"), start)
            })?;
            Ok(TokenKind::IntLit(val))
        }
    }

    fn lex_ident(&mut self) -> String {
        let start_pos = self.pos;
        let _ = self.bump_char();
        while let Some(ch) = self.peek() {
            if ch.is_ascii_alphanumeric() || ch == b'_' {
                let _ = self.bump_char();
            } else {
                break;
            }
        }
        self.input[start_pos..self.pos].to_string()
    }

    fn next_token(&mut self) -> Result<Token, SqlError> {
        self.skip_whitespace_and_comments();
        let span = self.span();
        let Some(b) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span,
                end_offset: self.pos,
            });
        };

        let kind = match b {
            b'|' => {
                let _ = self.bump_char();
                if self.peek() == Some(b'|') {
                    let _ = self.bump_char();
                    TokenKind::OrOr
                } else {
                    TokenKind::Pipe
                }
            }
            b'&' => {
                let _ = self.bump_char();
                if self.peek() == Some(b'&') {
                    let _ = self.bump_char();
                    TokenKind::AndAnd
                } else {
                    return Err(SqlError::syntax_at(
                        "unexpected character '&', expected '&&'",
                        span,
                    ));
                }
            }
            b'=' => {
                let _ = self.bump_char();
                if self.peek() == Some(b'=') {
                    let _ = self.bump_char();
                    TokenKind::EqEq
                } else {
                    TokenKind::Eq
                }
            }
            b'!' => {
                let _ = self.bump_char();
                if self.peek() == Some(b'=') {
                    let _ = self.bump_char();
                    TokenKind::NotEq
                } else {
                    TokenKind::Bang
                }
            }
            b'<' => {
                if let Some(date_math) = self.try_lex_date_math_pattern() {
                    TokenKind::Ident(date_math)
                } else {
                    let _ = self.bump_char();
                    if self.peek() == Some(b'=') {
                        let _ = self.bump_char();
                        TokenKind::LtEq
                    } else if self.peek() == Some(b'>') {
                        let _ = self.bump_char();
                        TokenKind::NotEq
                    } else {
                        TokenKind::Lt
                    }
                }
            }
            b'>' => {
                let _ = self.bump_char();
                if self.peek() == Some(b'=') {
                    let _ = self.bump_char();
                    TokenKind::GtEq
                } else {
                    TokenKind::Gt
                }
            }
            b'+' => {
                let _ = self.bump_char();
                TokenKind::Plus
            }
            b'-' => {
                let _ = self.bump_char();
                TokenKind::Minus
            }
            b'*' => {
                let _ = self.bump_char();
                TokenKind::Star
            }
            b'/' => {
                let _ = self.bump_char();
                TokenKind::Slash
            }
            b'%' => {
                let _ = self.bump_char();
                TokenKind::Percent
            }
            b'(' => {
                let _ = self.bump_char();
                TokenKind::LParen
            }
            b')' => {
                let _ = self.bump_char();
                TokenKind::RParen
            }
            b'[' => {
                let _ = self.bump_char();
                TokenKind::LBracket
            }
            b']' => {
                let _ = self.bump_char();
                TokenKind::RBracket
            }
            b',' => {
                let _ = self.bump_char();
                TokenKind::Comma
            }
            b'.' => {
                let _ = self.bump_char();
                TokenKind::Dot
            }
            b'\'' => TokenKind::StringLit(self.lex_quoted_string('\'')?),
            b'"' => TokenKind::StringLit(self.lex_quoted_string('"')?),
            b'`' => TokenKind::BacktickIdent(self.lex_backtick_ident()?),
            b'0'..=b'9' => self.lex_number_or_duration()?,
            b'a'..=b'z' | b'A'..=b'Z' | b'_' | b'@' => TokenKind::Ident(self.lex_ident()),
            _ => {
                let ch = self.bump_char().unwrap_or('\0');
                return Err(SqlError::syntax_at(
                    format!("unexpected character '{ch}'"),
                    span,
                ));
            }
        };

        Ok(Token {
            kind,
            span,
            end_offset: self.pos,
        })
    }
}

/// Tokenizes an OpenSearch 3.10.1 PPL query string into a token stream ending with [`TokenKind::Eof`].
pub fn tokenize(input: &str) -> Result<Vec<Token>, SqlError> {
    let mut lexer = Lexer::new(input);
    let mut tokens = Vec::new();
    loop {
        let tok = lexer.next_token()?;
        let is_eof = tok.kind == TokenKind::Eof;
        tokens.push(tok);
        if is_eof {
            break;
        }
    }
    Ok(tokens)
}
