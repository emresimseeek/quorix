//! Zero-dependency lexer for OpenSearch 3.10.1 SQL.
//!
//! Supports standard SQL tokens as well as unquoted hyphenated and wildcard
//! index patterns in `FROM` / `JOIN` / `SHOW TABLES` / `DESCRIBE` positions.

use super::error::{Span, SqlError};

/// Numeric literal captured by the lexer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumberLiteral {
    /// 64-bit signed integer literal (decimal).
    Int(i64),
    /// Raw floating-point or scientific-notation literal text.
    Float(String),
}

/// Token payload emitted by [`Lexer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    /// Unquoted identifier or keyword text (original casing preserved).
    Ident(String),
    /// Backtick-quoted identifier (`` `my-index` ``).
    BacktickIdent(String),
    /// Double-quoted identifier (`"my-field"`).
    DoubleQuotedIdent(String),
    /// Single-quoted string literal (`''` unescaped to `'`).
    StringLit(String),
    /// Numeric literal (integer, decimal, or scientific notation).
    Number(NumberLiteral),
    /// Unquoted index pattern scanned in table-reference positions (`logs-2026-*`, `a-b,c-d`).
    IndexPattern(String),

    // Operators
    /// `=`
    Eq,
    /// `!=` or `<>`
    NotEq,
    /// `<`
    Lt,
    /// `<=`
    LtEq,
    /// `>`
    Gt,
    /// `>=`
    GtEq,
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `%`
    Percent,
    /// `||`
    Concat,

    // Punctuation
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `,`
    Comma,
    /// `.`
    Dot,
    /// `;`
    Semicolon,

    /// End of input.
    Eof,
}

impl TokenKind {
    /// Returns `true` if this token is an unquoted identifier matching `keyword` ASCII case-insensitively.
    #[must_use]
    pub fn is_keyword(&self, keyword: &str) -> bool {
        matches!(self, Self::Ident(s) if s.eq_ignore_ascii_case(keyword))
    }

    /// Returns a human-readable description for syntax error messages.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Ident(s) => format!("identifier `{s}`"),
            Self::BacktickIdent(s) => format!("backtick identifier `{s}`"),
            Self::DoubleQuotedIdent(s) => format!("quoted identifier \"{s}\""),
            Self::StringLit(s) => format!("string literal '{s}'"),
            Self::Number(NumberLiteral::Int(n)) => format!("integer `{n}`"),
            Self::Number(NumberLiteral::Float(s)) => format!("number `{s}`"),
            Self::IndexPattern(s) => format!("index pattern `{s}`"),
            Self::Eq => "`=`".to_owned(),
            Self::NotEq => "`!=`".to_owned(),
            Self::Lt => "`<`".to_owned(),
            Self::LtEq => "`<=`".to_owned(),
            Self::Gt => "`>`".to_owned(),
            Self::GtEq => "`>=`".to_owned(),
            Self::Plus => "`+`".to_owned(),
            Self::Minus => "`-`".to_owned(),
            Self::Star => "`*`".to_owned(),
            Self::Slash => "`/`".to_owned(),
            Self::Percent => "`%`".to_owned(),
            Self::Concat => "`||`".to_owned(),
            Self::LParen => "`(`".to_owned(),
            Self::RParen => "`)`".to_owned(),
            Self::LBracket => "`[`".to_owned(),
            Self::RBracket => "`]`".to_owned(),
            Self::Comma => "`,`".to_owned(),
            Self::Dot => "`.`".to_owned(),
            Self::Semicolon => "`;`".to_owned(),
            Self::Eof => "end of input".to_owned(),
        }
    }
}

/// Token paired with its 1-based start [`Span`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    /// Token variant and payload.
    pub kind: TokenKind,
    /// Starting source location.
    pub span: Span,
}

impl Token {
    /// Creates a new [`Token`].
    #[must_use]
    pub const fn new(kind: TokenKind, span: Span) -> Self {
        Self { kind, span }
    }
}

/// Stateful streaming lexer over a UTF-8 SQL input slice.
#[derive(Debug, Clone)]
pub struct Lexer<'a> {
    input: &'a str,
    offset: usize,
    line: u32,
    col: u32,
}

impl<'a> Lexer<'a> {
    /// Creates a new lexer starting at byte offset `0`, line `1`, column `1`.
    #[must_use]
    pub const fn new(input: &'a str) -> Self {
        Self {
            input,
            offset: 0,
            line: 1,
            col: 1,
        }
    }

    /// Returns the current source [`Span`].
    #[must_use]
    pub const fn span(&self) -> Span {
        Span::new(self.line, self.col, self.offset)
    }

    /// Returns the remaining unconsumed input slice.
    #[must_use]
    pub fn remaining(&self) -> &'a str {
        &self.input[self.offset..]
    }

    /// Returns the input text between two byte offsets, or an empty string for an invalid range.
    #[must_use]
    pub fn slice(&self, start: usize, end: usize) -> &'a str {
        self.input.get(start..end).unwrap_or("")
    }

    /// Restores the lexer cursor to a previously saved [`Span`].
    pub fn restore(&mut self, span: Span) {
        self.offset = span.offset;
        self.line = span.line;
        self.col = span.col;
    }

    /// Tokenizes the entire input into a `Vec<Token>` terminated by [`TokenKind::Eof`].
    pub fn tokenize_all(input: &'a str) -> Result<Vec<Token>, SqlError> {
        let mut lexer = Self::new(input);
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

    /// Advances past whitespace and SQL comments (`--` and `/* ... */`).
    pub fn skip_ws_and_comments(&mut self) -> Result<(), SqlError> {
        loop {
            let rest = self.remaining();
            if let Some(ch) = rest.chars().next() {
                if ch.is_whitespace() {
                    self.bump_char(ch);
                    continue;
                }
            } else {
                return Ok(());
            }

            if rest.starts_with("--") {
                self.bump_ascii_n(2);
                while let Some(ch) = self.peek_char() {
                    self.bump_char(ch);
                    if ch == '\n' {
                        break;
                    }
                }
                continue;
            }

            if rest.starts_with("/*") {
                let start = self.span();
                self.bump_ascii_n(2);
                let mut closed = false;
                while let Some(ch) = self.peek_char() {
                    if ch == '*' && self.remaining().starts_with("*/") {
                        self.bump_ascii_n(2);
                        closed = true;
                        break;
                    }
                    self.bump_char(ch);
                }
                if !closed {
                    return Err(SqlError::syntax_at("Unterminated block comment", start));
                }
                continue;
            }

            return Ok(());
        }
    }

    /// Scans the next standard SQL token.
    pub fn next_token(&mut self) -> Result<Token, SqlError> {
        self.skip_ws_and_comments()?;
        let start = self.span();
        let Some(ch) = self.peek_char() else {
            return Ok(Token::new(TokenKind::Eof, start));
        };

        let kind = match ch {
            '\'' => self.scan_single_quoted_string(start)?,
            '`' => self.scan_quoted_ident('`', start, true)?,
            '"' => self.scan_quoted_ident('"', start, false)?,
            '0'..='9' => self.scan_number(start)?,
            '=' => {
                self.bump_char(ch);
                TokenKind::Eq
            }
            '!' => {
                self.bump_char(ch);
                if self.peek_char() == Some('=') {
                    self.bump_char('=');
                    TokenKind::NotEq
                } else {
                    return Err(SqlError::syntax_at("Unexpected character `!`", start));
                }
            }
            '<' => {
                self.bump_char(ch);
                match self.peek_char() {
                    Some('=') => {
                        self.bump_char('=');
                        TokenKind::LtEq
                    }
                    Some('>') => {
                        self.bump_char('>');
                        TokenKind::NotEq
                    }
                    _ => TokenKind::Lt,
                }
            }
            '>' => {
                self.bump_char(ch);
                if self.peek_char() == Some('=') {
                    self.bump_char('=');
                    TokenKind::GtEq
                } else {
                    TokenKind::Gt
                }
            }
            '+' => {
                self.bump_char(ch);
                TokenKind::Plus
            }
            '-' => {
                self.bump_char(ch);
                TokenKind::Minus
            }
            '*' => {
                self.bump_char(ch);
                TokenKind::Star
            }
            '/' => {
                self.bump_char(ch);
                TokenKind::Slash
            }
            '%' => {
                self.bump_char(ch);
                TokenKind::Percent
            }
            '|' => {
                self.bump_char(ch);
                if self.peek_char() == Some('|') {
                    self.bump_char('|');
                    TokenKind::Concat
                } else {
                    return Err(SqlError::syntax_at(
                        "Unexpected character `|`; did you mean `||`?",
                        start,
                    ));
                }
            }
            '(' => {
                self.bump_char(ch);
                TokenKind::LParen
            }
            ')' => {
                self.bump_char(ch);
                TokenKind::RParen
            }
            '[' => {
                self.bump_char(ch);
                TokenKind::LBracket
            }
            ']' => {
                self.bump_char(ch);
                TokenKind::RBracket
            }
            ',' => {
                self.bump_char(ch);
                TokenKind::Comma
            }
            '.' => {
                self.bump_char(ch);
                TokenKind::Dot
            }
            ';' => {
                self.bump_char(ch);
                TokenKind::Semicolon
            }
            c if is_ident_start(c) => {
                let s = self.scan_ident_text();
                TokenKind::Ident(s)
            }
            other => {
                return Err(SqlError::syntax_at(
                    format!("Unexpected character `{other}`"),
                    start,
                ));
            }
        };

        Ok(Token::new(kind, start))
    }

    /// Scans an unquoted OpenSearch index pattern in `FROM` / `JOIN` / `SHOW` / `DESCRIBE` positions.
    ///
    /// Accepts letters, digits, `_`, `-`, `*`, `.`, and tightly joined `,` (e.g.
    /// `logs-2026-*`, `metrics-2026.01-*`, `a-b,c-d`, `my-index-01`).
    /// Quoted identifiers and string literals are returned as their respective tokens.
    pub fn next_index_pattern_token(&mut self) -> Result<Token, SqlError> {
        self.skip_ws_and_comments()?;
        let start = self.span();
        let Some(ch) = self.peek_char() else {
            return Ok(Token::new(TokenKind::Eof, start));
        };

        match ch {
            '`' => return Ok(Token::new(self.scan_quoted_ident('`', start, true)?, start)),
            '"' => {
                return Ok(Token::new(
                    self.scan_quoted_ident('"', start, false)?,
                    start,
                ));
            }
            '\'' => {
                return Ok(Token::new(self.scan_single_quoted_string(start)?, start));
            }
            '(' => {
                self.bump_char(ch);
                return Ok(Token::new(TokenKind::LParen, start));
            }
            c if is_index_pattern_start(c) || c == '<' => {}
            _ => return self.next_token(),
        }

        let start_offset = self.offset;
        let mut angle_depth: usize = 0;
        while let Some(c) = self.peek_char() {
            if angle_depth > 0 {
                if c == '\r' || c == '\n' {
                    return Err(SqlError::syntax_at(
                        "Unterminated date math index expression",
                        start,
                    ));
                }
                self.bump_char(c);
                if c == '<' {
                    angle_depth += 1;
                } else if c == '>' {
                    angle_depth -= 1;
                }
                continue;
            }
            if c == '<' {
                angle_depth = 1;
                self.bump_char(c);
            } else if is_index_pattern_char(c) {
                self.bump_char(c);
            } else if c == ',' {
                // Keep tightly joined comma-separated patterns (`a-b,c-d`, `a,-b`,
                // `<logs-{now/d}>,-<logs-{now-1d/d}>`) as one pattern.
                let mut look = self.remaining().chars().skip(1);
                let after = look.next();
                let after2 = look.next();
                let valid = after.is_some_and(|n| is_index_pattern_start(n) || n == '<')
                    || (after == Some('-')
                        && after2.is_some_and(|n| is_index_pattern_start(n) || n == '<'));
                if valid {
                    self.bump_char(c);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        if angle_depth > 0 {
            return Err(SqlError::syntax_at(
                "Unterminated date math index expression",
                start,
            ));
        }

        let text = self.input[start_offset..self.offset].to_owned();
        if text.is_empty() {
            return Err(SqlError::syntax_at("Expected index name or pattern", start));
        }

        Ok(Token::new(TokenKind::IndexPattern(text), start))
    }

    fn peek_char(&self) -> Option<char> {
        self.remaining().chars().next()
    }

    fn bump_char(&mut self, ch: char) {
        self.offset += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else if ch == '\r' {
            if self.remaining().starts_with('\n') {
                self.offset += 1;
            }
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
    }

    fn bump_ascii_n(&mut self, n: usize) {
        for _ in 0..n {
            if let Some(ch) = self.peek_char() {
                self.bump_char(ch);
            }
        }
    }

    fn scan_single_quoted_string(&mut self, start: Span) -> Result<TokenKind, SqlError> {
        self.bump_char('\'');
        let mut out = String::new();
        while let Some(ch) = self.peek_char() {
            if ch == '\'' {
                self.bump_char('\'');
                if self.peek_char() == Some('\'') {
                    self.bump_char('\'');
                    out.push('\'');
                } else {
                    return Ok(TokenKind::StringLit(out));
                }
            } else {
                self.bump_char(ch);
                out.push(ch);
            }
        }
        Err(SqlError::syntax_at(
            "Unterminated single-quoted string literal",
            start,
        ))
    }

    fn scan_quoted_ident(
        &mut self,
        quote: char,
        start: Span,
        is_backtick: bool,
    ) -> Result<TokenKind, SqlError> {
        self.bump_char(quote);
        let mut out = String::new();
        while let Some(ch) = self.peek_char() {
            if ch == quote {
                self.bump_char(quote);
                if self.peek_char() == Some(quote) {
                    self.bump_char(quote);
                    out.push(quote);
                } else if out.is_empty() {
                    return Err(SqlError::syntax_at("Empty quoted identifier", start));
                } else {
                    return Ok(if is_backtick {
                        TokenKind::BacktickIdent(out)
                    } else {
                        TokenKind::DoubleQuotedIdent(out)
                    });
                }
            } else {
                self.bump_char(ch);
                out.push(ch);
            }
        }
        let kind = if is_backtick {
            "backtick"
        } else {
            "double-quoted"
        };
        Err(SqlError::syntax_at(
            format!("Unterminated {kind} identifier"),
            start,
        ))
    }

    fn scan_ident_text(&mut self) -> String {
        let start = self.offset;
        while let Some(ch) = self.peek_char() {
            if is_ident_continue(ch) {
                self.bump_char(ch);
            } else {
                break;
            }
        }
        self.input[start..self.offset].to_owned()
    }

    fn scan_number(&mut self, start: Span) -> Result<TokenKind, SqlError> {
        let start_offset = self.offset;
        let mut is_float = false;

        while let Some(ch) = self.peek_char() {
            if ch.is_ascii_digit() {
                self.bump_char(ch);
            } else {
                break;
            }
        }

        if self.peek_char() == Some('.')
            && self
                .remaining()
                .chars()
                .nth(1)
                .is_some_and(|c| c.is_ascii_digit())
        {
            is_float = true;
            self.bump_char('.');
            while let Some(ch) = self.peek_char() {
                if ch.is_ascii_digit() {
                    self.bump_char(ch);
                } else {
                    break;
                }
            }
        }

        if matches!(self.peek_char(), Some('e' | 'E')) {
            is_float = true;
            self.bump_char('e');
            if matches!(self.peek_char(), Some('+' | '-')) {
                let sign = self.peek_char().unwrap_or('+');
                self.bump_char(sign);
            }
            let exp_start = self.offset;
            while let Some(ch) = self.peek_char() {
                if ch.is_ascii_digit() {
                    self.bump_char(ch);
                } else {
                    break;
                }
            }
            if self.offset == exp_start {
                return Err(SqlError::syntax_at(
                    "Invalid numeric literal exponent",
                    start,
                ));
            }
        }

        let raw = &self.input[start_offset..self.offset];
        if is_float {
            raw.parse::<f64>().map_err(|_| {
                SqlError::syntax_at(format!("Invalid floating-point literal `{raw}`"), start)
            })?;
            Ok(TokenKind::Number(NumberLiteral::Float(raw.to_owned())))
        } else {
            let val = raw.parse::<i64>().map_err(|_| {
                SqlError::syntax_at(format!("Integer literal `{raw}` out of range"), start)
            })?;
            Ok(TokenKind::Number(NumberLiteral::Int(val)))
        }
    }
}

fn is_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_' || ch == '@' || ch == '$'
}

fn is_ident_continue(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '@' || ch == '$'
}

fn is_index_pattern_start(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '*' || ch == '.'
}

fn is_index_pattern_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' || ch == '*' || ch == '.'
}
