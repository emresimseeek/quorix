//! Hand-written Painless lexer with OpenSearch-compatible diagnostics.

use crate::error::CompileError;
use crate::token::{Keyword, RegexLiteral, Span, Token, TokenKind};

/// Result of tokenizing a Painless source string.
pub type LexResult<T> = Result<T, CompileError>;

/// Streaming Painless lexer over a borrowed UTF-8 source string.
pub struct Lexer<'a> {
    source: &'a str,
    pos: usize,
    line: u32,
    col: u32,
    prev_ends_expression: bool,
    /// Whether the last token was a dot: a number that follows is a name.
    after_dot: bool,
}

impl<'a> Lexer<'a> {
    /// Creates a new lexer positioned at the start of `source`.
    #[must_use]
    pub fn new(source: &'a str) -> Self {
        Self {
            source,
            pos: 0,
            line: 1,
            col: 1,
            prev_ends_expression: false,
            after_dot: false,
        }
    }

    /// Tokenizes the entire source, including a trailing [`TokenKind::Eof`].
    pub fn tokenize(mut self) -> LexResult<Vec<Token>> {
        let mut tokens = Vec::new();
        loop {
            let token = self.next_token()?;
            let is_eof = matches!(token.kind, TokenKind::Eof);
            tokens.push(token);
            if is_eof {
                break;
            }
        }
        Ok(tokens)
    }

    /// Lexes the next token. Returns [`TokenKind::Eof`] at the end of input.
    pub fn next_token(&mut self) -> LexResult<Token> {
        self.skip_trivia()?;
        let start_pos = self.pos;
        let start_line = self.line;
        let start_col = self.col;

        let Some(c) = self.peek() else {
            return Ok(Token::new(
                TokenKind::Eof,
                Span::new(start_line, start_col, start_pos, 0),
            ));
        };

        let token = if is_ident_start(c) {
            self.lex_ident(start_pos, start_line, start_col)
        } else if self.after_dot && c.is_ascii_digit() {
            // `list.0`: only digits belong to the name.
            let digits = self.consume_digits(10)?;
            let value = self.parse_integer(&digits, 10, start_line, start_col, start_pos)?;
            Token::new(
                TokenKind::Int(value),
                Span::new(start_line, start_col, start_pos, self.pos - start_pos),
            )
        } else if c.is_ascii_digit()
            || (c == '.'
                && !self.prev_ends_expression
                && self.peek_next().is_some_and(|n| n.is_ascii_digit()))
        {
            self.lex_number(start_pos, start_line, start_col)?
        } else {
            match c {
                '\'' | '"' => self.lex_string(start_pos, start_line, start_col, c)?,
                '/' => {
                    if self.prev_ends_expression {
                        self.lex_slash_operator(start_pos, start_line, start_col)
                    } else {
                        self.lex_regex(start_pos, start_line, start_col)?
                    }
                }
                _ => self.lex_operator(start_pos, start_line, start_col)?,
            }
        };

        self.after_dot = matches!(token.kind, TokenKind::Dot | TokenKind::QuestionDot);
        self.prev_ends_expression = token.kind.ends_expression();
        Ok(token)
    }

    fn skip_trivia(&mut self) -> LexResult<()> {
        loop {
            while self.peek().is_some_and(char::is_whitespace) {
                self.bump();
            }
            if self.starts_with("//") {
                self.bump();
                self.bump();
                while let Some(c) = self.peek() {
                    if c == '\n' || c == '\r' {
                        break;
                    }
                    self.bump();
                }
                continue;
            }
            if self.starts_with("/*") {
                let start_pos = self.pos;
                let start_line = self.line;
                let start_col = self.col;
                self.bump();
                self.bump();
                let mut closed = false;
                while self.peek().is_some() {
                    if self.starts_with("*/") {
                        self.bump();
                        self.bump();
                        closed = true;
                        break;
                    }
                    self.bump();
                }
                if !closed {
                    return Err(self.error_range(
                        start_line,
                        start_col,
                        start_pos,
                        self.pos,
                        "unterminated block comment",
                    ));
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    fn lex_ident(&mut self, start_pos: usize, start_line: u32, start_col: u32) -> Token {
        let mut ident = String::new();
        while let Some(c) = self.peek() {
            if is_ident_continue(c) {
                self.bump();
                ident.push(c);
            } else {
                break;
            }
        }
        let kind = Keyword::from_ident(&ident).map_or(TokenKind::Ident(ident), TokenKind::Keyword);
        Token::new(
            kind,
            Span::new(start_line, start_col, start_pos, self.pos - start_pos),
        )
    }

    fn lex_string(
        &mut self,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
        quote: char,
    ) -> LexResult<Token> {
        self.bump(); // opening quote
        let mut value = String::new();
        loop {
            match self.peek() {
                None | Some('\n' | '\r') => {
                    return Err(self.error_range(
                        start_line,
                        start_col,
                        start_pos,
                        self.pos.max(start_pos + quote.len_utf8()),
                        "unterminated string literal",
                    ));
                }
                Some(c) if c == quote => {
                    self.bump();
                    break;
                }
                Some('\\') => {
                    let esc_pos = self.pos;
                    let esc_line = self.line;
                    let esc_col = self.col;
                    self.bump();
                    let Some(escaped) = self.peek() else {
                        return Err(self.error_range(
                            start_line,
                            start_col,
                            start_pos,
                            self.pos,
                            "unterminated string literal",
                        ));
                    };
                    match escaped {
                        'u' => {
                            self.bump();
                            let unit = self.read_hex4(esc_line, esc_col, esc_pos)?;
                            let code = if (0xD800..=0xDBFF).contains(&unit) {
                                if self.peek() == Some('\\') && self.peek_next() == Some('u') {
                                    let low_esc_line = self.line;
                                    let low_esc_col = self.col;
                                    let low_esc_pos = self.pos;
                                    self.bump();
                                    self.bump();
                                    let low =
                                        self.read_hex4(low_esc_line, low_esc_col, low_esc_pos)?;
                                    if !(0xDC00..=0xDFFF).contains(&low) {
                                        return Err(self.error_range(
                                            low_esc_line,
                                            low_esc_col,
                                            low_esc_pos,
                                            self.pos,
                                            "invalid unicode escape: expected low surrogate",
                                        ));
                                    }
                                    let combined = 0x10000
                                        + (((unit as u32) - 0xD800) << 10)
                                        + ((low as u32) - 0xDC00);
                                    char::from_u32(combined).ok_or_else(|| {
                                        self.error_range(
                                            esc_line,
                                            esc_col,
                                            esc_pos,
                                            self.pos,
                                            "invalid unicode escape surrogate pair",
                                        )
                                    })?
                                } else {
                                    return Err(self.error_range(
                                        esc_line,
                                        esc_col,
                                        esc_pos,
                                        self.pos,
                                        "invalid unicode escape: unpaired high surrogate",
                                    ));
                                }
                            } else if (0xDC00..=0xDFFF).contains(&unit) {
                                return Err(self.error_range(
                                    esc_line,
                                    esc_col,
                                    esc_pos,
                                    self.pos,
                                    "invalid unicode escape: unpaired low surrogate",
                                ));
                            } else {
                                char::from_u32(u32::from(unit)).ok_or_else(|| {
                                    self.error_range(
                                        esc_line,
                                        esc_col,
                                        esc_pos,
                                        self.pos,
                                        "invalid unicode escape",
                                    )
                                })?
                            };
                            value.push(code);
                        }
                        'b' => {
                            self.bump();
                            value.push('\u{0008}');
                        }
                        'f' => {
                            self.bump();
                            value.push('\u{000C}');
                        }
                        'n' => {
                            self.bump();
                            value.push('\n');
                        }
                        'r' => {
                            self.bump();
                            value.push('\r');
                        }
                        't' => {
                            self.bump();
                            value.push('\t');
                        }
                        '\\' => {
                            self.bump();
                            value.push('\\');
                        }
                        '\'' => {
                            self.bump();
                            value.push('\'');
                        }
                        '"' => {
                            self.bump();
                            value.push('"');
                        }
                        '0' => {
                            self.bump();
                            value.push('\0');
                        }
                        other => {
                            self.bump();
                            return Err(self.error_range(
                                esc_line,
                                esc_col,
                                esc_pos,
                                self.pos,
                                format!("invalid escape sequence '\\{other}'"),
                            ));
                        }
                    }
                }
                Some(c) => {
                    self.bump();
                    value.push(c);
                }
            }
        }
        Ok(Token::new(
            TokenKind::String(value),
            Span::new(start_line, start_col, start_pos, self.pos - start_pos),
        ))
    }

    fn read_hex4(&mut self, line: u32, col: u32, start_pos: usize) -> LexResult<u16> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            let Some(c) = self.peek() else {
                return Err(self.error_range(
                    line,
                    col,
                    start_pos,
                    self.pos,
                    "invalid unicode escape: expected four hex digits",
                ));
            };
            let Some(digit) = c.to_digit(16) else {
                return Err(self.error_range(
                    line,
                    col,
                    start_pos,
                    self.pos,
                    "invalid unicode escape: expected four hex digits",
                ));
            };
            self.bump();
            value = (value << 4) | digit as u16;
        }
        Ok(value)
    }

    fn lex_regex(&mut self, start_pos: usize, start_line: u32, start_col: u32) -> LexResult<Token> {
        self.bump(); // opening '/'
        let mut pattern = String::new();
        let mut in_class = false;
        loop {
            match self.peek() {
                None | Some('\n' | '\r') => {
                    return Err(self.error_range(
                        start_line,
                        start_col,
                        start_pos,
                        self.pos,
                        "unterminated regular expression literal",
                    ));
                }
                Some('\\') => {
                    self.bump();
                    pattern.push('\\');
                    match self.peek() {
                        Some(c) if c != '\n' && c != '\r' => {
                            self.bump();
                            pattern.push(c);
                        }
                        _ => {
                            return Err(self.error_range(
                                start_line,
                                start_col,
                                start_pos,
                                self.pos,
                                "unterminated regular expression literal",
                            ));
                        }
                    }
                }
                Some('[') => {
                    in_class = true;
                    self.bump();
                    pattern.push('[');
                }
                Some(']') => {
                    in_class = false;
                    self.bump();
                    pattern.push(']');
                }
                Some('/') if !in_class => {
                    self.bump();
                    break;
                }
                Some(c) => {
                    self.bump();
                    pattern.push(c);
                }
            }
        }
        let mut flags = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_alphabetic() {
                self.bump();
                flags.push(c);
            } else {
                break;
            }
        }
        Ok(Token::new(
            TokenKind::Regex(RegexLiteral::new(pattern, flags)),
            Span::new(start_line, start_col, start_pos, self.pos - start_pos),
        ))
    }

    fn lex_slash_operator(&mut self, start_pos: usize, start_line: u32, start_col: u32) -> Token {
        self.bump(); // '/'
        if self.peek() == Some('=') {
            self.bump();
            Token::new(
                TokenKind::SlashEq,
                Span::new(start_line, start_col, start_pos, self.pos - start_pos),
            )
        } else {
            Token::new(
                TokenKind::Slash,
                Span::new(start_line, start_col, start_pos, self.pos - start_pos),
            )
        }
    }

    #[allow(clippy::too_many_lines)]
    fn lex_operator(
        &mut self,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> LexResult<Token> {
        let c = self.peek().expect("checked before operator dispatch");
        let kind = match c {
            '!' => {
                if self.starts_with("!~") {
                    return Err(self.error_range(
                        start_line,
                        start_col,
                        start_pos,
                        start_pos + 2,
                        "unexpected token ['!~']: the '!~' operator does not exist in Painless (use '=~' for find or '==~' for full match)",
                    ));
                }
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    if self.peek() == Some('=') {
                        self.bump();
                        TokenKind::BangEqEq
                    } else {
                        TokenKind::BangEq
                    }
                } else {
                    TokenKind::Bang
                }
            }
            '=' => {
                if self.starts_with("==~") {
                    self.bump();
                    self.bump();
                    self.bump();
                    TokenKind::FullMatch
                } else if self.starts_with("===") {
                    self.bump();
                    self.bump();
                    self.bump();
                    TokenKind::EqEqEq
                } else if self.peek_next() == Some('=') {
                    self.bump();
                    self.bump();
                    TokenKind::EqEq
                } else if self.peek_next() == Some('~') {
                    self.bump();
                    self.bump();
                    TokenKind::Match
                } else {
                    self.bump();
                    TokenKind::Eq
                }
            }
            '+' => {
                self.bump();
                match self.peek() {
                    Some('+') => {
                        self.bump();
                        TokenKind::PlusPlus
                    }
                    Some('=') => {
                        self.bump();
                        TokenKind::PlusEq
                    }
                    _ => TokenKind::Plus,
                }
            }
            '-' => {
                self.bump();
                match self.peek() {
                    Some('-') => {
                        self.bump();
                        TokenKind::MinusMinus
                    }
                    Some('=') => {
                        self.bump();
                        TokenKind::MinusEq
                    }
                    Some('>') => {
                        self.bump();
                        TokenKind::Arrow
                    }
                    _ => TokenKind::Minus,
                }
            }
            '*' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::StarEq
                } else {
                    TokenKind::Star
                }
            }
            '%' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::PercentEq
                } else {
                    TokenKind::Percent
                }
            }
            '&' => {
                self.bump();
                match self.peek() {
                    Some('&') => {
                        self.bump();
                        TokenKind::AmpAmp
                    }
                    Some('=') => {
                        self.bump();
                        TokenKind::AmpEq
                    }
                    _ => TokenKind::Amp,
                }
            }
            '|' => {
                self.bump();
                match self.peek() {
                    Some('|') => {
                        self.bump();
                        TokenKind::PipePipe
                    }
                    Some('=') => {
                        self.bump();
                        TokenKind::PipeEq
                    }
                    _ => TokenKind::Pipe,
                }
            }
            '^' => {
                self.bump();
                if self.peek() == Some('=') {
                    self.bump();
                    TokenKind::CaretEq
                } else {
                    TokenKind::Caret
                }
            }
            '~' => {
                self.bump();
                TokenKind::Tilde
            }
            '<' => {
                self.bump();
                match self.peek() {
                    Some('<') => {
                        self.bump();
                        if self.peek() == Some('=') {
                            self.bump();
                            TokenKind::ShlEq
                        } else {
                            TokenKind::Shl
                        }
                    }
                    Some('=') => {
                        self.bump();
                        TokenKind::Le
                    }
                    _ => TokenKind::Lt,
                }
            }
            '>' => {
                self.bump();
                match self.peek() {
                    Some('>') => {
                        self.bump();
                        match self.peek() {
                            Some('>') => {
                                self.bump();
                                if self.peek() == Some('=') {
                                    self.bump();
                                    TokenKind::UShrEq
                                } else {
                                    TokenKind::UShr
                                }
                            }
                            Some('=') => {
                                self.bump();
                                TokenKind::ShrEq
                            }
                            _ => TokenKind::Shr,
                        }
                    }
                    Some('=') => {
                        self.bump();
                        TokenKind::Ge
                    }
                    _ => TokenKind::Gt,
                }
            }
            '?' => {
                self.bump();
                match self.peek() {
                    Some('.') => {
                        self.bump();
                        TokenKind::QuestionDot
                    }
                    Some(':') => {
                        self.bump();
                        TokenKind::QuestionColon
                    }
                    _ => TokenKind::Question,
                }
            }
            ':' => {
                self.bump();
                if self.peek() == Some(':') {
                    self.bump();
                    TokenKind::ColonColon
                } else {
                    TokenKind::Colon
                }
            }
            '.' => {
                self.bump();
                TokenKind::Dot
            }
            ',' => {
                self.bump();
                TokenKind::Comma
            }
            ';' => {
                self.bump();
                TokenKind::Semicolon
            }
            '(' => {
                self.bump();
                TokenKind::LParen
            }
            ')' => {
                self.bump();
                TokenKind::RParen
            }
            '[' => {
                self.bump();
                TokenKind::LBracket
            }
            ']' => {
                self.bump();
                TokenKind::RBracket
            }
            '{' => {
                self.bump();
                TokenKind::LBrace
            }
            '}' => {
                self.bump();
                TokenKind::RBrace
            }
            '@' => {
                self.bump();
                TokenKind::At
            }
            other => {
                let len = other.len_utf8();
                return Err(self.error_range(
                    start_line,
                    start_col,
                    start_pos,
                    start_pos + len,
                    format!("unexpected character '{other}'"),
                ));
            }
        };
        Ok(Token::new(
            kind,
            Span::new(start_line, start_col, start_pos, self.pos - start_pos),
        ))
    }

    #[allow(clippy::too_many_lines)]
    fn lex_number(
        &mut self,
        start_pos: usize,
        start_line: u32,
        start_col: u32,
    ) -> LexResult<Token> {
        let span = |end: usize| Span::new(start_line, start_col, start_pos, end - start_pos);

        // Floating literal beginning with a leading dot: `.5`.
        if self.peek() == Some('.') {
            self.bump();
            let _frac = self.consume_digits(10)?;
            let mut saw_exponent = false;
            if matches!(self.peek(), Some('e' | 'E')) {
                self.consume_exponent(start_line, start_col, start_pos)?;
                saw_exponent = true;
            }
            let _ = saw_exponent;
            let suffix = self.consume_float_suffix();
            self.reject_numeric_trailing(start_line, start_col, start_pos)?;
            let raw = self.raw_without_underscores(start_pos);
            let kind = self.finish_float_kind(&raw, suffix, start_line, start_col, start_pos)?;
            return Ok(Token::new(kind, span(self.pos)));
        }

        // Prefixed integer literals: hex and binary.
        if self.starts_with("0x") || self.starts_with("0X") {
            self.bump();
            self.bump();
            let digits =
                self.consume_required_digits(16, start_line, start_col, start_pos, "hexadecimal")?;
            let long = self.consume_long_suffix();
            self.reject_numeric_trailing(start_line, start_col, start_pos)?;
            let value = self.parse_integer(&digits, 16, start_line, start_col, start_pos)?;
            let kind = if long {
                TokenKind::Long(value)
            } else if i32::try_from(value).is_ok() {
                TokenKind::Int(value)
            } else {
                TokenKind::Long(value)
            };
            return Ok(Token::new(kind, span(self.pos)));
        }
        if self.starts_with("0b") || self.starts_with("0B") {
            self.bump();
            self.bump();
            let digits =
                self.consume_required_digits(2, start_line, start_col, start_pos, "binary")?;
            let long = self.consume_long_suffix();
            self.reject_numeric_trailing(start_line, start_col, start_pos)?;
            let value = self.parse_integer(&digits, 2, start_line, start_col, start_pos)?;
            let kind = if long {
                TokenKind::Long(value)
            } else if i32::try_from(value).is_ok() {
                TokenKind::Int(value)
            } else {
                TokenKind::Long(value)
            };
            return Ok(Token::new(kind, span(self.pos)));
        }

        // Octal literal: leading zero followed by another decimal digit.
        if self.peek() == Some('0') && self.peek_next().is_some_and(|c| c.is_ascii_digit()) {
            let octal_start = self.pos;
            self.bump(); // leading zero
            if matches!(self.peek(), Some('8' | '9')) {
                return Err(self.error_range(
                    start_line,
                    start_col,
                    start_pos,
                    self.pos + 1,
                    "invalid digit in octal literal",
                ));
            }
            let rest = self.consume_digits(8)?;
            if let Some(c) = self.peek()
                && c.is_ascii_digit()
            {
                return Err(self.error_range(
                    start_line,
                    start_col,
                    start_pos,
                    self.pos + c.len_utf8(),
                    "invalid digit in octal literal",
                ));
            }
            let _ = octal_start;
            let long = self.consume_long_suffix();
            self.reject_numeric_trailing(start_line, start_col, start_pos)?;
            let value = self.parse_integer(&rest, 8, start_line, start_col, start_pos)?;
            let kind = if long {
                TokenKind::Long(value)
            } else if i32::try_from(value).is_ok() {
                TokenKind::Int(value)
            } else {
                TokenKind::Long(value)
            };
            return Ok(Token::new(kind, span(self.pos)));
        }

        // Decimal integer / floating literal.
        let _whole =
            self.consume_required_digits(10, start_line, start_col, start_pos, "decimal")?;
        let mut is_float = false;
        if self.peek() == Some('.') && !self.peek_next().is_some_and(is_ident_start) {
            self.bump();
            is_float = true;
            if self.peek().is_some_and(|c| c.is_ascii_digit() || c == '_') {
                let _frac = self.consume_digits(10)?;
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.consume_exponent(start_line, start_col, start_pos)?;
            is_float = true;
        }

        if is_float || matches!(self.peek(), Some('f' | 'F' | 'd' | 'D')) {
            let suffix = self.consume_float_suffix();
            self.reject_numeric_trailing(start_line, start_col, start_pos)?;
            let raw = self.raw_without_underscores(start_pos);
            let kind = self.finish_float_kind(&raw, suffix, start_line, start_col, start_pos)?;
            return Ok(Token::new(kind, span(self.pos)));
        }

        let long = self.consume_long_suffix();
        self.reject_numeric_trailing(start_line, start_col, start_pos)?;
        let raw = self.raw_without_underscores(start_pos);
        let cleaned = raw.trim_end_matches(['l', 'L']);
        let value = self.parse_integer(cleaned, 10, start_line, start_col, start_pos)?;
        let kind = if long {
            TokenKind::Long(value)
        } else if i32::try_from(value).is_ok() {
            TokenKind::Int(value)
        } else {
            TokenKind::Long(value)
        };
        Ok(Token::new(kind, span(self.pos)))
    }

    fn consume_digits(&mut self, radix: u32) -> LexResult<String> {
        let mut out = String::new();
        let mut prev_was_digit = false;
        while let Some(c) = self.peek() {
            if c == '_' {
                if !prev_was_digit || !self.peek_next().is_some_and(|n| n.is_digit(radix)) {
                    return Err(self.error_here("illegal underscore in numeric literal"));
                }
                self.bump();
                prev_was_digit = false;
            } else if c.is_digit(radix) {
                self.bump();
                out.push(c);
                prev_was_digit = true;
            } else {
                break;
            }
        }
        Ok(out)
    }

    fn consume_required_digits(
        &mut self,
        radix: u32,
        start_line: u32,
        start_col: u32,
        start_pos: usize,
        kind: &str,
    ) -> LexResult<String> {
        let digits = self.consume_digits(radix)?;
        if digits.is_empty() {
            return Err(self.error_range(
                start_line,
                start_col,
                start_pos,
                self.pos.max(start_pos + 1),
                format!("invalid {kind} literal: expected digits"),
            ));
        }
        Ok(digits)
    }

    fn consume_exponent(
        &mut self,
        start_line: u32,
        start_col: u32,
        start_pos: usize,
    ) -> LexResult<()> {
        self.bump(); // e/E
        if matches!(self.peek(), Some('+' | '-')) {
            self.bump();
        }
        let digits = self.consume_digits(10)?;
        if digits.is_empty() {
            return Err(self.error_range(
                start_line,
                start_col,
                start_pos,
                self.pos.max(start_pos + 1),
                "invalid floating-point literal: expected exponent digits",
            ));
        }
        Ok(())
    }

    fn consume_long_suffix(&mut self) -> bool {
        if matches!(self.peek(), Some('l' | 'L')) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn consume_float_suffix(&mut self) -> Option<char> {
        match self.peek() {
            Some(c @ ('f' | 'F' | 'd' | 'D' | 'l' | 'L')) => {
                self.bump();
                Some(c)
            }
            _ => None,
        }
    }

    fn reject_numeric_trailing(
        &self,
        start_line: u32,
        start_col: u32,
        start_pos: usize,
    ) -> LexResult<()> {
        if let Some(c) = self.peek()
            && (is_ident_start(c) || c.is_ascii_digit())
        {
            return Err(self.error_range(
                start_line,
                start_col,
                start_pos,
                self.pos + c.len_utf8(),
                format!("invalid numeric literal: unexpected character '{c}'"),
            ));
        }
        Ok(())
    }

    fn finish_float_kind(
        &self,
        raw: &str,
        suffix: Option<char>,
        start_line: u32,
        start_col: u32,
        start_pos: usize,
    ) -> LexResult<TokenKind> {
        let cleaned = raw.trim_end_matches(['f', 'F', 'd', 'D', 'l', 'L']);
        match suffix {
            Some('l' | 'L') => Err(self.error_range(
                start_line,
                start_col,
                start_pos,
                self.pos,
                "invalid suffix 'L' on floating-point literal",
            )),
            Some('f' | 'F') => {
                let value: f32 = cleaned.parse().map_err(|_| {
                    self.error_range(
                        start_line,
                        start_col,
                        start_pos,
                        self.pos,
                        "invalid floating-point literal",
                    )
                })?;
                if !value.is_finite() {
                    return Err(self.error_range(
                        start_line,
                        start_col,
                        start_pos,
                        self.pos,
                        "floating-point literal out of range",
                    ));
                }
                Ok(TokenKind::Float(f64::from(value)))
            }
            _ => {
                let value: f64 = cleaned.parse().map_err(|_| {
                    self.error_range(
                        start_line,
                        start_col,
                        start_pos,
                        self.pos,
                        "invalid floating-point literal",
                    )
                })?;
                if !value.is_finite() {
                    return Err(self.error_range(
                        start_line,
                        start_col,
                        start_pos,
                        self.pos,
                        "floating-point literal out of range",
                    ));
                }
                Ok(TokenKind::Double(value))
            }
        }
    }

    fn parse_integer(
        &self,
        digits: &str,
        radix: u32,
        start_line: u32,
        start_col: u32,
        start_pos: usize,
    ) -> LexResult<i64> {
        i64::from_str_radix(digits, radix).map_err(|_| {
            self.error_range(
                start_line,
                start_col,
                start_pos,
                self.pos,
                "integer literal out of range",
            )
        })
    }

    fn raw_without_underscores(&self, start_pos: usize) -> String {
        self.source[start_pos..self.pos]
            .chars()
            .filter(|c| *c != '_')
            .collect()
    }

    fn starts_with(&self, prefix: &str) -> bool {
        self.source[self.pos..].starts_with(prefix)
    }

    fn peek(&self) -> Option<char> {
        self.source[self.pos..].chars().next()
    }

    fn peek_next(&self) -> Option<char> {
        let mut chars = self.source[self.pos..].chars();
        chars.next()?;
        chars.next()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        if c == '\n' {
            self.line += 1;
            self.col = 1;
        } else if c == '\r' {
            if !self.starts_with("\n") {
                self.line += 1;
                self.col = 1;
            }
        } else {
            self.col += 1;
        }
        Some(c)
    }

    fn error_here(&self, reason: impl Into<String>) -> CompileError {
        let next_len = self.peek().map_or(0, char::len_utf8);
        self.error_range(self.line, self.col, self.pos, self.pos + next_len, reason)
    }

    fn error_range(
        &self,
        line: u32,
        col: u32,
        position: usize,
        end_pos: usize,
        reason: impl Into<String>,
    ) -> CompileError {
        let source_len = self.source.len();
        let position = position.min(source_len);
        let line_end = self.source[position..]
            .find(['\n', '\r'])
            .map_or(source_len, |offset| position + offset);
        let mut end = end_pos.max(position).min(line_end).min(source_len);
        while end > position && !self.source.is_char_boundary(end) {
            end -= 1;
        }
        let snippet = if end > position {
            self.source[position..end].to_owned()
        } else if position < source_len {
            let len = self.source[position..]
                .chars()
                .next()
                .map_or(0, char::len_utf8);
            self.source[position..position + len].to_owned()
        } else {
            "<eof>".to_owned()
        };
        CompileError::new(line, col, position, reason, snippet)
    }
}

fn is_ident_start(c: char) -> bool {
    c == '_' || c == '$' || c.is_alphabetic()
}

fn is_ident_continue(c: char) -> bool {
    c == '_' || c == '$' || c.is_alphanumeric()
}

/// Tokenizes a Painless source string into all tokens, including trailing EOF.
pub fn lex(source: &str) -> LexResult<Vec<Token>> {
    Lexer::new(source).tokenize()
}

/// Alias for [`lex`].
pub fn tokenize(source: &str) -> LexResult<Vec<Token>> {
    lex(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(source: &str) -> Vec<TokenKind> {
        lex(source)
            .expect("lexing should succeed")
            .into_iter()
            .map(|t| t.kind)
            .collect()
    }

    #[test]
    fn tokenizes_numeric_literals_with_radix_and_suffixes() {
        let tokens = kinds("42 7L 0xff 0b1010 077 1_000 3.14f 2.5d 1e3 1_0.2_5e+2");
        assert_eq!(tokens[0], TokenKind::Int(42));
        assert_eq!(tokens[1], TokenKind::Long(7));
        assert_eq!(tokens[2], TokenKind::Int(255));
        assert_eq!(tokens[3], TokenKind::Int(10));
        assert_eq!(tokens[4], TokenKind::Int(63));
        assert_eq!(tokens[5], TokenKind::Int(1000));
        assert_eq!(tokens[6], TokenKind::Float(3.140000104904175));
        assert_eq!(tokens[7], TokenKind::Double(2.5));
        assert_eq!(tokens[8], TokenKind::Double(1000.0));
        assert_eq!(tokens[9], TokenKind::Double(1025.0));
        assert_eq!(tokens[10], TokenKind::Eof);
        assert_eq!(kinds(".5")[0], TokenKind::Double(0.5));

        let suffix_tokens = kinds("1f 2F 3d 4D 5L 6l 7.0F 8e2d");
        assert_eq!(suffix_tokens[0], TokenKind::Float(1.0));
        assert_eq!(suffix_tokens[1], TokenKind::Float(2.0));
        assert_eq!(suffix_tokens[2], TokenKind::Double(3.0));
        assert_eq!(suffix_tokens[3], TokenKind::Double(4.0));
        assert_eq!(suffix_tokens[4], TokenKind::Long(5));
        assert_eq!(suffix_tokens[5], TokenKind::Long(6));
        assert_eq!(suffix_tokens[6], TokenKind::Float(7.0));
        assert_eq!(suffix_tokens[7], TokenKind::Double(800.0));
    }

    #[test]
    fn rejects_invalid_numeric_literals() {
        for source in ["0x", "0b2", "08", "1e", "1__2", "1_", "0x1g"] {
            let err = lex(source).expect_err("must fail");
            assert!(!err.reason.is_empty(), "missing reason for {source}");
            assert!(err.line >= 1 && err.col >= 1);
        }
    }

    #[test]
    fn tokenizes_strings_and_unicode_escapes() {
        let tokens = kinds(r#""hello\nworld" 'it\u0027s\tok' "\u0130\uD83D\uDE00""#);
        assert_eq!(tokens[0], TokenKind::String("hello\nworld".to_owned()));
        assert_eq!(tokens[1], TokenKind::String("it's\tok".to_owned()));
        assert_eq!(tokens[2], TokenKind::String("İ😀".to_owned()));
    }

    #[test]
    fn errors_on_bad_strings() {
        for source in [
            r#""unterminated"#,
            r#"'unterminated"#,
            r#""bad \q escape""#,
            r#""\u12""#,
        ] {
            let err = lex(source).expect_err("must fail");
            assert!(!err.snippet.is_empty(), "missing snippet for {source}");
        }
    }

    #[test]
    fn disambiguates_regex_literals_from_division() {
        let tokens = kinds("a / b / 2; def p = /foo[\\/]bar/i; return p ==~ /x/;");
        assert_eq!(tokens[1], TokenKind::Slash);
        assert_eq!(tokens[3], TokenKind::Slash);
        assert!(tokens.iter().any(
            |kind| matches!(kind, TokenKind::Regex(r) if r.pattern == "foo[\\/]bar" && r.flags == "i")
        ));
        assert!(tokens.contains(&TokenKind::FullMatch));
        assert!(
            tokens
                .iter()
                .any(|kind| matches!(kind, TokenKind::Regex(r) if r.pattern == "x"))
        );
    }

    #[test]
    fn rejects_not_match_operator() {
        let err = lex("doc['x'].value !~ 'y'").expect_err("!~ must be rejected");
        assert_eq!(err.line, 1);
        assert_eq!(err.col, 16);
        assert_eq!(err.position, 15);
        assert_eq!(err.snippet, "!~");
        assert!(err.reason.contains("!~"));
        assert!(err.reason.contains("=~"));
    }

    #[test]
    fn tracks_multiline_spans() {
        let tokens = lex("def\n  x = 1;").expect("lex");
        assert_eq!((tokens[0].span.line, tokens[0].span.col), (1, 1));
        assert_eq!((tokens[1].span.line, tokens[1].span.col), (2, 3));
        let err = lex("x\n  !~ y").expect_err("!~ error");
        assert_eq!(err.line, 2);
        assert_eq!(err.col, 3);
        assert_eq!(err.position, 4);
        assert_eq!(err.snippet, "!~");
    }

    #[test]
    fn tokenizes_all_operators() {
        let cases = [
            ("a =~ b", TokenKind::Match),
            ("a ==~ b", TokenKind::FullMatch),
            ("a == b", TokenKind::EqEq),
            ("a != b", TokenKind::BangEq),
            ("a === b", TokenKind::EqEqEq),
            ("a !== b", TokenKind::BangEqEq),
            ("a?.b", TokenKind::QuestionDot),
            ("a ?: b", TokenKind::QuestionColon),
            ("a::b", TokenKind::ColonColon),
            ("x -> x", TokenKind::Arrow),
            ("a << b", TokenKind::Shl),
            ("a >> b", TokenKind::Shr),
            ("a >>> b", TokenKind::UShr),
            ("a++", TokenKind::PlusPlus),
            ("a--", TokenKind::MinusMinus),
            ("a += b", TokenKind::PlusEq),
            ("a -= b", TokenKind::MinusEq),
            ("a *= b", TokenKind::StarEq),
            ("a /= b", TokenKind::SlashEq),
            ("a %= b", TokenKind::PercentEq),
            ("a &= b", TokenKind::AmpEq),
            ("a |= b", TokenKind::PipeEq),
            ("a ^= b", TokenKind::CaretEq),
            ("a <<= b", TokenKind::ShlEq),
            ("a >>= b", TokenKind::ShrEq),
            ("a >>>= b", TokenKind::UShrEq),
            ("!a", TokenKind::Bang),
            ("~a", TokenKind::Tilde),
        ];
        for (source, expected) in cases {
            let tokens = kinds(source);
            assert!(
                tokens.contains(&expected),
                "{source} did not produce {expected:?}: {tokens:?}"
            );
        }
    }

    #[test]
    fn rejects_unclosed_regex_and_comment() {
        let regex_err = lex("def x = /abc").expect_err("unterminated regex");
        assert!(regex_err.reason.contains("regular expression"));
        let comment_err = lex("/* unclosed").expect_err("unterminated comment");
        assert!(comment_err.reason.contains("block comment"));
        let newline_regex = lex("def x = /abc\n;").expect_err("newline in regex");
        assert!(newline_regex.reason.contains("regular expression"));
    }
}
