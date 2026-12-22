//! Painless token kinds, spans, keywords, and regex literal payloads.

/// A source location and byte length shared by tokens and AST nodes.
///
/// `line` and `col` are 1-based; `position` and `length` are byte offsets into
/// the original UTF-8 source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Span {
    /// 1-based line number.
    pub line: u32,
    /// 1-based column number (Unicode scalar values).
    pub col: u32,
    /// 0-based byte offset into the source.
    pub position: usize,
    /// Byte length of the span.
    pub length: usize,
}

impl Span {
    /// Creates a span from explicit components.
    #[must_use]
    pub const fn new(line: u32, col: u32, position: usize, length: usize) -> Self {
        Self {
            line,
            col,
            position,
            length,
        }
    }

    /// Returns a zero-width span at the same start location.
    #[must_use]
    pub const fn point(self) -> Self {
        Self {
            line: self.line,
            col: self.col,
            position: self.position,
            length: 0,
        }
    }

    /// Returns the exclusive end byte offset of this span.
    #[must_use]
    pub const fn end(self) -> usize {
        self.position + self.length
    }

    /// Returns the byte length of this span.
    #[must_use]
    pub const fn len(self) -> usize {
        self.length
    }

    /// Returns `true` when this span has zero byte length.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.length == 0
    }

    /// Merges two spans, taking the start from `self` and the end from `other`.
    #[must_use]
    pub fn merge(self, other: Self) -> Self {
        let end = self.end().max(other.end());
        Self {
            line: self.line,
            col: self.col,
            position: self.position,
            length: end.saturating_sub(self.position),
        }
    }
}

/// A regular-expression literal payload (`/pattern/flags`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RegexLiteral {
    /// Raw regex pattern between the delimiters.
    pub pattern: String,
    /// Raw flag characters following the closing delimiter.
    pub flags: String,
}

impl RegexLiteral {
    /// Creates a regex literal payload.
    #[must_use]
    pub fn new(pattern: impl Into<String>, flags: impl Into<String>) -> Self {
        Self {
            pattern: pattern.into(),
            flags: flags.into(),
        }
    }
}

/// Painless reserved keywords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Keyword {
    If,
    Else,
    For,
    In,
    While,
    Do,
    Try,
    Catch,
    Finally,
    Throw,
    Return,
    Break,
    Continue,
    New,
    InstanceOf,
    Def,
    Boolean,
    Byte,
    Char,
    Short,
    Int,
    Long,
    Float,
    Double,
    Void,
    True,
    False,
    Null,
    This,
    Super,
    Static,
    Final,
    Const,
    Goto,
    Class,
}

impl Keyword {
    /// Resolves an identifier spelling to a Painless keyword.
    #[must_use]
    pub fn from_ident(ident: &str) -> Option<Self> {
        Some(match ident {
            "if" => Self::If,
            "else" => Self::Else,
            "for" => Self::For,
            "in" => Self::In,
            "while" => Self::While,
            "do" => Self::Do,
            "try" => Self::Try,
            "catch" => Self::Catch,
            "finally" => Self::Finally,
            "throw" => Self::Throw,
            "return" => Self::Return,
            "break" => Self::Break,
            "continue" => Self::Continue,
            "new" => Self::New,
            "instanceof" => Self::InstanceOf,
            "def" => Self::Def,
            "boolean" => Self::Boolean,
            "byte" => Self::Byte,
            "char" => Self::Char,
            "short" => Self::Short,
            "int" => Self::Int,
            "long" => Self::Long,
            "float" => Self::Float,
            "double" => Self::Double,
            "void" => Self::Void,
            "true" => Self::True,
            "false" => Self::False,
            "null" => Self::Null,
            "this" => Self::This,
            "super" => Self::Super,
            "static" => Self::Static,
            "final" => Self::Final,
            "const" => Self::Const,
            "goto" => Self::Goto,
            "class" => Self::Class,
            _ => return None,
        })
    }

    /// Returns the canonical source spelling of this keyword.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::If => "if",
            Self::Else => "else",
            Self::For => "for",
            Self::In => "in",
            Self::While => "while",
            Self::Do => "do",
            Self::Try => "try",
            Self::Catch => "catch",
            Self::Finally => "finally",
            Self::Throw => "throw",
            Self::Return => "return",
            Self::Break => "break",
            Self::Continue => "continue",
            Self::New => "new",
            Self::InstanceOf => "instanceof",
            Self::Def => "def",
            Self::Boolean => "boolean",
            Self::Byte => "byte",
            Self::Char => "char",
            Self::Short => "short",
            Self::Int => "int",
            Self::Long => "long",
            Self::Float => "float",
            Self::Double => "double",
            Self::Void => "void",
            Self::True => "true",
            Self::False => "false",
            Self::Null => "null",
            Self::This => "this",
            Self::Super => "super",
            Self::Static => "static",
            Self::Final => "final",
            Self::Const => "const",
            Self::Goto => "goto",
            Self::Class => "class",
        }
    }

    /// Returns `true` for primitive type keywords.
    #[must_use]
    pub const fn is_primitive(self) -> bool {
        matches!(
            self,
            Self::Boolean
                | Self::Byte
                | Self::Char
                | Self::Short
                | Self::Int
                | Self::Long
                | Self::Float
                | Self::Double
                | Self::Void
        )
    }

    /// Returns `true` for keywords that can begin a type reference.
    #[must_use]
    pub const fn is_type_keyword(self) -> bool {
        matches!(self, Self::Def | Self::Void) || self.is_primitive()
    }

    /// Returns `true` when a token of this keyword can end an expression
    /// (used to disambiguate `/regex/` from division).
    #[must_use]
    pub const fn ends_expression(self) -> bool {
        matches!(
            self,
            Self::True | Self::False | Self::Null | Self::This | Self::Super
        )
    }
}

/// All Painless token kinds.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    /// Decimal, hex, octal, or binary integer literal without `L` suffix.
    Int(i64),
    /// Integer literal with `L`/`l` suffix (or a value exceeding `i32`).
    Long(i64),
    /// Single-precision floating-point literal (`f`/`F` suffix).
    Float(f64),
    /// Double-precision floating-point literal.
    Double(f64),
    /// Single- or double-quoted string literal with escapes decoded.
    String(String),
    /// Regular-expression literal `/pattern/flags`.
    Regex(RegexLiteral),
    /// Identifier spelling.
    Ident(String),
    /// Reserved keyword.
    Keyword(Keyword),

    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/` (division)
    Slash,
    /// `%`
    Percent,
    /// `++`
    PlusPlus,
    /// `--`
    MinusMinus,
    /// `+=`
    PlusEq,
    /// `-=`
    MinusEq,
    /// `*=`
    StarEq,
    /// `/=`
    SlashEq,
    /// `%=`
    PercentEq,
    /// `&=`
    AmpEq,
    /// `|=`
    PipeEq,
    /// `^=`
    CaretEq,
    /// `<<=`
    ShlEq,
    /// `>>=`
    ShrEq,
    /// `>>>=`
    UShrEq,

    /// `=`
    Eq,
    /// `==`
    EqEq,
    /// `===` (reference equality)
    EqEqEq,
    /// `!=`
    BangEq,
    /// `!==` (reference inequality)
    BangEqEq,
    /// `=~` (regex find)
    Match,
    /// `==~` (regex full match)
    FullMatch,

    /// `<`
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `&&`
    AmpAmp,
    /// `||`
    PipePipe,
    /// `!`
    Bang,
    /// `&`
    Amp,
    /// `|`
    Pipe,
    /// `^`
    Caret,
    /// `~`
    Tilde,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
    /// `>>>`
    UShr,

    /// `?`
    Question,
    /// `?.` (null-safe navigation)
    QuestionDot,
    /// `?:` (Elvis operator)
    QuestionColon,
    /// `::` (method reference)
    ColonColon,
    /// `->` (lambda arrow)
    Arrow,

    /// `.`
    Dot,
    /// `,`
    Comma,
    /// `;`
    Semicolon,
    /// `:`
    Colon,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `@`
    At,
    /// End of input.
    Eof,
}

impl TokenKind {
    /// Returns `true` if this token can end an expression operand, meaning a
    /// following `/` is division rather than the start of a regex literal.
    #[must_use]
    pub fn ends_expression(&self) -> bool {
        match self {
            Self::Int(_)
            | Self::Long(_)
            | Self::Float(_)
            | Self::Double(_)
            | Self::String(_)
            | Self::Regex(_)
            | Self::Ident(_)
            | Self::RParen
            | Self::RBracket
            | Self::RBrace
            | Self::PlusPlus
            | Self::MinusMinus => true,
            Self::Keyword(keyword) => keyword.ends_expression(),
            _ => false,
        }
    }

    /// Returns a short display spelling suitable for diagnostics.
    #[must_use]
    pub fn describe(&self) -> String {
        match self {
            Self::Int(v) => format!("'{v}'"),
            Self::Long(v) => format!("'{v}L'"),
            Self::Float(v) => format!("'{v}f'"),
            Self::Double(v) => format!("'{v}'"),
            Self::String(v) => format!("\"{v}\""),
            Self::Regex(r) => format!("/{}/{}", r.pattern, r.flags),
            Self::Ident(v) => format!("'{v}'"),
            Self::Keyword(k) => format!("'{}'", k.as_str()),
            Self::Plus => "'+'".to_owned(),
            Self::Minus => "'-'".to_owned(),
            Self::Star => "'*'".to_owned(),
            Self::Slash => "'/'".to_owned(),
            Self::Percent => "'%'".to_owned(),
            Self::PlusPlus => "'++'".to_owned(),
            Self::MinusMinus => "'--'".to_owned(),
            Self::PlusEq => "'+='".to_owned(),
            Self::MinusEq => "'-='".to_owned(),
            Self::StarEq => "'*='".to_owned(),
            Self::SlashEq => "'/='".to_owned(),
            Self::PercentEq => "'%='".to_owned(),
            Self::AmpEq => "'&='".to_owned(),
            Self::PipeEq => "'|='".to_owned(),
            Self::CaretEq => "'^='".to_owned(),
            Self::ShlEq => "'<<='".to_owned(),
            Self::ShrEq => "'>>='".to_owned(),
            Self::UShrEq => "'>>>='".to_owned(),
            Self::Eq => "'='".to_owned(),
            Self::EqEq => "'=='".to_owned(),
            Self::EqEqEq => "'==='".to_owned(),
            Self::BangEq => "'!='".to_owned(),
            Self::BangEqEq => "'!=='".to_owned(),
            Self::Match => "'=~'".to_owned(),
            Self::FullMatch => "'==~'".to_owned(),
            Self::Lt => "'<'".to_owned(),
            Self::Le => "'<='".to_owned(),
            Self::Gt => "'>'".to_owned(),
            Self::Ge => "'>='".to_owned(),
            Self::AmpAmp => "'&&'".to_owned(),
            Self::PipePipe => "'||'".to_owned(),
            Self::Bang => "'!'".to_owned(),
            Self::Amp => "'&'".to_owned(),
            Self::Pipe => "'|'".to_owned(),
            Self::Caret => "'^'".to_owned(),
            Self::Tilde => "'~'".to_owned(),
            Self::Shl => "'<<'".to_owned(),
            Self::Shr => "'>>'".to_owned(),
            Self::UShr => "'>>>'".to_owned(),
            Self::Question => "'?'".to_owned(),
            Self::QuestionDot => "'?.'".to_owned(),
            Self::QuestionColon => "'?:'".to_owned(),
            Self::ColonColon => "'::'".to_owned(),
            Self::Arrow => "'->'".to_owned(),
            Self::Dot => "'.'".to_owned(),
            Self::Comma => "','".to_owned(),
            Self::Semicolon => "';'".to_owned(),
            Self::Colon => "':'".to_owned(),
            Self::LParen => "'('".to_owned(),
            Self::RParen => "')'".to_owned(),
            Self::LBracket => "'['".to_owned(),
            Self::RBracket => "']'".to_owned(),
            Self::LBrace => "'{'".to_owned(),
            Self::RBrace => "'}'".to_owned(),
            Self::At => "'@'".to_owned(),
            Self::Eof => "<eof>".to_owned(),
        }
    }
}

/// A token paired with its source span.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// Token category and decoded payload.
    pub kind: TokenKind,
    /// Source span of the token lexeme.
    pub span: Span,
}

impl Token {
    /// Creates a token with its span.
    #[must_use]
    pub const fn new(kind: TokenKind, span: Span) -> Self {
        Self { kind, span }
    }
}
