//! Bounded parser and evaluator for OpenSearch LTR `derived_expression` features
//! (Lucene expression syntax over preceding feature values).

#![deny(unsafe_code)]

use std::collections::BTreeMap;

/// Maximum source length of a single derived expression.
pub const MAX_EXPR_BYTES: usize = 16 * 1024;
/// Maximum AST nesting depth.
pub const MAX_EXPR_DEPTH: usize = 64;
/// Maximum AST node count.
pub const MAX_EXPR_NODES: usize = 1_024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MathFn {
    Abs,
    Min,
    Max,
    Sqrt,
    Ln,
    Log10,
    Log1p,
    Exp,
    Pow,
    Floor,
    Ceil,
    Round,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Sinh,
    Cosh,
    Tanh,
}

impl MathFn {
    fn from_name(name: &str) -> Option<(Self, usize)> {
        match name {
            "abs" => Some((Self::Abs, 1)),
            "min" => Some((Self::Min, 2)),
            "max" => Some((Self::Max, 2)),
            "sqrt" => Some((Self::Sqrt, 1)),
            "ln" | "log" => Some((Self::Ln, 1)),
            "log10" => Some((Self::Log10, 1)),
            "log1p" => Some((Self::Log1p, 1)),
            "exp" => Some((Self::Exp, 1)),
            "pow" => Some((Self::Pow, 2)),
            "floor" => Some((Self::Floor, 1)),
            "ceil" => Some((Self::Ceil, 1)),
            "round" => Some((Self::Round, 1)),
            "sin" => Some((Self::Sin, 1)),
            "cos" => Some((Self::Cos, 1)),
            "tan" => Some((Self::Tan, 1)),
            "asin" => Some((Self::Asin, 1)),
            "acos" => Some((Self::Acos, 1)),
            "atan" => Some((Self::Atan, 1)),
            "atan2" => Some((Self::Atan2, 2)),
            "sinh" => Some((Self::Sinh, 1)),
            "cosh" => Some((Self::Cosh, 1)),
            "tanh" => Some((Self::Tanh, 1)),
            _ => None,
        }
    }

    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Abs => a.abs(),
            Self::Min => a.min(b),
            Self::Max => a.max(b),
            Self::Sqrt => a.sqrt(),
            Self::Ln => a.ln(),
            Self::Log10 => a.log10(),
            Self::Log1p => a.ln_1p(),
            Self::Exp => a.exp(),
            Self::Pow => a.powf(b),
            Self::Floor => a.floor(),
            Self::Ceil => a.ceil(),
            Self::Round => a.round(),
            Self::Sin => a.sin(),
            Self::Cos => a.cos(),
            Self::Tan => a.tan(),
            Self::Asin => a.asin(),
            Self::Acos => a.acos(),
            Self::Atan => a.atan(),
            Self::Atan2 => a.atan2(b),
            Self::Sinh => a.sinh(),
            Self::Cosh => a.cosh(),
            Self::Tanh => a.tanh(),
        }
    }
}

#[derive(Debug, Clone)]
enum Expr {
    Const(f64),
    Var(usize),
    Unary {
        op: UnOp,
        inner: Box<Expr>,
    },
    Binary {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Call {
        func: MathFn,
        arg1: Box<Expr>,
        arg2: Option<Box<Expr>>,
    },
}

/// A compiled `derived_expression` bound to feature ordinals in a feature set.
#[derive(Debug, Clone)]
pub struct CompiledDerivedExpr {
    root: Expr,
    missing_as_zero: bool,
}

impl CompiledDerivedExpr {
    /// Compiles `source` against `feature_ordinals` (only features strictly before
    /// `current_ordinal` may be referenced so evaluation order is acyclic).
    ///
    /// # Errors
    ///
    /// Returns a description when the syntax is invalid, limits are exceeded, or an unknown
    /// feature name is referenced.
    pub fn compile(
        source: &str,
        feature_ordinals: &BTreeMap<String, usize>,
        current_ordinal: usize,
        missing_as_zero: bool,
    ) -> Result<Self, String> {
        if source.len() > MAX_EXPR_BYTES {
            return Err(format!(
                "derived_expression exceeds maximum length ({MAX_EXPR_BYTES} bytes)"
            ));
        }
        let tokens = tokenize(source)?;
        let mut parser = Parser {
            tokens: &tokens,
            pos: 0,
            nodes: 0,
            feature_ordinals,
            current_ordinal,
        };
        let root = parser.parse_ternary(0)?;
        if parser.pos < parser.tokens.len() {
            return Err(format!(
                "unexpected token {:?} in derived_expression",
                parser.tokens[parser.pos]
            ));
        }
        Ok(Self {
            root,
            missing_as_zero,
        })
    }

    /// Evaluates the compiled expression over preceding feature values (`f32::NAN` for missing).
    #[must_use]
    pub fn eval(&self, prior_features: &[f32]) -> f32 {
        eval_expr(&self.root, prior_features, self.missing_as_zero) as f32
    }
}

fn eval_expr(expr: &Expr, features: &[f32], missing_as_zero: bool) -> f64 {
    match expr {
        Expr::Const(v) => *v,
        Expr::Var(idx) => {
            let v = features.get(*idx).copied().unwrap_or(f32::NAN);
            if v.is_nan() && missing_as_zero {
                0.0
            } else {
                f64::from(v)
            }
        }
        Expr::Unary { op, inner } => {
            let v = eval_expr(inner, features, missing_as_zero);
            match op {
                UnOp::Neg => -v,
                UnOp::Not => {
                    if v == 0.0 || v.is_nan() {
                        1.0
                    } else {
                        0.0
                    }
                }
            }
        }
        Expr::Binary { op, left, right } => {
            let l = eval_expr(left, features, missing_as_zero);
            let r = eval_expr(right, features, missing_as_zero);
            match op {
                BinOp::Add => l + r,
                BinOp::Sub => l - r,
                BinOp::Mul => l * r,
                BinOp::Div => l / r,
                BinOp::Rem => l % r,
                BinOp::Lt => f64::from(u8::from(l < r)),
                BinOp::Le => f64::from(u8::from(l <= r)),
                BinOp::Gt => f64::from(u8::from(l > r)),
                BinOp::Ge => f64::from(u8::from(l >= r)),
                BinOp::Eq => f64::from(u8::from(l == r)),
                BinOp::Ne => f64::from(u8::from(l != r)),
                BinOp::And => {
                    f64::from(u8::from(l != 0.0 && !l.is_nan() && r != 0.0 && !r.is_nan()))
                }
                BinOp::Or => f64::from(u8::from(
                    (l != 0.0 && !l.is_nan()) || (r != 0.0 && !r.is_nan()),
                )),
            }
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            let c = eval_expr(cond, features, missing_as_zero);
            if c != 0.0 && !c.is_nan() {
                eval_expr(then_expr, features, missing_as_zero)
            } else {
                eval_expr(else_expr, features, missing_as_zero)
            }
        }
        Expr::Call { func, arg1, arg2 } => {
            let a = eval_expr(arg1, features, missing_as_zero);
            let b = arg2
                .as_deref()
                .map_or(0.0, |e| eval_expr(e, features, missing_as_zero));
            func.apply(a, b)
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    LParen,
    RParen,
    Comma,
    Question,
    Colon,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    BangEq,
    AndAnd,
    OrOr,
}

fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let tok = match b {
            b'(' => {
                i += 1;
                Token::LParen
            }
            b')' => {
                i += 1;
                Token::RParen
            }
            b',' => {
                i += 1;
                Token::Comma
            }
            b'?' => {
                i += 1;
                Token::Question
            }
            b':' => {
                i += 1;
                Token::Colon
            }
            b'+' => {
                i += 1;
                Token::Plus
            }
            b'-' => {
                i += 1;
                Token::Minus
            }
            b'*' => {
                i += 1;
                Token::Star
            }
            b'/' => {
                i += 1;
                Token::Slash
            }
            b'%' => {
                i += 1;
                Token::Percent
            }
            b'<' if bytes.get(i + 1) == Some(&b'=') => {
                i += 2;
                Token::Le
            }
            b'<' => {
                i += 1;
                Token::Lt
            }
            b'>' if bytes.get(i + 1) == Some(&b'=') => {
                i += 2;
                Token::Ge
            }
            b'>' => {
                i += 1;
                Token::Gt
            }
            b'=' if bytes.get(i + 1) == Some(&b'=') => {
                i += 2;
                Token::EqEq
            }
            b'!' if bytes.get(i + 1) == Some(&b'=') => {
                i += 2;
                Token::BangEq
            }
            b'!' => {
                i += 1;
                Token::Bang
            }
            b'&' if bytes.get(i + 1) == Some(&b'&') => {
                i += 2;
                Token::AndAnd
            }
            b'|' if bytes.get(i + 1) == Some(&b'|') => {
                i += 2;
                Token::OrOr
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                let mut seen_dot = b == b'.';
                i += 1;
                while i < bytes.len() {
                    let c = bytes[i];
                    if c.is_ascii_digit() {
                        i += 1;
                    } else if c == b'.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                    } else if (c == b'e' || c == b'E') && i > start {
                        i += 1;
                        if matches!(bytes.get(i), Some(b'+' | b'-')) {
                            i += 1;
                        }
                    } else {
                        break;
                    }
                }
                let raw = &src[start..i];
                let num = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number [{raw}] in derived_expression"))?;
                Token::Num(num)
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                Token::Ident(src[start..i].to_owned())
            }
            other => {
                return Err(format!(
                    "unexpected character '{}' in derived_expression",
                    char::from(other)
                ));
            }
        };
        out.push(tok);
    }
    Ok(out)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    nodes: usize,
    feature_ordinals: &'a BTreeMap<String, usize>,
    current_ordinal: usize,
}

impl Parser<'_> {
    fn bump_node(&mut self, depth: usize) -> Result<(), String> {
        if depth > MAX_EXPR_DEPTH {
            return Err(format!(
                "derived_expression exceeds maximum depth ({MAX_EXPR_DEPTH})"
            ));
        }
        self.nodes += 1;
        if self.nodes > MAX_EXPR_NODES {
            return Err(format!(
                "derived_expression exceeds maximum node count ({MAX_EXPR_NODES})"
            ));
        }
        Ok(())
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<&Token> {
        let tok = self.tokens.get(self.pos);
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &Token) -> Result<(), String> {
        match self.next() {
            Some(tok) if tok == expected => Ok(()),
            other => Err(format!(
                "expected {expected:?} in derived_expression, found {other:?}"
            )),
        }
    }

    fn parse_ternary(&mut self, depth: usize) -> Result<Expr, String> {
        let cond = self.parse_or(depth + 1)?;
        if matches!(self.peek(), Some(Token::Question)) {
            self.next();
            self.bump_node(depth)?;
            let then_expr = self.parse_ternary(depth + 1)?;
            self.expect(&Token::Colon)?;
            let else_expr = self.parse_ternary(depth + 1)?;
            return Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            });
        }
        Ok(cond)
    }

    fn parse_or(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.parse_and(depth + 1)?;
        while matches!(self.peek(), Some(Token::OrOr)) {
            self.next();
            self.bump_node(depth)?;
            let right = self.parse_and(depth + 1)?;
            left = Expr::Binary {
                op: BinOp::Or,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.parse_eq(depth + 1)?;
        while matches!(self.peek(), Some(Token::AndAnd)) {
            self.next();
            self.bump_node(depth)?;
            let right = self.parse_eq(depth + 1)?;
            left = Expr::Binary {
                op: BinOp::And,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_eq(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.parse_cmp(depth + 1)?;
        loop {
            let op = match self.peek() {
                Some(Token::EqEq) => BinOp::Eq,
                Some(Token::BangEq) => BinOp::Ne,
                _ => break,
            };
            self.next();
            self.bump_node(depth)?;
            let right = self.parse_cmp(depth + 1)?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_cmp(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.parse_add(depth + 1)?;
        loop {
            let op = match self.peek() {
                Some(Token::Lt) => BinOp::Lt,
                Some(Token::Le) => BinOp::Le,
                Some(Token::Gt) => BinOp::Gt,
                Some(Token::Ge) => BinOp::Ge,
                _ => break,
            };
            self.next();
            self.bump_node(depth)?;
            let right = self.parse_add(depth + 1)?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_add(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.parse_mul(depth + 1)?;
        loop {
            let op = match self.peek() {
                Some(Token::Plus) => BinOp::Add,
                Some(Token::Minus) => BinOp::Sub,
                _ => break,
            };
            self.next();
            self.bump_node(depth)?;
            let right = self.parse_mul(depth + 1)?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_mul(&mut self, depth: usize) -> Result<Expr, String> {
        let mut left = self.parse_unary(depth + 1)?;
        loop {
            let op = match self.peek() {
                Some(Token::Star) => BinOp::Mul,
                Some(Token::Slash) => BinOp::Div,
                Some(Token::Percent) => BinOp::Rem,
                _ => break,
            };
            self.next();
            self.bump_node(depth)?;
            let right = self.parse_unary(depth + 1)?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<Expr, String> {
        match self.peek() {
            Some(Token::Minus) => {
                self.next();
                self.bump_node(depth)?;
                Ok(Expr::Unary {
                    op: UnOp::Neg,
                    inner: Box::new(self.parse_unary(depth + 1)?),
                })
            }
            Some(Token::Plus) => {
                self.next();
                self.parse_unary(depth + 1)
            }
            Some(Token::Bang) => {
                self.next();
                self.bump_node(depth)?;
                Ok(Expr::Unary {
                    op: UnOp::Not,
                    inner: Box::new(self.parse_unary(depth + 1)?),
                })
            }
            _ => self.parse_primary(depth + 1),
        }
    }

    fn parse_primary(&mut self, depth: usize) -> Result<Expr, String> {
        self.bump_node(depth)?;
        match self.next().cloned() {
            Some(Token::Num(v)) => Ok(Expr::Const(v)),
            Some(Token::LParen) => {
                let expr = self.parse_ternary(depth + 1)?;
                self.expect(&Token::RParen)?;
                Ok(expr)
            }
            Some(Token::Ident(name)) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    let Some((func, arity)) = MathFn::from_name(&name) else {
                        return Err(format!("unknown function [{name}] in derived_expression"));
                    };
                    self.next();
                    let arg1 = self.parse_ternary(depth + 1)?;
                    let arg2 = if arity == 2 {
                        self.expect(&Token::Comma)?;
                        Some(Box::new(self.parse_ternary(depth + 1)?))
                    } else {
                        None
                    };
                    self.expect(&Token::RParen)?;
                    return Ok(Expr::Call {
                        func,
                        arg1: Box::new(arg1),
                        arg2,
                    });
                }
                let Some(&ord) = self.feature_ordinals.get(&name) else {
                    return Err(format!("Unknown feature [{name}] in derived_expression"));
                };
                if ord >= self.current_ordinal {
                    return Err(format!(
                        "Feature [{name}] in derived_expression must precede current feature"
                    ));
                }
                Ok(Expr::Var(ord))
            }
            other => Err(format!(
                "expected value in derived_expression, found {other:?}"
            )),
        }
    }
}
