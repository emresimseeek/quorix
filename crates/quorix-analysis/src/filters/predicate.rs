//! `predicate_token_filter` — safe, non-Painless built-in predicate token filtering.
//!
//! Supports simple boolean predicates over token attributes without invoking Painless:
//! - `term.length > N`, `term.length >= N`, `term.length < N`, `term.length <= N`, `term.length == N`, `term.length != N`
//! - `term == "..."`, `term != "..."`, `term.starts_with("...")`, `term.ends_with("...")`, `term.contains("...")`
//! - `type == "..."`, `type != "..."`
//! - `pos_inc == N`, `pos_len == N`
//! - `is_keyword`, `!is_keyword`
//! - Logical negation `!` and conjunction `&&` / disjunction `||`.

use quorix_common::{QuorixError, QuorixResult};

use crate::pipeline::{TokenEmitter, TokenFilter};
use crate::token::TokenRef;

#[derive(Debug, Clone)]
enum PredicateExpr {
    TermLen(CmpOp, usize),
    PosInc(CmpOp, u32),
    PosLen(CmpOp, u32),
    TermEq(String),
    TermStartsWith(String),
    TermEndsWith(String),
    TermContains(String),
    TypeEq(String),
    IsKeyword,
    Not(Box<PredicateExpr>),
    And(Box<PredicateExpr>, Box<PredicateExpr>),
    Or(Box<PredicateExpr>, Box<PredicateExpr>),
}

#[derive(Debug, Clone, Copy)]
enum CmpOp {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

impl CmpOp {
    fn eval_usize(self, lhs: usize, rhs: usize) -> bool {
        match self {
            Self::Eq => lhs == rhs,
            Self::Ne => lhs != rhs,
            Self::Gt => lhs > rhs,
            Self::Ge => lhs >= rhs,
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
        }
    }

    fn eval_u32(self, lhs: u32, rhs: u32) -> bool {
        match self {
            Self::Eq => lhs == rhs,
            Self::Ne => lhs != rhs,
            Self::Gt => lhs > rhs,
            Self::Ge => lhs >= rhs,
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
        }
    }
}

impl PredicateExpr {
    fn eval(&self, tok: TokenRef<'_>, is_keyword: bool) -> bool {
        match self {
            Self::TermLen(op, rhs) => op.eval_usize(tok.text.chars().count(), *rhs),
            Self::PosInc(op, rhs) => op.eval_u32(tok.pos_inc, *rhs),
            Self::PosLen(op, rhs) => op.eval_u32(tok.pos_len, *rhs),
            Self::TermEq(s) => tok.text == s,
            Self::TermStartsWith(s) => tok.text.starts_with(s.as_str()),
            Self::TermEndsWith(s) => tok.text.ends_with(s.as_str()),
            Self::TermContains(s) => tok.text.contains(s.as_str()),
            Self::TypeEq(s) => tok.kind.as_str() == s,
            Self::IsKeyword => is_keyword,
            Self::Not(inner) => !inner.eval(tok, is_keyword),
            Self::And(a, b) => a.eval(tok, is_keyword) && b.eval(tok, is_keyword),
            Self::Or(a, b) => a.eval(tok, is_keyword) || b.eval(tok, is_keyword),
        }
    }
}

fn unquote(raw: &str) -> QuorixResult<String> {
    let t = raw.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        Ok(t[1..t.len() - 1].to_owned())
    } else {
        Err(QuorixError::IllegalArgument {
            reason: format!("expected quoted string literal in predicate [{raw}]"),
        })
    }
}

fn parse_cmp_pair(s: &str) -> Option<(&str, CmpOp, &str)> {
    for (sym, op) in [
        (">=", CmpOp::Ge),
        ("<=", CmpOp::Le),
        ("==", CmpOp::Eq),
        ("!=", CmpOp::Ne),
        (">", CmpOp::Gt),
        ("<", CmpOp::Lt),
    ] {
        if let Some((lhs, rhs)) = s.split_once(sym) {
            return Some((lhs.trim(), op, rhs.trim()));
        }
    }
    None
}

fn parse_atom(raw: &str) -> QuorixResult<PredicateExpr> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(QuorixError::IllegalArgument {
            reason: "empty predicate expression".to_owned(),
        });
    }
    if let Some(rest) = s.strip_prefix('!') {
        return Ok(PredicateExpr::Not(Box::new(parse_atom(rest)?)));
    }
    if s == "is_keyword" || s == "keyword" {
        return Ok(PredicateExpr::IsKeyword);
    }
    if let Some(arg) = s
        .strip_prefix("term.starts_with(")
        .and_then(|r| r.strip_suffix(')'))
    {
        return Ok(PredicateExpr::TermStartsWith(unquote(arg)?));
    }
    if let Some(arg) = s
        .strip_prefix("term.ends_with(")
        .and_then(|r| r.strip_suffix(')'))
    {
        return Ok(PredicateExpr::TermEndsWith(unquote(arg)?));
    }
    if let Some(arg) = s
        .strip_prefix("term.contains(")
        .and_then(|r| r.strip_suffix(')'))
    {
        return Ok(PredicateExpr::TermContains(unquote(arg)?));
    }
    if let Some((lhs, op, rhs)) = parse_cmp_pair(s) {
        return match lhs {
            "term.length" | "length" => {
                let n = rhs
                    .parse::<usize>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("invalid integer [{rhs}] in predicate [{s}]"),
                    })?;
                Ok(PredicateExpr::TermLen(op, n))
            }
            "pos_inc" => {
                let n = rhs
                    .parse::<u32>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("invalid integer [{rhs}] in predicate [{s}]"),
                    })?;
                Ok(PredicateExpr::PosInc(op, n))
            }
            "pos_len" => {
                let n = rhs
                    .parse::<u32>()
                    .map_err(|_| QuorixError::IllegalArgument {
                        reason: format!("invalid integer [{rhs}] in predicate [{s}]"),
                    })?;
                Ok(PredicateExpr::PosLen(op, n))
            }
            "term" => {
                let val = unquote(rhs)?;
                match op {
                    CmpOp::Eq => Ok(PredicateExpr::TermEq(val)),
                    CmpOp::Ne => Ok(PredicateExpr::Not(Box::new(PredicateExpr::TermEq(val)))),
                    _ => Err(QuorixError::IllegalArgument {
                        reason: format!("unsupported operator for term in predicate [{s}]"),
                    }),
                }
            }
            "type" => {
                let val = unquote(rhs)?;
                match op {
                    CmpOp::Eq => Ok(PredicateExpr::TypeEq(val)),
                    CmpOp::Ne => Ok(PredicateExpr::Not(Box::new(PredicateExpr::TypeEq(val)))),
                    _ => Err(QuorixError::IllegalArgument {
                        reason: format!("unsupported operator for type in predicate [{s}]"),
                    }),
                }
            }
            other => Err(QuorixError::IllegalArgument {
                reason: format!("unknown predicate field [{other}] in [{s}]"),
            }),
        };
    }
    Err(QuorixError::IllegalArgument {
        reason: format!("unsupported predicate expression [{s}]"),
    })
}

fn parse_and(s: &str) -> QuorixResult<PredicateExpr> {
    let mut parts = s.split("&&");
    let first = parts.next().unwrap_or_default();
    let mut expr = parse_atom(first)?;
    for part in parts {
        expr = PredicateExpr::And(Box::new(expr), Box::new(parse_atom(part)?));
    }
    Ok(expr)
}

fn parse_or(s: &str) -> QuorixResult<PredicateExpr> {
    let mut parts = s.split("||");
    let first = parts.next().unwrap_or_default();
    let mut expr = parse_and(first)?;
    for part in parts {
        expr = PredicateExpr::Or(Box::new(expr), Box::new(parse_and(part)?));
    }
    Ok(expr)
}

/// Safe built-in `predicate_token_filter` retaining tokens for which `expr` evaluates to `true`.
#[derive(Debug, Clone)]
pub struct PredicateTokenFilter {
    source: String,
    expr: PredicateExpr,
}

impl PredicateTokenFilter {
    /// Parses a safe predicate expression into a [`PredicateTokenFilter`].
    pub fn from_expression(source: &str) -> QuorixResult<Self> {
        let expr = parse_or(source)?;
        Ok(Self {
            source: source.to_owned(),
            expr,
        })
    }

    /// Returns the original predicate source string.
    #[must_use]
    pub fn expression(&self) -> &str {
        &self.source
    }
}

impl TokenFilter for PredicateTokenFilter {
    fn apply(&self, token: TokenRef<'_>, out: &mut TokenEmitter<'_>) {
        if self.expr.eval(token, false) {
            out.emit(token);
        }
    }

    fn apply_with_keyword(
        &self,
        token: TokenRef<'_>,
        is_keyword: bool,
        out: &mut TokenEmitter<'_>,
    ) {
        if self.expr.eval(token, is_keyword) {
            out.emit_with_keyword(token, is_keyword);
        }
    }
}
