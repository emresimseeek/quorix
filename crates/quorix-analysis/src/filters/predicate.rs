//! `predicate_token_filter`: keeps the tokens for which a predicate script is true.
//!
//! The predicate uses the expression language of [`super::script_expr`].

use quorix_common::QuorixResult;

use super::script_expr::{ScriptExpr, TokenFacts};
use crate::pipeline::{TokenBuffer, TokenFilter};

/// `predicate_token_filter` retaining tokens for which the expression evaluates to `true`.
#[derive(Debug, Clone)]
pub struct PredicateTokenFilter {
    expr: ScriptExpr,
}

impl PredicateTokenFilter {
    /// Parses a predicate expression into a [`PredicateTokenFilter`].
    pub fn from_expression(source: &str) -> QuorixResult<Self> {
        Ok(Self {
            expr: ScriptExpr::parse(source)?,
        })
    }

    /// Returns the original predicate source string.
    #[must_use]
    pub fn expression(&self) -> &str {
        self.expr.source()
    }
}

/// Evaluates `expr` for every token of `src`, returning the keep/skip flags.
pub(crate) fn evaluate_predicate(expr: &ScriptExpr, src: &TokenBuffer) -> Vec<bool> {
    let mut position = -1i64;
    src.iter_tokens_with_keyword()
        .map(|(tok, keyword)| {
            position += i64::from(tok.pos_inc);
            expr.test(&TokenFacts {
                term: tok.text,
                position,
                pos_inc: tok.pos_inc,
                pos_len: tok.pos_len,
                start: tok.start_utf16,
                end: tok.end_utf16,
                kind: tok.kind.as_str(),
                keyword,
            })
        })
        .collect()
}

impl TokenFilter for PredicateTokenFilter {
    fn apply(
        &self,
        token: crate::token::TokenRef<'_>,
        out: &mut crate::pipeline::TokenEmitter<'_>,
    ) {
        // Only reached when used outside a stage runner; positions are unknown here.
        let facts = TokenFacts {
            term: token.text,
            position: i64::from(token.pos_inc) - 1,
            pos_inc: token.pos_inc,
            pos_len: token.pos_len,
            start: token.start_utf16,
            end: token.end_utf16,
            kind: token.kind.as_str(),
            keyword: false,
        };
        if self.expr.test(&facts) {
            out.emit(token);
        }
    }

    fn is_stream_filter(&self) -> bool {
        true
    }

    fn apply_stream(&self, src: &TokenBuffer, dst: &mut TokenBuffer) {
        dst.clear();
        let keep = evaluate_predicate(&self.expr, src);
        let mut skipped = 0u32;
        for ((mut tok, keyword), keep) in src.iter_tokens_with_keyword().zip(keep) {
            if keep {
                tok.pos_inc = tok.pos_inc.saturating_add(skipped);
                skipped = 0;
                dst.push_token_ref_with_keyword(tok, keyword);
            } else {
                skipped = skipped.saturating_add(tok.pos_inc);
            }
        }
    }
}
