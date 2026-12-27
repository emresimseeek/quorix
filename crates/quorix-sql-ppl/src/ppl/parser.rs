//! Recursive-descent parser for OpenSearch 3.10.1 PPL.

use crate::ppl::ast::{
    EvalAssignment, FillNullMode, JoinTarget, LookupOutputMode, PatternsMethod, PplAggExpr,
    PplBinaryOp, PplCommand, PplExpr, PplGroupExpr, PplJoinType, PplLiteral, PplQuery, PplUnaryOp,
    RexMode, SortKey,
};
use crate::ppl::lexer::{Token, TokenKind, tokenize};
use crate::sql::error::{Span, SqlError};

/// Parses an OpenSearch 3.10.1 PPL query string into a [`PplQuery`] AST.
pub fn parse_ppl(input: &str) -> Result<PplQuery, SqlError> {
    let tokens = tokenize(input)?;
    let mut parser = PplParser::new(tokens, input);
    let query = parser.parse_query()?;
    if !parser.is_eof() {
        let tok = parser.peek();
        return Err(SqlError::syntax_at(
            format!("unexpected token '{}'", describe_token(&tok.kind)),
            tok.span,
        ));
    }
    Ok(query)
}

fn describe_token(kind: &TokenKind) -> String {
    match kind {
        TokenKind::Pipe => "|".to_string(),
        TokenKind::Eq => "=".to_string(),
        TokenKind::EqEq => "==".to_string(),
        TokenKind::NotEq => "!=".to_string(),
        TokenKind::Lt => "<".to_string(),
        TokenKind::LtEq => "<=".to_string(),
        TokenKind::Gt => ">".to_string(),
        TokenKind::GtEq => ">=".to_string(),
        TokenKind::Plus => "+".to_string(),
        TokenKind::Minus => "-".to_string(),
        TokenKind::Star => "*".to_string(),
        TokenKind::Slash => "/".to_string(),
        TokenKind::Percent => "%".to_string(),
        TokenKind::AndAnd => "&&".to_string(),
        TokenKind::OrOr => "||".to_string(),
        TokenKind::Bang => "!".to_string(),
        TokenKind::LParen => "(".to_string(),
        TokenKind::RParen => ")".to_string(),
        TokenKind::LBracket => "[".to_string(),
        TokenKind::RBracket => "]".to_string(),
        TokenKind::Comma => ",".to_string(),
        TokenKind::Dot => ".".to_string(),
        TokenKind::Ident(s) | TokenKind::BacktickIdent(s) => s.clone(),
        TokenKind::StringLit(s) => format!("'{s}'"),
        TokenKind::IntLit(n) => n.to_string(),
        TokenKind::FloatLit(f) => f.to_string(),
        TokenKind::DurationLit(n, u) => format!("{n}{}", u.as_str()),
        TokenKind::Eof => "end of input".to_string(),
    }
}

const MAX_DEPTH: usize = 160;
/// Height of an expression tree. A chain such as `a + b + c` grows by one level per operator without
/// nesting in the text; the passes behind the parser go down one stack frame per level.
const MAX_HEIGHT: usize = 1_000;
const MAX_PIPE_STAGES: usize = 400;

struct PplParser {
    source: String,
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl PplParser {
    fn new(tokens: Vec<Token>, source: &str) -> Self {
        Self {
            source: source.to_owned(),
            tokens,
            pos: 0,
            depth: 0,
        }
    }

    fn check_height(&self, height: usize) -> Result<usize, SqlError> {
        if height > MAX_HEIGHT {
            return Err(SqlError::syntax_at(
                format!("PPL expression exceeded maximum of {MAX_HEIGHT} chained operators"),
                self.peek().span,
            ));
        }
        Ok(height)
    }

    fn with_depth<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, SqlError>,
    ) -> Result<T, SqlError> {
        if self.depth >= MAX_DEPTH {
            return Err(SqlError::syntax_at(
                format!("PPL nesting depth exceeded maximum of {MAX_DEPTH}"),
                self.peek().span,
            ));
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("lexer always emits Eof"))
    }

    fn peek_at(&self, offset: usize) -> &Token {
        self.tokens
            .get(self.pos + offset)
            .unwrap_or_else(|| self.tokens.last().expect("lexer always emits Eof"))
    }

    fn prev(&self) -> &Token {
        if self.pos == 0 {
            &self.tokens[0]
        } else {
            &self.tokens[self.pos - 1]
        }
    }

    fn is_eof(&self) -> bool {
        self.peek().kind == TokenKind::Eof
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len().saturating_sub(1) {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &TokenKind) -> bool {
        &self.peek().kind == kind
    }

    fn check_kw(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokenKind::Ident(s) if s.eq_ignore_ascii_case(kw))
    }

    fn check_kw_at(&self, offset: usize, kw: &str) -> bool {
        matches!(&self.peek_at(offset).kind, TokenKind::Ident(s) if s.eq_ignore_ascii_case(kw))
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.check_kw(kw) {
            let _ = self.bump();
            true
        } else {
            false
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<Span, SqlError> {
        if self.check_kw(kw) {
            Ok(self.bump().span)
        } else {
            let tok = self.peek();
            Err(SqlError::syntax_at(
                format!(
                    "expected keyword '{kw}', found '{}'",
                    describe_token(&tok.kind)
                ),
                tok.span,
            ))
        }
    }

    fn expect(&mut self, expected: &TokenKind, label: &str) -> Result<Token, SqlError> {
        if &self.peek().kind == expected {
            Ok(self.bump())
        } else {
            let tok = self.peek();
            Err(SqlError::syntax_at(
                format!("expected {label}, found '{}'", describe_token(&tok.kind)),
                tok.span,
            ))
        }
    }

    fn at_cmd_end(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenKind::Pipe | TokenKind::RBracket | TokenKind::Eof
        )
    }

    /// Parses a top-level or subsearch query.
    fn parse_query(&mut self) -> Result<PplQuery, SqlError> {
        self.with_depth(Self::parse_query_inner)
    }

    fn parse_query_inner(&mut self) -> Result<PplQuery, SqlError> {
        let start = self.peek().span;

        if self.eat_kw("explain") {
            let inner = self.parse_query()?;
            return Ok(PplQuery::Explain {
                query: Box::new(inner),
                span: start,
            });
        }

        if self.eat_kw("describe") {
            let index_pattern = self.parse_index_pattern()?;
            return Ok(PplQuery::Describe {
                index_pattern,
                span: start,
            });
        }

        // Optional leading `search` keyword before `source=...` or `index=...`.
        let _ = self.eat_kw("search");
        let source_kw = if self.eat_kw("source") {
            Some("source")
        } else if self.eat_kw("index") {
            Some("index")
        } else {
            None
        };
        if let Some(kw) = source_kw {
            if !matches!(self.peek().kind, TokenKind::Eq | TokenKind::EqEq) {
                let tok = self.peek();
                return Err(SqlError::syntax_at(
                    format!(
                        "expected '=' after '{kw}', found '{}'",
                        describe_token(&tok.kind)
                    ),
                    tok.span,
                ));
            }
            let _ = self.bump();
            let source = self.parse_index_pattern()?;
            let filter = if !self.at_cmd_end() {
                Some(self.parse_expr()?)
            } else {
                None
            };

            let mut commands = Vec::new();
            while self.check(&TokenKind::Pipe) {
                let pipe_tok = self.bump();
                if commands.len() >= MAX_PIPE_STAGES {
                    return Err(SqlError::syntax_at(
                        format!("PPL pipeline exceeded maximum of {MAX_PIPE_STAGES} stages"),
                        pipe_tok.span,
                    ));
                }
                commands.push(self.parse_command()?);
            }

            return Ok(PplQuery::Search {
                source,
                filter,
                commands,
                span: start,
            });
        }

        let tok = self.peek();
        Err(SqlError::syntax_at(
            format!(
                "expected 'source', 'search', 'describe', or 'explain', found '{}'",
                describe_token(&tok.kind)
            ),
            tok.span,
        ))
    }

    /// Parses an index pattern like `logs-2026-*`, `.opensearch-*`, `idx-a,idx-b`, or quoted string.
    fn parse_index_pattern(&mut self) -> Result<String, SqlError> {
        match &self.peek().kind {
            TokenKind::StringLit(s) => {
                let s = s.clone();
                let _ = self.bump();
                return Ok(s);
            }
            TokenKind::BacktickIdent(s) => {
                let s = s.clone();
                let _ = self.bump();
                return Ok(s);
            }
            _ => {}
        }

        let mut out = String::new();
        let mut first = true;
        while !self.is_eof() {
            let tok = self.peek();
            if !first && !tok.is_adjacent_to(self.prev()) {
                break;
            }
            let piece = match &tok.kind {
                TokenKind::Ident(s) => s.clone(),
                TokenKind::IntLit(n) => n.to_string(),
                TokenKind::DurationLit(n, u) => format!("{n}{}", u.as_str()),
                TokenKind::Minus => "-".to_string(),
                TokenKind::Star => "*".to_string(),
                TokenKind::Dot => ".".to_string(),
                TokenKind::Slash => "/".to_string(),
                TokenKind::Plus => "+".to_string(),
                // Comma-separated multi-index patterns without spaces (e.g. `idx-a,idx-b`, `a,-b`).
                TokenKind::Comma => {
                    let next = self.peek_at(1);
                    if !next.is_adjacent_to(tok)
                        || !matches!(
                            next.kind,
                            TokenKind::Ident(_)
                                | TokenKind::Star
                                | TokenKind::Dot
                                | TokenKind::IntLit(_)
                                | TokenKind::Minus
                        )
                    {
                        break;
                    }
                    ",".to_string()
                }
                _ => break,
            };
            out.push_str(&piece);
            let _ = self.bump();
            first = false;
        }

        if out.is_empty() {
            let tok = self.peek();
            return Err(SqlError::syntax_at(
                format!(
                    "expected index pattern, found '{}'",
                    describe_token(&tok.kind)
                ),
                tok.span,
            ));
        }

        Ok(out)
    }

    /// Parses a possibly dotted field name (e.g. `service.name`, `@timestamp`, `` `my-field` ``).
    fn parse_field_name(&mut self) -> Result<String, SqlError> {
        let mut parts = Vec::new();
        match &self.peek().kind {
            TokenKind::Ident(s) | TokenKind::BacktickIdent(s) => {
                parts.push(s.clone());
                let _ = self.bump();
            }
            TokenKind::Star => {
                let _ = self.bump();
                return Ok("*".to_string());
            }
            _ => {
                let tok = self.peek();
                return Err(SqlError::syntax_at(
                    format!("expected field name, found '{}'", describe_token(&tok.kind)),
                    tok.span,
                ));
            }
        }
        while self.check(&TokenKind::Dot) && self.peek().is_adjacent_to(self.prev()) {
            let _ = self.bump();
            match &self.peek().kind {
                TokenKind::Ident(s) | TokenKind::BacktickIdent(s) => {
                    parts.push(s.clone());
                    let _ = self.bump();
                }
                TokenKind::Star => {
                    parts.push("*".to_string());
                    let _ = self.bump();
                }
                _ => {
                    let tok = self.peek();
                    return Err(SqlError::syntax_at(
                        format!(
                            "expected field segment after '.', found '{}'",
                            describe_token(&tok.kind)
                        ),
                        tok.span,
                    ));
                }
            }
        }
        Ok(parts.join("."))
    }

    fn parse_command(&mut self) -> Result<PplCommand, SqlError> {
        let tok = self.peek().clone();
        let TokenKind::Ident(cmd) = &tok.kind else {
            return Err(SqlError::syntax_at(
                format!(
                    "expected PPL command name, found '{}'",
                    describe_token(&tok.kind)
                ),
                tok.span,
            ));
        };
        let lower = cmd.to_ascii_lowercase();
        let _ = self.bump();

        match lower.as_str() {
            "where" => {
                let expr = self.parse_expr()?;
                Ok(PplCommand::Where {
                    expr,
                    span: tok.span,
                })
            }
            "fields" => self.parse_fields(tok.span),
            "rename" => self.parse_rename(tok.span),
            "eval" => self.parse_eval(tok.span),
            "stats" => {
                let (aggs, by) = self.parse_aggs_and_by()?;
                Ok(PplCommand::Stats {
                    aggs,
                    by,
                    span: tok.span,
                })
            }
            "eventstats" => {
                let (aggs, by) = self.parse_aggs_and_by()?;
                Ok(PplCommand::EventStats {
                    aggs,
                    by,
                    span: tok.span,
                })
            }
            "streamstats" => self.parse_streamstats(tok.span),
            "sort" => self.parse_sort(tok.span),
            "head" => self.parse_head(tok.span),
            "top" => {
                let (limit, fields, by) = self.parse_top_or_rare(10)?;
                Ok(PplCommand::Top {
                    limit,
                    fields,
                    by,
                    span: tok.span,
                })
            }
            "rare" => {
                let (limit, fields, by) = self.parse_top_or_rare(10)?;
                Ok(PplCommand::Rare {
                    limit,
                    fields,
                    by,
                    span: tok.span,
                })
            }
            "dedup" => self.parse_dedup(tok.span),
            "fillnull" => self.parse_fillnull(tok.span),
            "parse" => self.parse_parse_cmd(tok.span),
            "grok" => self.parse_grok(tok.span),
            "rex" => self.parse_rex(tok.span),
            "patterns" => self.parse_patterns(tok.span),
            "spath" => self.parse_spath(tok.span),
            "mvexpand" => self.parse_mvexpand(tok.span),
            "join" => self.parse_join(tok.span),
            "append" => self.parse_append(tok.span),
            "lookup" => self.parse_lookup(tok.span),
            _ => Err(SqlError::syntax_at(
                format!("unknown PPL command '{cmd}'"),
                tok.span,
            )),
        }
    }

    /// Parses a field name or wildcard pattern for the `fields` command
    /// (e.g. `*`, `host*`, `*_id`, `*code*`, `service.*`).
    fn parse_field_pattern(&mut self) -> Result<String, SqlError> {
        let mut out = String::new();
        match &self.peek().kind {
            TokenKind::Ident(s) | TokenKind::BacktickIdent(s) => {
                out.push_str(s);
                let _ = self.bump();
            }
            TokenKind::Star => {
                out.push('*');
                let _ = self.bump();
            }
            _ => {
                let tok = self.peek();
                return Err(SqlError::syntax_at(
                    format!("expected field name, found '{}'", describe_token(&tok.kind)),
                    tok.span,
                ));
            }
        }
        while self.peek().is_adjacent_to(self.prev()) {
            match &self.peek().kind {
                TokenKind::Ident(s) | TokenKind::BacktickIdent(s) => {
                    out.push_str(s);
                    let _ = self.bump();
                }
                TokenKind::Star => {
                    out.push('*');
                    let _ = self.bump();
                }
                TokenKind::Dot => {
                    out.push('.');
                    let _ = self.bump();
                    match &self.peek().kind {
                        TokenKind::Ident(s) | TokenKind::BacktickIdent(s) => {
                            out.push_str(s);
                            let _ = self.bump();
                        }
                        TokenKind::Star => {
                            out.push('*');
                            let _ = self.bump();
                        }
                        _ => {
                            let tok = self.peek();
                            return Err(SqlError::syntax_at(
                                format!(
                                    "expected field segment after '.', found '{}'",
                                    describe_token(&tok.kind)
                                ),
                                tok.span,
                            ));
                        }
                    }
                }
                _ => break,
            }
        }
        Ok(out)
    }

    fn parse_fields(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let include = if self.check(&TokenKind::Minus) {
            let _ = self.bump();
            false
        } else if self.check(&TokenKind::Plus) {
            let _ = self.bump();
            true
        } else {
            true
        };

        let mut fields = Vec::new();
        loop {
            fields.push(self.parse_field_pattern()?);
            if self.check(&TokenKind::Comma) {
                let _ = self.bump();
            } else {
                break;
            }
        }
        Ok(PplCommand::Fields {
            include,
            fields,
            span,
        })
    }

    fn parse_rename(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let mut mappings = Vec::new();
        loop {
            let old_name = self.parse_field_name()?;
            self.expect_kw("as")?;
            let new_name = self.parse_field_name()?;
            mappings.push((old_name, new_name));
            if self.check(&TokenKind::Comma) {
                let _ = self.bump();
            } else {
                break;
            }
        }
        Ok(PplCommand::Rename { mappings, span })
    }

    fn parse_eval(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let mut assignments = Vec::new();
        loop {
            let target_span = self.peek().span;
            let target = self.parse_field_name()?;
            if !matches!(self.peek().kind, TokenKind::Eq) {
                let tok = self.peek();
                return Err(SqlError::syntax_at(
                    format!(
                        "expected '=' in eval assignment, found '{}'",
                        describe_token(&tok.kind)
                    ),
                    tok.span,
                ));
            }
            let _ = self.bump();
            let expr = self.parse_expr()?;
            assignments.push(EvalAssignment {
                target,
                expr,
                span: target_span,
            });
            if self.check(&TokenKind::Comma) {
                let _ = self.bump();
            } else {
                break;
            }
        }
        Ok(PplCommand::Eval { assignments, span })
    }

    fn parse_aggs_and_by(&mut self) -> Result<(Vec<PplAggExpr>, Vec<PplGroupExpr>), SqlError> {
        let mut aggs = Vec::new();
        loop {
            if self.check_kw("by") || self.at_cmd_end() {
                break;
            }
            let agg_span = self.peek().span;
            let expr = self.parse_expr()?;
            let expr_end = self.prev().end_offset;
            let alias = if self.eat_kw("as") {
                Some(self.parse_field_name()?)
            } else if matches!(expr, PplExpr::Call { .. }) {
                // An unaliased aggregate keeps the text the user wrote as its column name.
                self.source
                    .get(agg_span.offset..expr_end)
                    .map(str::to_owned)
            } else {
                None
            };
            aggs.push(PplAggExpr {
                expr,
                alias,
                span: agg_span,
            });
            if self.check(&TokenKind::Comma) {
                let _ = self.bump();
            } else {
                break;
            }
        }

        let mut by = Vec::new();
        if self.eat_kw("by") {
            loop {
                if self.at_cmd_end() {
                    break;
                }
                let grp_span = self.peek().span;
                let expr = self.parse_expr()?;
                let alias = if self.eat_kw("as") {
                    Some(self.parse_field_name()?)
                } else {
                    None
                };
                by.push(PplGroupExpr {
                    expr,
                    alias,
                    span: grp_span,
                });
                if self.check(&TokenKind::Comma) {
                    let _ = self.bump();
                } else {
                    break;
                }
            }
        }
        Ok((aggs, by))
    }

    fn parse_streamstats(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let mut current = true;
        let mut window = None;
        let mut global = true;
        let mut reset_before = None;
        let mut reset_after = None;

        while self.peek_at(1).kind == TokenKind::Eq {
            let opt_tok = self.peek().clone();
            let TokenKind::Ident(name) = &opt_tok.kind else {
                break;
            };
            match name.to_ascii_lowercase().as_str() {
                "current" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    current = self.parse_bool_value()?;
                }
                "window" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    window = Some(self.parse_u64_value()?);
                }
                "global" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    global = self.parse_bool_value()?;
                }
                "reset_before" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    reset_before = Some(self.parse_expr()?);
                }
                "reset_after" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    reset_after = Some(self.parse_expr()?);
                }
                _ => break,
            }
        }

        let (aggs, by) = self.parse_aggs_and_by()?;
        Ok(PplCommand::StreamStats {
            current,
            window,
            global,
            reset_before,
            reset_after,
            aggs,
            by,
            span,
        })
    }

    fn parse_sort(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let limit = if let TokenKind::IntLit(n) = self.peek().kind {
            if n < 0 {
                return Err(SqlError::syntax_at(
                    "sort limit must be non-negative",
                    self.peek().span,
                ));
            }
            let _ = self.bump();
            Some(n as u64)
        } else {
            None
        };

        let mut keys = Vec::new();
        loop {
            let key_span = self.peek().span;
            let mut descending = false;
            if self.check(&TokenKind::Minus) {
                let _ = self.bump();
                descending = true;
            } else if self.check(&TokenKind::Plus) {
                let _ = self.bump();
            }
            let field = self.parse_field_name()?;
            if self.eat_kw("desc") || self.eat_kw("d") {
                descending = true;
            } else if self.eat_kw("asc") || self.eat_kw("a") {
                descending = false;
            }
            keys.push(SortKey {
                field,
                descending,
                span: key_span,
            });
            if self.check(&TokenKind::Comma) {
                let _ = self.bump();
            } else {
                break;
            }
        }

        Ok(PplCommand::Sort { limit, keys, span })
    }

    fn parse_head(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let limit = if let TokenKind::IntLit(_) = self.peek().kind {
            self.parse_u64_value()?
        } else {
            10
        };
        let from = if self.eat_kw("from") {
            self.parse_u64_value()?
        } else {
            0
        };
        Ok(PplCommand::Head { limit, from, span })
    }

    fn parse_top_or_rare(
        &mut self,
        default_limit: u64,
    ) -> Result<(u64, Vec<String>, Vec<String>), SqlError> {
        let limit = if let TokenKind::IntLit(_) = self.peek().kind {
            self.parse_u64_value()?
        } else {
            default_limit
        };
        let mut fields = Vec::new();
        while !self.at_cmd_end() && !self.check_kw("by") {
            fields.push(self.parse_field_name()?);
            if self.check(&TokenKind::Comma) {
                let _ = self.bump();
            } else if !self.at_cmd_end() && !self.check_kw("by") {
                // Allow whitespace-separated field lists too.
                continue;
            }
        }
        let mut by = Vec::new();
        if self.eat_kw("by") {
            while !self.at_cmd_end() {
                by.push(self.parse_field_name()?);
                if self.check(&TokenKind::Comma) {
                    let _ = self.bump();
                }
            }
        }
        Ok((limit, fields, by))
    }

    fn parse_dedup(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let count = if let TokenKind::IntLit(_) = self.peek().kind {
            self.parse_u64_value()?
        } else {
            1
        };

        let mut fields = Vec::new();
        let mut keep_empty = false;
        let mut consecutive = false;

        while !self.at_cmd_end() {
            if self.peek_at(1).kind == TokenKind::Eq {
                if self.eat_kw("keepempty") {
                    let _ = self.expect(&TokenKind::Eq, "'='")?;
                    keep_empty = self.parse_bool_value()?;
                    continue;
                }
                if self.eat_kw("consecutive") {
                    let _ = self.expect(&TokenKind::Eq, "'='")?;
                    consecutive = self.parse_bool_value()?;
                    continue;
                }
            }
            fields.push(self.parse_field_name()?);
            if self.check(&TokenKind::Comma) {
                let _ = self.bump();
            }
        }

        Ok(PplCommand::Dedup {
            count,
            fields,
            keep_empty,
            consecutive,
            span,
        })
    }

    fn parse_fillnull(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let mode = if self.eat_kw("with") {
            let value = self.parse_primary_h()?.0;
            let mut fields = Vec::new();
            if self.eat_kw("in") {
                while !self.at_cmd_end() {
                    fields.push(self.parse_field_name()?);
                    if self.check(&TokenKind::Comma) {
                        let _ = self.bump();
                    }
                }
            }
            FillNullMode::WithFields { value, fields }
        } else if self.eat_kw("using") {
            let mut mappings = Vec::new();
            loop {
                let field = self.parse_field_name()?;
                let _ = self.expect(&TokenKind::Eq, "'='")?;
                let val = self.parse_primary_h()?.0;
                mappings.push((field, val));
                if self.check(&TokenKind::Comma) {
                    let _ = self.bump();
                } else {
                    break;
                }
            }
            FillNullMode::UsingMappings(mappings)
        } else if self.eat_kw("value") {
            let _ = self.expect(&TokenKind::Eq, "'='")?;
            let value = self.parse_primary_h()?.0;
            let mut fields = Vec::new();
            while !self.at_cmd_end() {
                fields.push(self.parse_field_name()?);
                if self.check(&TokenKind::Comma) {
                    let _ = self.bump();
                }
            }
            FillNullMode::WithFields { value, fields }
        } else {
            let tok = self.peek();
            return Err(SqlError::syntax_at(
                format!(
                    "expected 'with', 'using', or 'value=' after fillnull, found '{}'",
                    describe_token(&tok.kind)
                ),
                tok.span,
            ));
        };
        Ok(PplCommand::FillNull { mode, span })
    }

    fn parse_parse_cmd(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let field = self.parse_field_name()?;
        let pattern = self.expect_string()?;
        Ok(PplCommand::Parse {
            field,
            pattern,
            span,
        })
    }

    fn parse_grok(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let field = self.parse_field_name()?;
        let pattern = self.expect_string()?;
        Ok(PplCommand::Grok {
            field,
            pattern,
            span,
        })
    }

    fn parse_rex(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let mut field = None;
        let mut mode = RexMode::Extract;
        let mut max_match = None;

        while self.peek_at(1).kind == TokenKind::Eq {
            let tok = self.peek().clone();
            let TokenKind::Ident(name) = &tok.kind else {
                break;
            };
            match name.to_ascii_lowercase().as_str() {
                "field" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    field = Some(self.parse_field_name()?);
                }
                "mode" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    let m = self.parse_field_or_string()?;
                    mode = match m.to_ascii_lowercase().as_str() {
                        "extract" => RexMode::Extract,
                        "sed" => RexMode::Sed,
                        other => {
                            return Err(SqlError::syntax_at(
                                format!("invalid rex mode '{other}', expected 'extract' or 'sed'"),
                                tok.span,
                            ));
                        }
                    };
                }
                "max_match" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    max_match = Some(self.parse_u64_value()?);
                }
                _ => break,
            }
        }
        let pattern = self.expect_string()?;
        Ok(PplCommand::Rex {
            field,
            mode,
            max_match,
            pattern,
            span,
        })
    }

    fn parse_patterns(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let mut new_field = None;
        let mut pattern_field = None;
        let mut method = None;

        while self.peek_at(1).kind == TokenKind::Eq {
            let tok = self.peek().clone();
            let TokenKind::Ident(name) = &tok.kind else {
                break;
            };
            match name.to_ascii_lowercase().as_str() {
                "new_field" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    new_field = Some(self.parse_field_or_string()?);
                }
                "pattern_field" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    pattern_field = Some(self.parse_field_or_string()?);
                }
                "method" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    let m = self.parse_field_or_string()?;
                    method = Some(match m.to_ascii_lowercase().as_str() {
                        "simple_pattern" => PatternsMethod::SimplePattern,
                        "brain" => PatternsMethod::Brain,
                        other => {
                            return Err(SqlError::syntax_at(
                                format!(
                                    "invalid patterns method '{other}', expected 'simple_pattern' or 'brain'"
                                ),
                                tok.span,
                            ));
                        }
                    });
                }
                _ => break,
            }
        }

        let field = self.parse_field_name()?;
        let mut by = Vec::new();
        if self.eat_kw("by") {
            while !self.at_cmd_end() {
                by.push(self.parse_field_name()?);
                if self.check(&TokenKind::Comma) {
                    let _ = self.bump();
                }
            }
        }
        Ok(PplCommand::Patterns {
            field,
            new_field,
            pattern_field,
            method,
            by,
            span,
        })
    }

    fn parse_spath(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let mut input = None;
        let mut output = None;
        let mut path = None;

        while !self.at_cmd_end() && self.peek_at(1).kind == TokenKind::Eq {
            let tok = self.peek().clone();
            let TokenKind::Ident(name) = &tok.kind else {
                break;
            };
            match name.to_ascii_lowercase().as_str() {
                "input" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    input = Some(self.parse_field_or_string()?);
                }
                "output" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    output = Some(self.parse_field_or_string()?);
                }
                "path" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    path = Some(self.parse_field_or_string()?);
                }
                _ => {
                    return Err(SqlError::syntax_at(
                        format!("unknown spath option '{name}'"),
                        tok.span,
                    ));
                }
            }
        }

        Ok(PplCommand::Spath {
            input,
            output,
            path,
            span,
        })
    }

    fn parse_mvexpand(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let field = self.parse_field_name()?;
        let limit = if self.check_kw("limit") && self.peek_at(1).kind == TokenKind::Eq {
            let _ = self.bump();
            let _ = self.bump();
            Some(self.parse_u64_value()?)
        } else {
            None
        };
        Ok(PplCommand::MvExpand { field, limit, span })
    }

    fn parse_join(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let mut join_type = PplJoinType::Inner;
        let mut left_alias = None;
        let mut right_alias = None;

        while self.peek_at(1).kind == TokenKind::Eq {
            let tok = self.peek().clone();
            let TokenKind::Ident(name) = &tok.kind else {
                break;
            };
            match name.to_ascii_lowercase().as_str() {
                "type" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    let t = self.parse_field_or_string()?;
                    join_type = match t.to_ascii_lowercase().as_str() {
                        "inner" => PplJoinType::Inner,
                        "left" => PplJoinType::Left,
                        "outer" | "full" => PplJoinType::Outer,
                        "right" => PplJoinType::Right,
                        "semi" => PplJoinType::Semi,
                        "anti" => PplJoinType::Anti,
                        other => {
                            return Err(SqlError::syntax_at(
                                format!("invalid join type '{other}'"),
                                tok.span,
                            ));
                        }
                    };
                }
                "left" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    left_alias = Some(self.parse_field_or_string()?);
                }
                "right" => {
                    let _ = self.bump();
                    let _ = self.bump();
                    right_alias = Some(self.parse_field_or_string()?);
                }
                _ => break,
            }
        }

        let on = if self.eat_kw("on") {
            Some(self.parse_expr()?)
        } else {
            None
        };

        let right = if self.check(&TokenKind::LBracket) {
            let sub = self.parse_subsearch()?;
            JoinTarget::Subsearch(Box::new(sub))
        } else {
            JoinTarget::Index(self.parse_index_pattern()?)
        };

        Ok(PplCommand::Join {
            join_type,
            left_alias,
            right_alias,
            on,
            right,
            span,
        })
    }

    fn parse_append(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let sub = self.parse_subsearch()?;
        Ok(PplCommand::Append {
            subsearch: Box::new(sub),
            span,
        })
    }

    fn parse_lookup(&mut self, span: Span) -> Result<PplCommand, SqlError> {
        let table = self.parse_index_pattern()?;
        let join_field = self.parse_field_name()?;
        let join_alias = if self.eat_kw("as") {
            Some(self.parse_field_name()?)
        } else {
            None
        };

        let output_mode = if self.eat_kw("replace") {
            Some(LookupOutputMode::Replace)
        } else if self.eat_kw("append") {
            Some(LookupOutputMode::Append)
        } else {
            None
        };

        let mut output_fields = Vec::new();
        if output_mode.is_some() {
            while !self.at_cmd_end() {
                let f = self.parse_field_name()?;
                let alias = if self.eat_kw("as") {
                    Some(self.parse_field_name()?)
                } else {
                    None
                };
                output_fields.push((f, alias));
                if self.check(&TokenKind::Comma) {
                    let _ = self.bump();
                }
            }
        }

        Ok(PplCommand::Lookup {
            table,
            join_field,
            join_alias,
            output_mode,
            output_fields,
            span,
        })
    }

    fn parse_subsearch(&mut self) -> Result<PplQuery, SqlError> {
        self.with_depth(|this| {
            let _ = this.expect(&TokenKind::LBracket, "'['")?;
            let query = this.parse_query()?;
            let _ = this.expect(&TokenKind::RBracket, "']'")?;
            Ok(query)
        })
    }

    // ---------- Expressions ----------

    fn parse_expr(&mut self) -> Result<PplExpr, SqlError> {
        Ok(self.parse_expr_h()?.0)
    }

    fn parse_expr_h(&mut self) -> Result<(PplExpr, usize), SqlError> {
        self.with_depth(Self::parse_or_h)
    }

    fn parse_or_h(&mut self) -> Result<(PplExpr, usize), SqlError> {
        let mut items = vec![self.parse_and_h()?];
        let mut spans = Vec::new();
        while self.check(&TokenKind::OrOr) || self.check_kw("or") {
            spans.push(self.bump().span);
            items.push(self.parse_and_h()?);
        }
        let (expr, h) = balance_ppl_binary(PplBinaryOp::Or, items, spans);
        Ok((expr, self.check_height(h)?))
    }

    fn parse_and_h(&mut self) -> Result<(PplExpr, usize), SqlError> {
        let mut items = vec![self.parse_not_h()?];
        let mut spans = Vec::new();
        while self.check(&TokenKind::AndAnd) || self.check_kw("and") {
            spans.push(self.bump().span);
            items.push(self.parse_not_h()?);
        }
        let (expr, h) = balance_ppl_binary(PplBinaryOp::And, items, spans);
        Ok((expr, self.check_height(h)?))
    }

    fn parse_not_h(&mut self) -> Result<(PplExpr, usize), SqlError> {
        if self.check(&TokenKind::Bang) || self.check_kw("not") {
            return self.with_depth(|this| {
                let op_span = this.bump().span;
                let (expr, inner_h) = this.parse_not_h()?;
                let h = this.check_height(inner_h.saturating_add(1))?;
                Ok((
                    PplExpr::Unary {
                        op: PplUnaryOp::Not,
                        expr: Box::new(expr),
                        span: op_span,
                    },
                    h,
                ))
            });
        }
        self.parse_comparison_h()
    }

    fn parse_comparison_h(&mut self) -> Result<(PplExpr, usize), SqlError> {
        let (mut left, mut left_h) = self.parse_additive_h()?;

        loop {
            if self.check_kw("is") {
                let op_span = self.bump().span;
                let negated = self.eat_kw("not");
                let _ = self.expect_kw("null")?;
                left_h = self.check_height(left_h.saturating_add(1))?;
                left = PplExpr::IsNull {
                    expr: Box::new(left),
                    negated,
                    span: op_span,
                };
                continue;
            }

            if self.check_kw("like") {
                let op_span = self.bump().span;
                let (right, right_h) = self.parse_additive_h()?;
                left_h = self.check_height(left_h.max(right_h).saturating_add(1))?;
                left = PplExpr::Binary {
                    op: PplBinaryOp::Like,
                    left: Box::new(left),
                    right: Box::new(right),
                    span: op_span,
                };
                continue;
            }

            if self.check_kw("in") || (self.check_kw("not") && self.check_kw_at(1, "in")) {
                let negated = self.eat_kw("not");
                let op_span = self.expect_kw("in")?;
                if self.check(&TokenKind::LBracket) {
                    // Distinguish `[ search ... ]` / `[ source=... ]` subsearch from array list `[a, b]`.
                    if self.check_kw_at(1, "search")
                        || self.check_kw_at(1, "source")
                        || self.check_kw_at(1, "index")
                        || self.check_kw_at(1, "describe")
                        || self.check_kw_at(1, "explain")
                    {
                        let subsearch = self.parse_subsearch()?;
                        left_h = self.check_height(left_h.saturating_add(1))?;
                        left = PplExpr::InSubsearch {
                            expr: Box::new(left),
                            negated,
                            subsearch: Box::new(subsearch),
                            span: op_span,
                        };
                    } else {
                        let _ = self.bump(); // '['
                        let (values, list_h) = self.parse_expr_list_h(&TokenKind::RBracket)?;
                        let _ = self.expect(&TokenKind::RBracket, "']'")?;
                        left_h = self.check_height(left_h.max(list_h).saturating_add(1))?;
                        left = PplExpr::InList {
                            expr: Box::new(left),
                            negated,
                            values,
                            span: op_span,
                        };
                    }
                } else {
                    let _ = self.expect(&TokenKind::LParen, "'('")?;
                    let (values, list_h) = self.parse_expr_list_h(&TokenKind::RParen)?;
                    let _ = self.expect(&TokenKind::RParen, "')'")?;
                    left_h = self.check_height(left_h.max(list_h).saturating_add(1))?;
                    left = PplExpr::InList {
                        expr: Box::new(left),
                        negated,
                        values,
                        span: op_span,
                    };
                }
                continue;
            }

            let op = match self.peek().kind {
                TokenKind::Eq | TokenKind::EqEq => PplBinaryOp::Eq,
                TokenKind::NotEq => PplBinaryOp::NotEq,
                TokenKind::Lt => PplBinaryOp::Lt,
                TokenKind::LtEq => PplBinaryOp::LtEq,
                TokenKind::Gt => PplBinaryOp::Gt,
                TokenKind::GtEq => PplBinaryOp::GtEq,
                _ => break,
            };
            let op_span = self.bump().span;
            let (right, right_h) = self.parse_additive_h()?;
            left_h = self.check_height(left_h.max(right_h).saturating_add(1))?;
            left = PplExpr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span: op_span,
            };
        }

        Ok((left, left_h))
    }

    fn parse_additive_h(&mut self) -> Result<(PplExpr, usize), SqlError> {
        let (mut left, mut left_h) = self.parse_multiplicative_h()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => PplBinaryOp::Add,
                TokenKind::Minus => PplBinaryOp::Sub,
                _ => break,
            };
            let op_span = self.bump().span;
            let (right, right_h) = self.parse_multiplicative_h()?;
            left_h = self.check_height(left_h.max(right_h).saturating_add(1))?;
            left = PplExpr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span: op_span,
            };
        }
        Ok((left, left_h))
    }

    fn parse_multiplicative_h(&mut self) -> Result<(PplExpr, usize), SqlError> {
        let (mut left, mut left_h) = self.parse_unary_h()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => PplBinaryOp::Mul,
                TokenKind::Slash => PplBinaryOp::Div,
                TokenKind::Percent => PplBinaryOp::Mod,
                _ => break,
            };
            let op_span = self.bump().span;
            let (right, right_h) = self.parse_unary_h()?;
            left_h = self.check_height(left_h.max(right_h).saturating_add(1))?;
            left = PplExpr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span: op_span,
            };
        }
        Ok((left, left_h))
    }

    fn parse_unary_h(&mut self) -> Result<(PplExpr, usize), SqlError> {
        match self.peek().kind {
            TokenKind::Minus => self.with_depth(|this| {
                let op_span = this.bump().span;
                let (expr, inner_h) = this.parse_unary_h()?;
                let h = this.check_height(inner_h.saturating_add(1))?;
                Ok((
                    PplExpr::Unary {
                        op: PplUnaryOp::Neg,
                        expr: Box::new(expr),
                        span: op_span,
                    },
                    h,
                ))
            }),
            TokenKind::Plus => self.with_depth(|this| {
                let op_span = this.bump().span;
                let (expr, inner_h) = this.parse_unary_h()?;
                let h = this.check_height(inner_h.saturating_add(1))?;
                Ok((
                    PplExpr::Unary {
                        op: PplUnaryOp::Pos,
                        expr: Box::new(expr),
                        span: op_span,
                    },
                    h,
                ))
            }),
            _ => self.parse_primary_h(),
        }
    }

    fn parse_primary_h(&mut self) -> Result<(PplExpr, usize), SqlError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::IntLit(n) => {
                let _ = self.bump();
                Ok((PplExpr::Literal(PplLiteral::Int(n), tok.span), 1))
            }
            TokenKind::FloatLit(f) => {
                let _ = self.bump();
                Ok((PplExpr::Literal(PplLiteral::Float(f), tok.span), 1))
            }
            TokenKind::StringLit(s) => {
                let _ = self.bump();
                Ok((PplExpr::Literal(PplLiteral::String(s), tok.span), 1))
            }
            TokenKind::DurationLit(n, u) => {
                let _ = self.bump();
                Ok((PplExpr::Literal(PplLiteral::Duration(n, u), tok.span), 1))
            }
            TokenKind::LParen => {
                let _ = self.bump();
                let inner = self.parse_expr_h()?;
                let _ = self.expect(&TokenKind::RParen, "')'")?;
                Ok(inner)
            }
            TokenKind::LBracket => {
                if self.check_kw_at(1, "search")
                    || self.check_kw_at(1, "source")
                    || self.check_kw_at(1, "describe")
                    || self.check_kw_at(1, "explain")
                {
                    let sub = self.parse_subsearch()?;
                    Ok((PplExpr::Subsearch(Box::new(sub), tok.span), 1))
                } else {
                    let _ = self.bump();
                    let (elements, max_h) = self.parse_expr_list_h(&TokenKind::RBracket)?;
                    let _ = self.expect(&TokenKind::RBracket, "']'")?;
                    let h = self.check_height(max_h.saturating_add(1))?;
                    Ok((
                        PplExpr::Array {
                            elements,
                            span: tok.span,
                        },
                        h,
                    ))
                }
            }
            TokenKind::BacktickIdent(_) => {
                let name = self.parse_field_name()?;
                Ok((PplExpr::Field(name, tok.span), 1))
            }
            TokenKind::Star => {
                let _ = self.bump();
                Ok((PplExpr::Field("*".to_string(), tok.span), 1))
            }
            TokenKind::Ident(ref s) => {
                if s.eq_ignore_ascii_case("true") && self.peek_at(1).kind != TokenKind::LParen {
                    let _ = self.bump();
                    return Ok((PplExpr::Literal(PplLiteral::Bool(true), tok.span), 1));
                }
                if s.eq_ignore_ascii_case("false") && self.peek_at(1).kind != TokenKind::LParen {
                    let _ = self.bump();
                    return Ok((PplExpr::Literal(PplLiteral::Bool(false), tok.span), 1));
                }
                if s.eq_ignore_ascii_case("null") && self.peek_at(1).kind != TokenKind::LParen {
                    let _ = self.bump();
                    return Ok((PplExpr::Literal(PplLiteral::Null, tok.span), 1));
                }

                // Function call: `name(...)`
                if self.peek_at(1).kind == TokenKind::LParen {
                    let name = s.clone();
                    let _ = self.bump();
                    let _ = self.bump(); // '('
                    if name.eq_ignore_ascii_case("span") {
                        let field = self.parse_field_name()?;
                        let _ = self.expect(&TokenKind::Comma, "','")?;
                        let (interval, int_h) = self.parse_expr_h()?;
                        let _ = self.expect(&TokenKind::RParen, "')'")?;
                        let h = self.check_height(int_h.saturating_add(1))?;
                        return Ok((
                            PplExpr::Span {
                                field,
                                interval: Box::new(interval),
                                span: tok.span,
                            },
                            h,
                        ));
                    }
                    let (args, max_h) = self.parse_expr_list_h(&TokenKind::RParen)?;
                    let _ = self.expect(&TokenKind::RParen, "')'")?;
                    let h = self.check_height(max_h.saturating_add(1))?;
                    return Ok((
                        PplExpr::Call {
                            name,
                            args,
                            span: tok.span,
                        },
                        h,
                    ));
                }

                let name = self.parse_field_name()?;
                Ok((PplExpr::Field(name, tok.span), 1))
            }
            _ => Err(SqlError::syntax_at(
                format!(
                    "unexpected token '{}' in expression",
                    describe_token(&tok.kind)
                ),
                tok.span,
            )),
        }
    }

    fn parse_expr_list_h(
        &mut self,
        terminator: &TokenKind,
    ) -> Result<(Vec<PplExpr>, usize), SqlError> {
        let mut items = Vec::new();
        let mut max_h = 0usize;
        if self.check(terminator) {
            return Ok((items, max_h));
        }
        loop {
            let (item, item_h) = self.parse_expr_h()?;
            max_h = max_h.max(item_h);
            items.push(item);
            if self.check(&TokenKind::Comma) {
                let _ = self.bump();
            } else {
                break;
            }
        }
        Ok((items, max_h))
    }

    fn parse_bool_value(&mut self) -> Result<bool, SqlError> {
        let tok = self.peek().clone();
        match &tok.kind {
            TokenKind::Ident(s) if s.eq_ignore_ascii_case("true") => {
                let _ = self.bump();
                Ok(true)
            }
            TokenKind::Ident(s) if s.eq_ignore_ascii_case("false") => {
                let _ = self.bump();
                Ok(false)
            }
            _ => Err(SqlError::syntax_at(
                format!(
                    "expected boolean 'true' or 'false', found '{}'",
                    describe_token(&tok.kind)
                ),
                tok.span,
            )),
        }
    }

    fn parse_u64_value(&mut self) -> Result<u64, SqlError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::IntLit(n) if n >= 0 => {
                let _ = self.bump();
                Ok(n as u64)
            }
            _ => Err(SqlError::syntax_at(
                format!(
                    "expected non-negative integer, found '{}'",
                    describe_token(&tok.kind)
                ),
                tok.span,
            )),
        }
    }

    fn expect_string(&mut self) -> Result<String, SqlError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::StringLit(s) => {
                let _ = self.bump();
                Ok(s)
            }
            _ => Err(SqlError::syntax_at(
                format!(
                    "expected string literal, found '{}'",
                    describe_token(&tok.kind)
                ),
                tok.span,
            )),
        }
    }

    fn parse_field_or_string(&mut self) -> Result<String, SqlError> {
        if let TokenKind::StringLit(s) = &self.peek().kind {
            let s = s.clone();
            let _ = self.bump();
            return Ok(s);
        }
        self.parse_field_name()
    }
}

/// Folds a run of associative PPL logical operands pairwise into a balanced tree.
fn balance_ppl_binary(
    op: PplBinaryOp,
    mut items: Vec<(PplExpr, usize)>,
    mut spans: Vec<Span>,
) -> (PplExpr, usize) {
    while items.len() > 1 {
        let mut next_items = Vec::with_capacity(items.len().div_ceil(2));
        let mut next_spans = Vec::with_capacity(spans.len() / 2);
        let mut item_iter = items.into_iter();
        let mut span_iter = spans.into_iter();
        while let Some((left, lh)) = item_iter.next() {
            if let Some((right, rh)) = item_iter.next() {
                let span = span_iter.next().expect("one span per pair");
                next_items.push((
                    PplExpr::Binary {
                        op,
                        left: Box::new(left),
                        right: Box::new(right),
                        span,
                    },
                    lh.max(rh).saturating_add(1),
                ));
                if let Some(carry) = span_iter.next() {
                    next_spans.push(carry);
                }
            } else {
                next_items.push((left, lh));
            }
        }
        items = next_items;
        spans = next_spans;
    }
    items.pop().expect("non-empty operand run")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_deeply_nested_expressions_and_subsearches() {
        let handle = std::thread::Builder::new()
            .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
            .spawn(|| {
                let nested_parens = format!(
                    "search source=idx | where {}a = 1{}",
                    "(".repeat(512),
                    ")".repeat(512)
                );
                let err = parse_ppl(&nested_parens).expect_err("deep parens must fail");
                assert!(err.to_string().contains("depth"), "unexpected error: {err}");

                let nested_subsearch = format!(
                    "search source=idx | where a IN {}[search source=idx]{}",
                    "[search source=idx | where a IN ".repeat(200),
                    "]".repeat(200)
                );
                let err = parse_ppl(&nested_subsearch).expect_err("deep subsearch must fail");
                assert!(err.to_string().contains("depth"), "unexpected error: {err}");

                let nested_brackets = format!(
                    "search source=idx | where a = {}1{}",
                    "[".repeat(512),
                    "]".repeat(512)
                );
                let err = parse_ppl(&nested_brackets).expect_err("deep brackets must fail");
                assert!(err.to_string().contains("depth"), "unexpected error: {err}");
            })
            .expect("spawn");
        handle.join().expect("thread must not overflow");
    }
}
