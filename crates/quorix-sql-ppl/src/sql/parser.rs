//! Recursive-descent and Pratt parser for OpenSearch 3.10.1 SQL.

use super::ast::{
    BinaryOp, DataType, Expr, JoinClause, JoinKind, Literal, NullsOrder, OrderByItem, SelectItem,
    SelectStmt, SetOperator, SortDir, Statement, TableRef, UnaryOp,
};
use super::error::{Span, SqlError};
use super::lexer::{Lexer, NumberLiteral, Token, TokenKind};

const MAX_DEPTH: usize = 64;
/// Height of an expression tree. A chain such as `a AND b AND c` grows by one level per operator
/// without nesting in the text, and DataFusion goes down one level of the stack for each of them.
const MAX_HEIGHT: usize = 512;
/// `UNION` clauses in a row; each of them is a level of the plan.
const MAX_UNIONS: usize = 256;

/// Stateful SQL parser backed directly by [`Lexer`] so table-name positions
/// can scan unquoted hyphenated and wildcard index patterns safely.
pub struct Parser<'a> {
    lexer: Lexer<'a>,
    current: Token,
    depth: usize,
    last_height: usize,
}

impl<'a> Parser<'a> {
    /// Creates a new [`Parser`] for the given SQL input.
    pub fn new(input: &'a str) -> Result<Self, SqlError> {
        let mut lexer = Lexer::new(input);
        let current = lexer.next_token()?;
        Ok(Self {
            lexer,
            current,
            depth: 0,
            last_height: 0,
        })
    }

    fn record_height(&mut self, height: usize) -> Result<(), SqlError> {
        self.check_height(height)?;
        self.last_height = height;
        Ok(())
    }

    fn enter_depth(&mut self) -> Result<(), SqlError> {
        if self.depth >= MAX_DEPTH {
            return Err(SqlError::syntax_at(
                format!("Query nesting depth exceeded maximum of {MAX_DEPTH}"),
                self.current.span,
            ));
        }
        self.depth += 1;
        Ok(())
    }

    fn check_height(&self, height: usize) -> Result<usize, SqlError> {
        if height > MAX_HEIGHT {
            return Err(SqlError::syntax_at(
                format!("Query expression exceeded maximum of {MAX_HEIGHT} chained operators"),
                self.current.span,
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
                format!("Query nesting depth exceeded maximum of {MAX_DEPTH}"),
                self.current.span,
            ));
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    /// Parses a complete single OpenSearch SQL statement (optional trailing `;`).
    pub fn parse_statement(input: &'a str) -> Result<Statement, SqlError> {
        let mut parser = Self::new(input)?;
        if parser.current.kind == TokenKind::Eof {
            return Err(SqlError::syntax_at("Empty SQL query", parser.current.span));
        }
        let stmt = parser.parse_stmt()?;
        // Allow an optional trailing semicolon.
        if parser.current.kind == TokenKind::Semicolon {
            parser.advance()?;
        }
        if parser.current.kind != TokenKind::Eof {
            return Err(SqlError::syntax_at(
                format!("Unexpected token {}", parser.current.kind.describe()),
                parser.current.span,
            ));
        }
        Ok(stmt)
    }

    fn advance(&mut self) -> Result<Token, SqlError> {
        let next = self.lexer.next_token()?;
        Ok(std::mem::replace(&mut self.current, next))
    }

    fn sync_from_lexer(&mut self) -> Result<(), SqlError> {
        self.current = self.lexer.next_token()?;
        Ok(())
    }

    fn rewind_to(&mut self, span: Span) -> Result<(), SqlError> {
        self.lexer.restore(span);
        self.sync_from_lexer()
    }

    fn is_kw(&self, kw: &str) -> bool {
        self.current.kind.is_keyword(kw)
    }

    fn eat_kw(&mut self, kw: &str) -> Result<bool, SqlError> {
        if self.is_kw(kw) {
            self.advance()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<Token, SqlError> {
        if self.is_kw(kw) {
            self.advance()
        } else {
            Err(SqlError::syntax_at(
                format!(
                    "Expected keyword `{kw}`, found {}",
                    self.current.kind.describe()
                ),
                self.current.span,
            ))
        }
    }

    fn expect(&mut self, kind: &TokenKind) -> Result<Token, SqlError> {
        if &self.current.kind == kind {
            self.advance()
        } else {
            Err(SqlError::syntax_at(
                format!(
                    "Expected {}, found {}",
                    kind.describe(),
                    self.current.kind.describe()
                ),
                self.current.span,
            ))
        }
    }

    fn parse_stmt(&mut self) -> Result<Statement, SqlError> {
        if self.is_kw("EXPLAIN") {
            self.advance()?;
            let inner = self.with_depth(Self::parse_stmt)?;
            return Ok(Statement::Explain(Box::new(inner)));
        }
        if self.is_kw("SHOW") {
            return self.parse_show_tables();
        }
        if self.is_kw("DESCRIBE") || self.is_kw("DESC") {
            return self.parse_describe_tables();
        }
        self.parse_query_stmt()
    }

    fn parse_show_tables(&mut self) -> Result<Statement, SqlError> {
        self.expect_kw("SHOW")?;
        self.expect_kw("TABLES")?;
        let like = if self.eat_kw("LIKE")? {
            Some(self.parse_pattern_value()?)
        } else {
            None
        };
        Ok(Statement::ShowTables { like })
    }

    fn parse_describe_tables(&mut self) -> Result<Statement, SqlError> {
        self.advance()?; // DESCRIBE | DESC
        if self.eat_kw("TABLES")? {
            let (pattern, like) = if self.eat_kw("LIKE")? {
                (Some(self.parse_pattern_value()?), true)
            } else {
                (None, false)
            };
            return Ok(Statement::DescribeTables { pattern, like });
        }

        let pat_tok = self.read_index_pattern_token()?;
        let pattern = match pat_tok.kind {
            TokenKind::IndexPattern(s)
            | TokenKind::BacktickIdent(s)
            | TokenKind::DoubleQuotedIdent(s)
            | TokenKind::StringLit(s)
            | TokenKind::Ident(s) => s,
            other => {
                return Err(SqlError::syntax_at(
                    format!(
                        "Expected index name after DESCRIBE, found {}",
                        other.describe()
                    ),
                    pat_tok.span,
                ));
            }
        };
        self.sync_from_lexer()?;
        Ok(Statement::DescribeTables {
            pattern: Some(pattern),
            like: false,
        })
    }

    /// Reads an index pattern token starting at `self.current.span`.
    fn read_index_pattern_token(&mut self) -> Result<Token, SqlError> {
        self.lexer.restore(self.current.span);
        self.lexer.next_index_pattern_token()
    }

    fn parse_pattern_value(&mut self) -> Result<String, SqlError> {
        let tok = self.read_index_pattern_token()?;
        let value = match tok.kind {
            TokenKind::StringLit(s)
            | TokenKind::BacktickIdent(s)
            | TokenKind::DoubleQuotedIdent(s)
            | TokenKind::IndexPattern(s)
            | TokenKind::Ident(s) => s,
            other => {
                return Err(SqlError::syntax_at(
                    format!("Expected pattern after LIKE, found {}", other.describe()),
                    tok.span,
                ));
            }
        };
        self.sync_from_lexer()?;
        Ok(value)
    }

    fn parse_query_stmt(&mut self) -> Result<Statement, SqlError> {
        self.with_depth(Self::parse_query_stmt_inner)
    }

    fn parse_query_stmt_inner(&mut self) -> Result<Statement, SqlError> {
        let mut left = self.parse_select_stmt()?;
        let mut unions = 0usize;

        while self.is_kw("UNION") {
            unions += 1;
            if unions > MAX_UNIONS {
                return Err(SqlError::syntax_at(
                    format!("Query exceeded maximum of {MAX_UNIONS} UNION clauses"),
                    self.current.span,
                ));
            }
            let op = self.parse_union_op()?;
            let right = self.parse_select_stmt()?;
            left = Statement::SetOp {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }

        Ok(left)
    }

    fn parse_union_op(&mut self) -> Result<SetOperator, SqlError> {
        self.advance()?;
        if self.eat_kw("ALL")? {
            Ok(SetOperator::UnionAll)
        } else {
            let _ = self.eat_kw("DISTINCT")?;
            Ok(SetOperator::Union)
        }
    }

    fn parse_select_stmt(&mut self) -> Result<Statement, SqlError> {
        let span = self.current.span;
        self.expect_kw("SELECT")?;
        let distinct = if self.eat_kw("DISTINCT")? {
            true
        } else {
            let _ = self.eat_kw("ALL")?;
            false
        };

        let projections = self.parse_select_list()?;

        let mut from = Vec::new();
        let mut joins = Vec::new();
        if self.eat_kw("FROM")? {
            let first = self.parse_table_ref()?;
            from.push(first);

            loop {
                if self.current.kind == TokenKind::Comma {
                    self.advance()?;
                    from.push(self.parse_table_ref()?);
                    continue;
                }
                if let Some(join) = self.try_parse_join_clause()? {
                    joins.push(join);
                    continue;
                }
                break;
            }
        }

        let where_clause = if self.eat_kw("WHERE")? {
            Some(self.parse_expr(0)?)
        } else {
            None
        };

        let mut group_by = Vec::new();
        if self.eat_kw("GROUP")? {
            self.expect_kw("BY")?;
            loop {
                group_by.push(self.parse_expr(0)?);
                if self.current.kind == TokenKind::Comma {
                    self.advance()?;
                } else {
                    break;
                }
            }
        }

        let having = if self.eat_kw("HAVING")? {
            Some(self.parse_expr(0)?)
        } else {
            None
        };

        let mut order_by = Vec::new();
        if self.eat_kw("ORDER")? {
            self.expect_kw("BY")?;
            loop {
                let expr = self.parse_expr(0)?;
                let dir = if self.eat_kw("DESC")? {
                    SortDir::Desc
                } else {
                    let _ = self.eat_kw("ASC")?;
                    SortDir::Asc
                };
                let nulls = if self.eat_kw("NULLS")? {
                    if self.eat_kw("FIRST")? {
                        Some(NullsOrder::First)
                    } else if self.eat_kw("LAST")? {
                        Some(NullsOrder::Last)
                    } else {
                        return Err(SqlError::syntax_at(
                            "Expected `FIRST` or `LAST` after `NULLS`",
                            self.current.span,
                        ));
                    }
                } else {
                    None
                };
                order_by.push(OrderByItem { expr, dir, nulls });
                if self.current.kind == TokenKind::Comma {
                    self.advance()?;
                } else {
                    break;
                }
            }
        }

        let limit = if self.eat_kw("LIMIT")? {
            Some(self.parse_signed_int("LIMIT")?)
        } else {
            None
        };

        let offset = if self.eat_kw("OFFSET")? {
            Some(self.parse_signed_int("OFFSET")?)
        } else {
            None
        };

        Ok(Statement::Select(Box::new(SelectStmt {
            distinct,
            projections,
            from,
            joins,
            where_clause,
            group_by,
            having,
            order_by,
            limit,
            offset,
            span,
        })))
    }

    fn parse_signed_int(&mut self, clause: &str) -> Result<i64, SqlError> {
        let neg = if self.current.kind == TokenKind::Minus {
            self.advance()?;
            true
        } else {
            false
        };
        let span = self.current.span;
        match &self.current.kind {
            TokenKind::Number(NumberLiteral::Int(v)) => {
                let val = if neg { -*v } else { *v };
                self.advance()?;
                Ok(val)
            }
            other => Err(SqlError::syntax_at(
                format!(
                    "Expected integer after {clause}, found {}",
                    other.describe()
                ),
                span,
            )),
        }
    }

    fn parse_select_list(&mut self) -> Result<Vec<SelectItem>, SqlError> {
        let mut items = Vec::new();
        loop {
            if self.current.kind == TokenKind::Star {
                self.advance()?;
                items.push(SelectItem::Wildcard);
            } else {
                let span = self.current.span;
                // Check for `<qualifier>.*`
                let saved = self.current.span;
                if let TokenKind::Ident(_)
                | TokenKind::BacktickIdent(_)
                | TokenKind::DoubleQuotedIdent(_) = &self.current.kind
                {
                    let mut parts = Vec::new();
                    parts.push(self.consume_ident_text()?);
                    let mut is_qualified_wildcard = false;
                    while self.current.kind == TokenKind::Dot {
                        self.advance()?;
                        if self.current.kind == TokenKind::Star {
                            self.advance()?;
                            is_qualified_wildcard = true;
                            break;
                        }
                        if let TokenKind::Ident(_)
                        | TokenKind::BacktickIdent(_)
                        | TokenKind::DoubleQuotedIdent(_) = &self.current.kind
                        {
                            parts.push(self.consume_ident_text()?);
                        } else {
                            is_qualified_wildcard = false;
                            break;
                        }
                    }
                    if is_qualified_wildcard {
                        items.push(SelectItem::QualifiedWildcard(parts.join(".")));
                    } else {
                        self.rewind_to(saved)?;
                        let expr = self.parse_expr(0)?;
                        let text = self
                            .lexer
                            .slice(span.offset, self.current.span.offset)
                            .trim()
                            .to_owned();
                        let alias = self.parse_optional_alias(true)?;
                        items.push(SelectItem::Expr {
                            expr,
                            alias,
                            span,
                            text,
                        });
                    }
                } else {
                    let expr = self.parse_expr(0)?;
                    let text = self
                        .lexer
                        .slice(span.offset, self.current.span.offset)
                        .trim()
                        .to_owned();
                    let alias = self.parse_optional_alias(true)?;
                    items.push(SelectItem::Expr {
                        expr,
                        alias,
                        span,
                        text,
                    });
                }
            }

            if self.current.kind == TokenKind::Comma {
                self.advance()?;
            } else {
                break;
            }
        }
        Ok(items)
    }

    fn parse_table_ref(&mut self) -> Result<TableRef, SqlError> {
        let tok = self.read_index_pattern_token()?;
        match tok.kind {
            TokenKind::LParen => {
                self.sync_from_lexer()?;
                let query = self.parse_query_stmt()?;
                self.expect(&TokenKind::RParen)?;
                let alias = self.parse_optional_alias(false)?;
                Ok(TableRef::Subquery {
                    query: Box::new(query),
                    alias,
                    span: tok.span,
                })
            }
            TokenKind::IndexPattern(name) | TokenKind::Ident(name) => {
                self.sync_from_lexer()?;
                let alias = self.parse_optional_alias(false)?;
                Ok(TableRef::Index {
                    name,
                    quoted: false,
                    alias,
                    span: tok.span,
                })
            }
            TokenKind::BacktickIdent(name) | TokenKind::DoubleQuotedIdent(name) => {
                self.sync_from_lexer()?;
                let alias = self.parse_optional_alias(false)?;
                Ok(TableRef::Index {
                    name,
                    quoted: true,
                    alias,
                    span: tok.span,
                })
            }
            other => Err(SqlError::syntax_at(
                format!("Expected table or index name, found {}", other.describe()),
                tok.span,
            )),
        }
    }

    fn try_parse_join_clause(&mut self) -> Result<Option<JoinClause>, SqlError> {
        let span = self.current.span;
        let kind = if self.eat_kw("JOIN")? {
            JoinKind::Inner
        } else if self.eat_kw("INNER")? {
            self.expect_kw("JOIN")?;
            JoinKind::Inner
        } else if self.eat_kw("LEFT")? {
            let _ = self.eat_kw("OUTER")?;
            self.expect_kw("JOIN")?;
            JoinKind::Left
        } else if self.eat_kw("RIGHT")? {
            let _ = self.eat_kw("OUTER")?;
            self.expect_kw("JOIN")?;
            JoinKind::Right
        } else if self.eat_kw("FULL")? {
            let _ = self.eat_kw("OUTER")?;
            self.expect_kw("JOIN")?;
            JoinKind::Full
        } else if self.eat_kw("CROSS")? {
            self.expect_kw("JOIN")?;
            JoinKind::Cross
        } else {
            return Ok(None);
        };

        let table = self.parse_table_ref()?;
        let on = if self.eat_kw("ON")? {
            Some(self.parse_expr(0)?)
        } else {
            None
        };

        Ok(Some(JoinClause {
            kind,
            table,
            on,
            span,
        }))
    }

    fn parse_optional_alias(&mut self, is_projection: bool) -> Result<Option<String>, SqlError> {
        if self.eat_kw("AS")? {
            return Ok(Some(self.parse_alias_ident()?));
        }

        match &self.current.kind {
            TokenKind::Ident(s) => {
                let is_clause_kw = is_reserved_clause_keyword(s, is_projection);
                if is_clause_kw {
                    Ok(None)
                } else {
                    let alias = s.clone();
                    self.advance()?;
                    Ok(Some(alias))
                }
            }
            TokenKind::BacktickIdent(s) | TokenKind::DoubleQuotedIdent(s) => {
                let alias = s.clone();
                self.advance()?;
                Ok(Some(alias))
            }
            _ => Ok(None),
        }
    }

    fn parse_alias_ident(&mut self) -> Result<String, SqlError> {
        match &self.current.kind {
            TokenKind::Ident(s) | TokenKind::BacktickIdent(s) | TokenKind::DoubleQuotedIdent(s) => {
                let out = s.clone();
                self.advance()?;
                Ok(out)
            }
            other => Err(SqlError::syntax_at(
                format!("Expected alias identifier, found {}", other.describe()),
                self.current.span,
            )),
        }
    }

    fn consume_ident_text(&mut self) -> Result<String, SqlError> {
        match &self.current.kind {
            TokenKind::Ident(s) | TokenKind::BacktickIdent(s) | TokenKind::DoubleQuotedIdent(s) => {
                let out = s.clone();
                self.advance()?;
                Ok(out)
            }
            other => Err(SqlError::syntax_at(
                format!("Expected identifier, found {}", other.describe()),
                self.current.span,
            )),
        }
    }

    // ---- Pratt expression parser ----

    fn parse_expr(&mut self, min_bp: u8) -> Result<Expr, SqlError> {
        self.enter_depth()?;
        let res = self.parse_expr_inner(min_bp);
        self.depth -= 1;
        res
    }

    fn parse_expr_inner(&mut self, min_bp: u8) -> Result<Expr, SqlError> {
        let mut lhs = self.parse_prefix_expr()?;
        let mut lhs_h = self.last_height;

        loop {
            if min_bp <= 30 {
                let (next_lhs, next_h, matched) = self.parse_sql_postfix(lhs, lhs_h)?;
                lhs = next_lhs;
                lhs_h = next_h;
                if matched {
                    continue;
                }
            }

            let Some((op, l_bp, r_bp)) = self.current_infix_op() else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            self.advance()?;
            let rhs = self.parse_expr(r_bp)?;
            lhs_h = lhs_h.max(self.last_height).saturating_add(1);
            self.record_height(lhs_h)?;
            lhs = Expr::BinaryOp {
                op,
                left: Box::new(lhs),
                right: Box::new(rhs),
            };
        }

        self.last_height = lhs_h;
        Ok(lhs)
    }

    #[inline(never)]
    fn parse_sql_postfix(
        &mut self,
        lhs: Expr,
        lhs_h: usize,
    ) -> Result<(Expr, usize, bool), SqlError> {
        if self.is_kw("IS") {
            self.advance()?;
            let negated = self.eat_kw("NOT")?;
            self.expect_kw("NULL")?;
            let h = lhs_h.saturating_add(1);
            self.record_height(h)?;
            return Ok((
                Expr::IsNull {
                    expr: Box::new(lhs),
                    negated,
                },
                h,
                true,
            ));
        }
        let saved = self.current.span;
        let negated = self.eat_kw("NOT")?;
        if self.is_kw("IN") {
            self.advance()?;
            let expr = self.parse_in_rhs(lhs, lhs_h, negated)?;
            return Ok((expr, self.last_height, true));
        }
        if self.is_kw("BETWEEN") {
            self.advance()?;
            let expr = self.parse_between_rhs(lhs, lhs_h, negated)?;
            return Ok((expr, self.last_height, true));
        }
        if self.is_kw("LIKE") || self.is_kw("ILIKE") {
            let case_insensitive = self.is_kw("ILIKE");
            self.advance()?;
            let pattern = self.parse_expr(31)?;
            let h = lhs_h.max(self.last_height).saturating_add(1);
            self.record_height(h)?;
            return Ok((
                Expr::Like {
                    expr: Box::new(lhs),
                    pattern: Box::new(pattern),
                    negated,
                    case_insensitive,
                },
                h,
                true,
            ));
        }
        if negated {
            self.rewind_to(saved)?;
        }
        Ok((lhs, lhs_h, false))
    }

    fn current_infix_op(&self) -> Option<(BinaryOp, u8, u8)> {
        match &self.current.kind {
            TokenKind::Ident(s) if s.eq_ignore_ascii_case("OR") => Some((BinaryOp::Or, 10, 11)),
            TokenKind::Ident(s) if s.eq_ignore_ascii_case("AND") => Some((BinaryOp::And, 20, 21)),
            TokenKind::Ident(s) if s.eq_ignore_ascii_case("REGEXP") => {
                Some((BinaryOp::Regexp, 30, 31))
            }
            TokenKind::Eq => Some((BinaryOp::Eq, 30, 31)),
            TokenKind::NotEq => Some((BinaryOp::NotEq, 30, 31)),
            TokenKind::Lt => Some((BinaryOp::Lt, 30, 31)),
            TokenKind::LtEq => Some((BinaryOp::LtEq, 30, 31)),
            TokenKind::Gt => Some((BinaryOp::Gt, 30, 31)),
            TokenKind::GtEq => Some((BinaryOp::GtEq, 30, 31)),
            TokenKind::Concat => Some((BinaryOp::Concat, 40, 41)),
            TokenKind::Plus => Some((BinaryOp::Add, 50, 51)),
            TokenKind::Minus => Some((BinaryOp::Sub, 50, 51)),
            TokenKind::Star => Some((BinaryOp::Mul, 60, 61)),
            TokenKind::Slash => Some((BinaryOp::Div, 60, 61)),
            TokenKind::Percent => Some((BinaryOp::Mod, 60, 61)),
            _ => None,
        }
    }

    fn parse_in_rhs(&mut self, lhs: Expr, lhs_h: usize, negated: bool) -> Result<Expr, SqlError> {
        self.expect(&TokenKind::LParen)?;
        if self.is_kw("SELECT") {
            let query = self.parse_query_stmt()?;
            self.expect(&TokenKind::RParen)?;
            self.record_height(lhs_h.saturating_add(1))?;
            return Ok(Expr::InSubquery {
                expr: Box::new(lhs),
                query: Box::new(query),
                negated,
            });
        }

        let mut list = Vec::new();
        let mut max_h = lhs_h;
        loop {
            list.push(self.parse_expr(0)?);
            max_h = max_h.max(self.last_height);
            if self.current.kind == TokenKind::Comma {
                self.advance()?;
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        self.record_height(max_h.saturating_add(1))?;
        Ok(Expr::InList {
            expr: Box::new(lhs),
            list,
            negated,
        })
    }

    fn parse_between_rhs(
        &mut self,
        lhs: Expr,
        lhs_h: usize,
        negated: bool,
    ) -> Result<Expr, SqlError> {
        // Bind tighter than AND so `BETWEEN a AND b` parses `low` without consuming `AND`.
        let low = self.parse_expr(31)?;
        let low_h = self.last_height;
        self.expect_kw("AND")?;
        let high = self.parse_expr(31)?;
        let h = lhs_h.max(low_h).max(self.last_height).saturating_add(1);
        self.record_height(h)?;
        Ok(Expr::Between {
            expr: Box::new(lhs),
            low: Box::new(low),
            high: Box::new(high),
            negated,
        })
    }

    fn parse_prefix_expr(&mut self) -> Result<Expr, SqlError> {
        if self.eat_kw("NOT")? {
            if self.eat_kw("EXISTS")? {
                self.expect(&TokenKind::LParen)?;
                let query = self.parse_query_stmt()?;
                self.expect(&TokenKind::RParen)?;
                self.record_height(1)?;
                return Ok(Expr::Exists {
                    query: Box::new(query),
                    negated: true,
                });
            }
            let inner = self.parse_expr(25)?;
            self.record_height(self.last_height.saturating_add(1))?;
            return Ok(Expr::UnaryOp {
                op: UnaryOp::Not,
                expr: Box::new(inner),
            });
        }

        if self.eat_kw("EXISTS")? {
            self.expect(&TokenKind::LParen)?;
            let query = self.parse_query_stmt()?;
            self.expect(&TokenKind::RParen)?;
            self.record_height(1)?;
            return Ok(Expr::Exists {
                query: Box::new(query),
                negated: false,
            });
        }

        if self.current.kind == TokenKind::Minus {
            self.advance()?;
            let inner = self.parse_expr(70)?;
            self.record_height(self.last_height.saturating_add(1))?;
            return Ok(Expr::UnaryOp {
                op: UnaryOp::Neg,
                expr: Box::new(inner),
            });
        }

        if self.current.kind == TokenKind::Plus {
            self.advance()?;
            let inner = self.parse_expr(70)?;
            self.record_height(self.last_height.saturating_add(1))?;
            return Ok(Expr::UnaryOp {
                op: UnaryOp::Pos,
                expr: Box::new(inner),
            });
        }

        if self.eat_kw("CASE")? {
            return self.parse_case_expr();
        }

        if self.eat_kw("CAST")? {
            return self.parse_cast_expr();
        }

        if self.current.kind == TokenKind::LParen {
            self.advance()?;
            if self.is_kw("SELECT") {
                let query = self.parse_query_stmt()?;
                self.expect(&TokenKind::RParen)?;
                self.record_height(1)?;
                return Ok(Expr::Subquery(Box::new(query)));
            }
            let inner = self.parse_expr(0)?;
            self.expect(&TokenKind::RParen)?;
            return Ok(inner);
        }

        if self.current.kind == TokenKind::LBracket {
            self.advance()?;
            let mut items = Vec::new();
            let mut max_h = 0usize;
            if self.current.kind != TokenKind::RBracket {
                loop {
                    items.push(self.parse_expr(0)?);
                    max_h = max_h.max(self.last_height);
                    if self.current.kind == TokenKind::Comma {
                        self.advance()?;
                    } else {
                        break;
                    }
                }
            }
            self.expect(&TokenKind::RBracket)?;
            self.record_height(max_h.saturating_add(1))?;
            return Ok(Expr::Array(items));
        }

        let span = self.current.span;
        self.last_height = 1;
        match self.current.kind.clone() {
            TokenKind::StringLit(s) => {
                self.advance()?;
                Ok(Expr::Literal(Literal::String(s)))
            }
            TokenKind::Number(NumberLiteral::Int(v)) => {
                self.advance()?;
                Ok(Expr::Literal(Literal::Int(v)))
            }
            TokenKind::Number(NumberLiteral::Float(raw)) => {
                let val = raw.parse::<f64>().map_err(|_| {
                    SqlError::syntax_at(format!("Invalid float literal `{raw}`"), span)
                })?;
                self.advance()?;
                Ok(Expr::Literal(Literal::Float(val)))
            }
            TokenKind::Ident(name) if name.eq_ignore_ascii_case("NULL") => {
                self.advance()?;
                Ok(Expr::Literal(Literal::Null))
            }
            TokenKind::Ident(name) if name.eq_ignore_ascii_case("TRUE") => {
                self.advance()?;
                Ok(Expr::Literal(Literal::Bool(true)))
            }
            TokenKind::Ident(name) if name.eq_ignore_ascii_case("FALSE") => {
                self.advance()?;
                Ok(Expr::Literal(Literal::Bool(false)))
            }
            TokenKind::Ident(_) | TokenKind::BacktickIdent(_) | TokenKind::DoubleQuotedIdent(_) => {
                self.parse_ident_or_call(span)
            }
            other => Err(SqlError::syntax_at(
                format!("Unexpected token {} in expression", other.describe()),
                span,
            )),
        }
    }

    fn parse_case_expr(&mut self) -> Result<Expr, SqlError> {
        let mut max_h = 0usize;
        let operand = if !self.is_kw("WHEN") {
            let op = self.parse_expr(0)?;
            max_h = max_h.max(self.last_height);
            Some(Box::new(op))
        } else {
            None
        };

        let mut when_then = Vec::new();
        while self.eat_kw("WHEN")? {
            let cond = self.parse_expr(0)?;
            max_h = max_h.max(self.last_height);
            self.expect_kw("THEN")?;
            let result = self.parse_expr(0)?;
            max_h = max_h.max(self.last_height);
            when_then.push((cond, result));
        }

        if when_then.is_empty() {
            return Err(SqlError::syntax_at(
                "CASE expression requires at least one WHEN ... THEN branch",
                self.current.span,
            ));
        }

        let else_expr = if self.eat_kw("ELSE")? {
            let el = self.parse_expr(0)?;
            max_h = max_h.max(self.last_height);
            Some(Box::new(el))
        } else {
            None
        };

        self.expect_kw("END")?;
        self.record_height(max_h.saturating_add(1))?;
        Ok(Expr::Case {
            operand,
            when_then,
            else_expr,
        })
    }

    fn parse_cast_expr(&mut self) -> Result<Expr, SqlError> {
        self.expect(&TokenKind::LParen)?;
        let expr = self.parse_expr(0)?;
        let expr_h = self.last_height;
        self.expect_kw("AS")?;
        let type_name = self.consume_ident_text()?;
        self.expect(&TokenKind::RParen)?;
        self.record_height(expr_h.saturating_add(1))?;
        Ok(Expr::Cast {
            expr: Box::new(expr),
            data_type: DataType::from_name(&type_name),
        })
    }

    fn parse_ident_or_call(&mut self, span: Span) -> Result<Expr, SqlError> {
        let first = self.consume_ident_text()?;

        // Function call syntax: `NAME(...)`
        if self.current.kind == TokenKind::LParen {
            self.advance()?;
            if self.current.kind == TokenKind::RParen {
                self.advance()?;
                self.record_height(1)?;
                return Ok(Expr::FunctionCall {
                    name: first,
                    distinct: false,
                    wildcard: false,
                    args: Vec::new(),
                    span,
                });
            }

            if self.current.kind == TokenKind::Star {
                self.advance()?;
                self.expect(&TokenKind::RParen)?;
                self.record_height(1)?;
                return Ok(Expr::FunctionCall {
                    name: first,
                    distinct: false,
                    wildcard: true,
                    args: Vec::new(),
                    span,
                });
            }

            let distinct = self.eat_kw("DISTINCT")?;
            let mut args = Vec::new();
            let mut max_h = 0usize;
            loop {
                args.push(self.parse_function_arg()?);
                max_h = max_h.max(self.last_height);
                if self.current.kind == TokenKind::Comma {
                    self.advance()?;
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
            self.record_height(max_h.saturating_add(1))?;
            return Ok(Expr::FunctionCall {
                name: first,
                distinct,
                wildcard: false,
                args,
                span,
            });
        }

        // Dotted field path: `user.address.city`, `host.name.keyword`
        let mut parts = vec![first];
        while self.current.kind == TokenKind::Dot {
            self.advance()?;
            let part = self.consume_ident_text()?;
            parts.push(part);
        }
        self.last_height = 1;
        Ok(Expr::Identifier(parts.join(".")))
    }

    fn parse_function_arg(&mut self) -> Result<Expr, SqlError> {
        // Support named OpenSearch function options: `operator='AND'`, `fuzziness='AUTO'`.
        if let TokenKind::Ident(opt_name) = self.current.kind.clone() {
            let saved = self.current.span;
            self.advance()?;
            if self.current.kind == TokenKind::Eq {
                self.advance()?;
                let value = self.parse_expr(0)?;
                self.record_height(self.last_height.saturating_add(1))?;
                return Ok(Expr::NamedArg {
                    name: opt_name,
                    value: Box::new(value),
                });
            }
            self.rewind_to(saved)?;
        }
        self.parse_expr(0)
    }
}

fn is_reserved_clause_keyword(word: &str, is_projection: bool) -> bool {
    let upper = word.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "FROM"
            | "WHERE"
            | "GROUP"
            | "HAVING"
            | "ORDER"
            | "LIMIT"
            | "OFFSET"
            | "UNION"
            | "JOIN"
            | "INNER"
            | "LEFT"
            | "RIGHT"
            | "FULL"
            | "CROSS"
            | "ON"
            | "WHEN"
            | "THEN"
            | "ELSE"
            | "END"
            | "AND"
            | "OR"
    ) || (!is_projection && matches!(upper.as_str(), "SET" | "VALUES"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_deeply_nested_expressions_and_subqueries() {
        let nested_parens = format!("SELECT {}1{}", "(".repeat(512), ")".repeat(512));
        let err = Parser::parse_statement(&nested_parens).expect_err("deep parens must fail");
        assert!(err.to_string().contains("depth"), "unexpected error: {err}");

        let nested_arrays = format!("SELECT {}1{}", "[".repeat(512), "]".repeat(512));
        let err = Parser::parse_statement(&nested_arrays).expect_err("deep arrays must fail");
        assert!(err.to_string().contains("depth"), "unexpected error: {err}");
    }
}
