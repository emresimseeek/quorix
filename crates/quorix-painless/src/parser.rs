//! Bounded-depth recursive-descent parser for OpenSearch 3.10.1 Painless.

use crate::ast::{
    AssignOp, BinaryOp, Block, CatchClause, Expr, FunctionDecl, LambdaBody, LambdaParameter,
    Literal, MapEntry, Parameter, PostfixOp, Script, Stmt, TypeRef, UnaryOp, VarDecl,
    VarDeclarator,
};
use crate::error::CompileError;
use crate::lexer::lex;
use crate::token::{Keyword, Span, Token, TokenKind};

/// Maximum nested parser recursion depth (guards against stack-overflow DoS).
pub const MAX_PARSE_DEPTH: usize = 128;

/// Maximum height of chained expressions or `else if` sequences (kept separate from
/// [`MAX_PARSE_DEPTH`] so long flat chains match OpenSearch without unbounded recursion).
pub const MAX_CHAIN_HEIGHT: usize = 1_024;

/// Recursive-descent Painless parser producing a [`Script`] AST.
pub struct Parser<'a> {
    source: &'a str,
    tokens: Vec<Token>,
    index: usize,
    depth: usize,
    last_height: usize,
    last_span: Span,
}

impl<'a> Parser<'a> {
    /// Lexes `source` and creates a parser over the resulting token stream.
    pub fn new(source: &'a str) -> Result<Self, CompileError> {
        let tokens = lex(source)?;
        Ok(Self::from_tokens(source, tokens))
    }

    /// Creates a parser from pre-lexed tokens. The token stream must include a
    /// trailing [`TokenKind::Eof`]; an empty stream gets one synthesized.
    #[must_use]
    pub fn from_tokens(source: &'a str, mut tokens: Vec<Token>) -> Self {
        if tokens.is_empty() {
            tokens.push(Token::new(TokenKind::Eof, Span::new(1, 1, 0, 0)));
        }
        let last_span = tokens[0].span;
        Self {
            source,
            tokens,
            index: 0,
            depth: 0,
            last_height: 0,
            last_span,
        }
    }

    /// Parses the entire token stream into a [`Script`].
    pub fn parse_script(&mut self) -> Result<Script, CompileError> {
        let start = self.current().span;
        let mut statements = Vec::new();
        while !matches!(self.current().kind, TokenKind::Eof) {
            statements.push(self.parse_statement()?);
        }
        let end = self.last_span;
        let span = start.merge(end);
        Ok(Script { statements, span })
    }

    fn current(&self) -> &Token {
        &self.tokens[self.index.min(self.tokens.len() - 1)]
    }

    fn peek(&self, offset: usize) -> &Token {
        let idx = (self.index + offset).min(self.tokens.len() - 1);
        &self.tokens[idx]
    }

    fn advance(&mut self) -> Token {
        let token = self.tokens[self.index.min(self.tokens.len() - 1)].clone();
        self.last_span = token.span;
        if !matches!(token.kind, TokenKind::Eof) && self.index + 1 < self.tokens.len() {
            self.index += 1;
        }
        token
    }

    fn check_keyword(&self, keyword: Keyword) -> bool {
        matches!(self.current().kind, TokenKind::Keyword(k) if k == keyword)
    }

    fn expect_token(&mut self, expected: TokenKind, label: &str) -> Result<Token, CompileError> {
        if self.current().kind == expected {
            Ok(self.advance())
        } else {
            let found = self.current().kind.describe();
            Err(self.error_here(format!("unexpected token {found}; expected {label}")))
        }
    }

    fn expect_keyword(&mut self, keyword: Keyword) -> Result<Token, CompileError> {
        if self.check_keyword(keyword) {
            Ok(self.advance())
        } else {
            let found = self.current().kind.describe();
            Err(self.error_here(format!(
                "unexpected token {found}; expected '{}'",
                keyword.as_str()
            )))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span), CompileError> {
        if let TokenKind::Ident(name) = self.current().kind.clone() {
            let span = self.advance().span;
            Ok((name, span))
        } else {
            let found = self.current().kind.describe();
            Err(self.error_here(format!("expected {what}, found {found}")))
        }
    }

    fn expect_property_name(&mut self) -> Result<(String, Span), CompileError> {
        match self.current().kind.clone() {
            TokenKind::Ident(name) => {
                let span = self.advance().span;
                Ok((name, span))
            }
            TokenKind::Keyword(keyword) => {
                let span = self.advance().span;
                Ok((keyword.as_str().to_owned(), span))
            }
            TokenKind::Int(index) => {
                let span = self.advance().span;
                Ok((index.to_string(), span))
            }
            _ => {
                let found = self.current().kind.describe();
                Err(self.error_here(format!("expected member name, found {found}")))
            }
        }
    }

    fn error_here(&self, reason: impl Into<String>) -> CompileError {
        self.error_for_span(self.current().span, reason)
    }

    fn error_for_span(&self, span: Span, reason: impl Into<String>) -> CompileError {
        let snippet = self
            .source
            .get(span.position..span.end())
            .filter(|s| !s.is_empty())
            .unwrap_or("<eof>")
            .to_owned();
        CompileError::from_span(span, reason, snippet)
    }

    fn record_height(&mut self, height: usize) -> Result<(), CompileError> {
        if height > MAX_CHAIN_HEIGHT {
            return Err(self.error_here(format!(
                "maximum expression chain height of {MAX_CHAIN_HEIGHT} exceeded"
            )));
        }
        self.last_height = height;
        Ok(())
    }

    fn enter_depth(&mut self) -> Result<(), CompileError> {
        if self.depth > MAX_PARSE_DEPTH {
            return Err(
                self.error_here(format!("maximum parse depth of {MAX_PARSE_DEPTH} exceeded"))
            );
        }
        self.depth += 1;
        Ok(())
    }

    fn parse_statement(&mut self) -> Result<Stmt, CompileError> {
        // Avoid double-counting `{ ... }` blocks directly inside control-flow statements so
        // `if (true) { ... }` counts as one nesting level toward `MAX_PARSE_DEPTH`.
        if matches!(self.current().kind, TokenKind::LBrace) {
            let block = self.parse_block()?;
            return Ok(Stmt::Block(block));
        }
        self.enter_depth()?;
        let result = self.parse_statement_inner();
        self.depth -= 1;
        result
    }

    fn parse_statement_inner(&mut self) -> Result<Stmt, CompileError> {
        match self.current().kind.clone() {
            TokenKind::Semicolon => {
                let token = self.advance();
                Ok(Stmt::Empty { span: token.span })
            }
            TokenKind::LBrace => {
                let block = self.parse_block()?;
                Ok(Stmt::Block(block))
            }
            TokenKind::Keyword(Keyword::If) => self.parse_if_statement(),
            TokenKind::Keyword(Keyword::For) => self.parse_for_statement(),
            TokenKind::Keyword(Keyword::While) => self.parse_while_statement(),
            TokenKind::Keyword(Keyword::Do) => self.parse_do_while_statement(),
            TokenKind::Keyword(Keyword::Try) => self.parse_try_statement(),
            TokenKind::Keyword(Keyword::Return) => self.parse_return_statement(),
            TokenKind::Keyword(Keyword::Break) => {
                let start = self.advance().span;
                let end = self.consume_terminator()?;
                Ok(Stmt::Break {
                    span: start.merge(end),
                })
            }
            TokenKind::Keyword(Keyword::Continue) => {
                let start = self.advance().span;
                let end = self.consume_terminator()?;
                Ok(Stmt::Continue {
                    span: start.merge(end),
                })
            }
            TokenKind::Keyword(Keyword::Throw) => {
                let start = self.advance().span;
                let value = self.parse_expression()?;
                let end = self.consume_terminator()?;
                Ok(Stmt::Throw {
                    value,
                    span: start.merge(end),
                })
            }
            _ => {
                if let Some(stmt) = self.try_parse_declaration()? {
                    Ok(stmt)
                } else {
                    self.parse_expression_statement()
                }
            }
        }
    }

    fn parse_expr_statement(&mut self) -> Result<Stmt, CompileError> {
        let expr = self.parse_expression()?;
        let start = expr.span();
        let end = self.consume_terminator()?;
        Ok(Stmt::Expr {
            expr,
            span: start.merge(end),
        })
    }

    /// Alias used internally by statement dispatch.
    fn parse_expression_statement(&mut self) -> Result<Stmt, CompileError> {
        self.parse_expr_statement()
    }

    fn parse_block(&mut self) -> Result<Block, CompileError> {
        let open = self.expect_token(TokenKind::LBrace, "'{'")?;
        let mut statements = Vec::new();
        while !matches!(self.current().kind, TokenKind::RBrace | TokenKind::Eof) {
            statements.push(self.parse_statement()?);
        }
        if matches!(self.current().kind, TokenKind::Eof) {
            return Err(self.error_here("expected '}' to close block"));
        }
        let close = self.expect_token(TokenKind::RBrace, "'}'")?;
        Ok(Block {
            statements,
            span: open.span.merge(close.span),
        })
    }

    fn parse_if_statement(&mut self) -> Result<Stmt, CompileError> {
        let mut branches: Vec<(Span, Expr, Box<Stmt>)> = Vec::new();
        let mut else_branch: Option<Box<Stmt>> = None;
        loop {
            let start = self.advance().span;
            self.expect_token(TokenKind::LParen, "'('")?;
            let condition = self.parse_expression()?;
            self.expect_token(TokenKind::RParen, "')'")?;
            let then_branch = Box::new(self.parse_statement()?);
            branches.push((start, condition, then_branch));
            if branches.len() > MAX_CHAIN_HEIGHT {
                return Err(self.error_here(format!(
                    "maximum if/else-if chain length of {MAX_CHAIN_HEIGHT} exceeded"
                )));
            }
            if !self.check_keyword(Keyword::Else) {
                break;
            }
            self.advance();
            if self.check_keyword(Keyword::If) {
                continue;
            }
            else_branch = Some(Box::new(self.parse_statement()?));
            break;
        }
        let mut end = else_branch
            .as_deref()
            .map_or_else(|| branches.last().expect("non-empty").2.span(), Stmt::span);
        let mut acc = else_branch;
        while let Some((start, condition, then_branch)) = branches.pop() {
            let span = start.merge(end);
            end = span;
            acc = Some(Box::new(Stmt::If {
                condition,
                then_branch,
                else_branch: acc,
                span,
            }));
        }
        Ok(*acc.expect("non-empty if chain"))
    }

    fn parse_while_statement(&mut self) -> Result<Stmt, CompileError> {
        let start = self.advance().span;
        self.expect_token(TokenKind::LParen, "'('")?;
        let condition = self.parse_expression()?;
        self.expect_token(TokenKind::RParen, "')'")?;
        let body = Box::new(self.parse_statement()?);
        let span = start.merge(body.span());
        Ok(Stmt::While {
            condition,
            body,
            span,
        })
    }

    fn parse_do_while_statement(&mut self) -> Result<Stmt, CompileError> {
        let start = self.advance().span;
        let body = Box::new(self.parse_statement()?);
        self.expect_keyword(Keyword::While)?;
        self.expect_token(TokenKind::LParen, "'('")?;
        let condition = self.parse_expression()?;
        self.expect_token(TokenKind::RParen, "')'")?;
        let end = self.consume_terminator()?;
        Ok(Stmt::DoWhile {
            body,
            condition,
            span: start.merge(end),
        })
    }

    fn parse_return_statement(&mut self) -> Result<Stmt, CompileError> {
        let start = self.advance().span;
        if matches!(self.current().kind, TokenKind::Semicolon) {
            let semi = self.advance();
            return Ok(Stmt::Return {
                value: None,
                span: start.merge(semi.span),
            });
        }
        if matches!(self.current().kind, TokenKind::Eof | TokenKind::RBrace) {
            return Ok(Stmt::Return {
                value: None,
                span: start,
            });
        }
        let value = self.parse_expression()?;
        let end = self.consume_terminator()?;
        Ok(Stmt::Return {
            value: Some(value),
            span: start.merge(end),
        })
    }

    fn parse_try_statement(&mut self) -> Result<Stmt, CompileError> {
        let start = self.advance().span;
        let body = self.parse_block()?;
        let mut catches = Vec::new();
        while self.check_keyword(Keyword::Catch) {
            let catch_start = self.advance().span;
            self.expect_token(TokenKind::LParen, "'('")?;
            let mut exception_types = Vec::new();
            loop {
                exception_types.push(self.parse_type()?);
                if matches!(self.current().kind, TokenKind::Pipe) {
                    self.advance();
                } else {
                    break;
                }
            }
            let (name, _) = self.expect_ident("catch variable name")?;
            self.expect_token(TokenKind::RParen, "')'")?;
            let catch_body = self.parse_block()?;
            let catch_span = catch_start.merge(catch_body.span);
            catches.push(CatchClause {
                exception_types,
                name,
                body: catch_body,
                span: catch_span,
            });
        }
        let finally = if self.check_keyword(Keyword::Finally) {
            self.advance();
            Some(self.parse_block()?)
        } else {
            None
        };
        if catches.is_empty() && finally.is_none() {
            return Err(self.error_here("try statement requires a catch or finally block"));
        }
        let end = finally
            .as_ref()
            .map(|block| block.span)
            .or_else(|| catches.last().map(|clause| clause.span))
            .unwrap_or(body.span);
        Ok(Stmt::Try {
            body,
            catches,
            finally,
            span: start.merge(end),
        })
    }

    fn try_parse_foreach_header(
        &mut self,
    ) -> Result<Option<(Option<TypeRef>, String)>, CompileError> {
        let saved_index = self.index;
        let saved_tokens = self.tokens.clone();
        let saved_last = self.last_span;

        if let Some(var_type) = self.try_parse_type()
            && matches!(self.current().kind, TokenKind::Ident(_))
            && matches!(self.peek(1).kind, TokenKind::Colon)
        {
            let (var_name, _) = self.expect_ident("foreach variable name")?;
            self.advance(); // ':'
            return Ok(Some((Some(var_type), var_name)));
        }
        self.index = saved_index;
        self.tokens = saved_tokens;
        self.last_span = saved_last;

        // `for (x in list)`: the variable has no declared type.
        if matches!(self.current().kind, TokenKind::Ident(_))
            && matches!(self.peek(1).kind, TokenKind::Keyword(Keyword::In))
        {
            let (var_name, _) = self.expect_ident("foreach variable name")?;
            self.advance(); // 'in'
            return Ok(Some((None, var_name)));
        }
        Ok(None)
    }

    fn parse_for_statement(&mut self) -> Result<Stmt, CompileError> {
        let start = self.advance().span;
        self.expect_token(TokenKind::LParen, "'('")?;

        if let Some((var_type, var_name)) = self.try_parse_foreach_header()? {
            let iterable = self.parse_expression()?;
            self.expect_token(TokenKind::RParen, "')'")?;
            let body = Box::new(self.parse_statement()?);
            let span = start.merge(body.span());
            return Ok(Stmt::ForEach {
                var_type,
                var_name,
                iterable,
                body,
                span,
            });
        }

        let init = if matches!(self.current().kind, TokenKind::Semicolon) {
            None
        } else {
            Some(Box::new(self.parse_for_init()?))
        };
        self.expect_token(TokenKind::Semicolon, "';'")?;

        let condition = if matches!(self.current().kind, TokenKind::Semicolon) {
            None
        } else {
            Some(self.parse_expression()?)
        };
        self.expect_token(TokenKind::Semicolon, "';'")?;

        let mut update = Vec::new();
        if !matches!(self.current().kind, TokenKind::RParen) {
            loop {
                update.push(self.parse_expression()?);
                if matches!(self.current().kind, TokenKind::Comma) {
                    self.advance();
                } else {
                    break;
                }
            }
        }
        self.expect_token(TokenKind::RParen, "')'")?;

        let body = Box::new(self.parse_statement()?);
        let span = start.merge(body.span());
        Ok(Stmt::For {
            init,
            condition,
            update,
            body,
            span,
        })
    }

    fn parse_for_init(&mut self) -> Result<Stmt, CompileError> {
        let start_span = self.current().span;
        let saved_index = self.index;
        let saved_tokens = self.tokens.clone();
        let saved_last = self.last_span;

        if let Some(var_type) = self.try_parse_type()
            && matches!(self.current().kind, TokenKind::Ident(_))
            && matches!(
                self.peek(1).kind,
                TokenKind::Eq | TokenKind::Comma | TokenKind::Semicolon
            )
        {
            let decl = self.parse_var_decl(var_type, start_span, false)?;
            return Ok(Stmt::VarDecl(decl));
        }
        self.index = saved_index;
        self.tokens = saved_tokens;
        self.last_span = saved_last;

        let expr = self.parse_expression()?;
        let span = expr.span();
        Ok(Stmt::Expr { expr, span })
    }

    fn try_parse_declaration(&mut self) -> Result<Option<Stmt>, CompileError> {
        let start_index = self.index;
        let saved_tokens = self.tokens.clone();
        let saved_last = self.last_span;
        let start_span = self.current().span;
        let mut is_static = false;

        while let TokenKind::Keyword(keyword) = self.current().kind {
            if matches!(keyword, Keyword::Static | Keyword::Final) {
                if keyword == Keyword::Static {
                    is_static = true;
                }
                self.advance();
            } else {
                break;
            }
        }

        if let Some(var_type) = self.try_parse_type()
            && matches!(self.current().kind, TokenKind::Ident(_))
        {
            let next_kind = self.peek(1).kind.clone();
            if matches!(next_kind, TokenKind::LParen) {
                let (name, _) = self.expect_ident("function name")?;
                let parameters = self.parse_parameter_list()?;
                let body = self.parse_block()?;
                let span = start_span.merge(body.span);
                return Ok(Some(Stmt::Function(FunctionDecl {
                    return_type: var_type,
                    name,
                    parameters,
                    body,
                    is_static,
                    span,
                })));
            }
            if matches!(
                next_kind,
                TokenKind::Eq
                    | TokenKind::Comma
                    | TokenKind::Semicolon
                    | TokenKind::Eof
                    | TokenKind::RBrace
            ) {
                let decl = self.parse_var_decl(var_type, start_span, true)?;
                return Ok(Some(Stmt::VarDecl(decl)));
            }
        }

        self.index = start_index;
        self.tokens = saved_tokens;
        self.last_span = saved_last;
        Ok(None)
    }

    fn parse_parameter_list(&mut self) -> Result<Vec<Parameter>, CompileError> {
        self.expect_token(TokenKind::LParen, "'('")?;
        let mut parameters = Vec::new();
        if matches!(self.current().kind, TokenKind::RParen) {
            self.advance();
            return Ok(parameters);
        }
        loop {
            let param_type = self.parse_type()?;
            let (name, name_span) = self.expect_ident("parameter name")?;
            let span = param_type.span.merge(name_span);
            parameters.push(Parameter {
                param_type,
                name,
                span,
            });
            if matches!(self.current().kind, TokenKind::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        self.expect_token(TokenKind::RParen, "')'")?;
        Ok(parameters)
    }

    fn parse_var_decl(
        &mut self,
        var_type: TypeRef,
        start_span: Span,
        consume_semicolon: bool,
    ) -> Result<VarDecl, CompileError> {
        let mut declarators = Vec::new();
        loop {
            let (name, name_span) = self.expect_ident("variable name")?;
            let init = if matches!(self.current().kind, TokenKind::Eq) {
                self.advance();
                Some(self.parse_expression()?)
            } else {
                None
            };
            let declarator_end = init.as_ref().map_or(name_span, Expr::span);
            declarators.push(VarDeclarator {
                name,
                init,
                span: name_span.merge(declarator_end),
            });
            if matches!(self.current().kind, TokenKind::Comma) {
                self.advance();
            } else {
                break;
            }
        }
        let end_span = if consume_semicolon {
            self.consume_terminator()?
        } else {
            declarators
                .last()
                .map_or(start_span, |declarator| declarator.span)
        };
        Ok(VarDecl {
            var_type,
            declarators,
            span: start_span.merge(end_span),
        })
    }

    // ---------------------------------------------------------------------
    // Types
    // ---------------------------------------------------------------------

    fn try_parse_type(&mut self) -> Option<TypeRef> {
        let saved_index = self.index;
        let saved_tokens = self.tokens.clone();
        let saved_last = self.last_span;
        match self.parse_type() {
            Ok(ty) => Some(ty),
            Err(_) => {
                self.index = saved_index;
                self.tokens = saved_tokens;
                self.last_span = saved_last;
                None
            }
        }
    }

    fn parse_type(&mut self) -> Result<TypeRef, CompileError> {
        self.enter_depth()?;
        let result = self.parse_type_inner();
        self.depth -= 1;
        result
    }

    fn parse_type_inner(&mut self) -> Result<TypeRef, CompileError> {
        let mut ty = self.parse_type_base()?;
        while matches!(self.current().kind, TokenKind::LBracket)
            && matches!(self.peek(1).kind, TokenKind::RBracket)
        {
            self.advance();
            let close = self.advance();
            ty.array_dimensions += 1;
            ty.span = ty.span.merge(close.span);
        }
        Ok(ty)
    }

    fn parse_type_base(&mut self) -> Result<TypeRef, CompileError> {
        let start_span = self.current().span;
        let token = self.advance();
        let mut name = match token.kind {
            TokenKind::Keyword(keyword) if keyword.is_type_keyword() => keyword.as_str().to_owned(),
            TokenKind::Ident(ident) => ident,
            _ => {
                return Err(self.error_for_span(
                    token.span,
                    format!("expected type name, found {}", token.kind.describe()),
                ));
            }
        };
        let mut last_span = token.span;

        while matches!(self.current().kind, TokenKind::Dot)
            && matches!(self.peek(1).kind, TokenKind::Ident(_))
        {
            self.advance(); // '.'
            let (segment, segment_span) = self.expect_ident("type name segment")?;
            name.push('.');
            name.push_str(&segment);
            last_span = segment_span;
        }

        let mut type_arguments = Vec::new();
        let mut is_diamond = false;
        if matches!(self.current().kind, TokenKind::Lt) {
            self.advance();
            if matches!(self.current().kind, TokenKind::Gt) {
                let gt = self.advance();
                last_span = gt.span;
                is_diamond = true;
            } else {
                loop {
                    let argument = self.parse_type()?;
                    type_arguments.push(argument);
                    if matches!(self.current().kind, TokenKind::Comma) {
                        self.advance();
                    } else {
                        last_span = self.consume_generic_gt()?;
                        break;
                    }
                }
            }
        }

        Ok(TypeRef {
            name,
            type_arguments,
            array_dimensions: 0,
            is_diamond,
            span: start_span.merge(last_span),
        })
    }

    fn consume_generic_gt(&mut self) -> Result<Span, CompileError> {
        match self.current().kind.clone() {
            TokenKind::Gt => {
                let token = self.advance();
                Ok(token.span)
            }
            TokenKind::Shr => {
                let token = self.tokens[self.index].clone();
                let consumed = Span::new(token.span.line, token.span.col, token.span.position, 1);
                let remaining = Span::new(
                    token.span.line,
                    token.span.col + 1,
                    token.span.position + 1,
                    token.span.length.saturating_sub(1),
                );
                self.tokens[self.index].kind = TokenKind::Gt;
                self.tokens[self.index].span = remaining;
                self.last_span = consumed;
                Ok(consumed)
            }
            TokenKind::UShr => {
                let token = self.tokens[self.index].clone();
                let consumed = Span::new(token.span.line, token.span.col, token.span.position, 1);
                let remaining = Span::new(
                    token.span.line,
                    token.span.col + 1,
                    token.span.position + 1,
                    token.span.length.saturating_sub(1),
                );
                self.tokens[self.index].kind = TokenKind::Shr;
                self.tokens[self.index].span = remaining;
                self.last_span = consumed;
                Ok(consumed)
            }
            TokenKind::Ge => {
                let token = self.tokens[self.index].clone();
                let consumed = Span::new(token.span.line, token.span.col, token.span.position, 1);
                let remaining = Span::new(
                    token.span.line,
                    token.span.col + 1,
                    token.span.position + 1,
                    token.span.length.saturating_sub(1),
                );
                self.tokens[self.index].kind = TokenKind::Eq;
                self.tokens[self.index].span = remaining;
                self.last_span = consumed;
                Ok(consumed)
            }
            _ => Err(self.error_here(format!(
                "unexpected token {}; expected '>' to close type arguments",
                self.current().kind.describe()
            ))),
        }
    }

    // ---------------------------------------------------------------------
    // Expressions
    // ---------------------------------------------------------------------

    fn consume_terminator(&mut self) -> Result<Span, CompileError> {
        if matches!(self.current().kind, TokenKind::Semicolon) {
            Ok(self.advance().span)
        } else if matches!(self.current().kind, TokenKind::Eof | TokenKind::RBrace) {
            Ok(self.current().span)
        } else {
            let found = self.current().kind.describe();
            Err(self.error_here(format!("unexpected token {found}; expected ';'")))
        }
    }

    fn parse_expression(&mut self) -> Result<Expr, CompileError> {
        self.enter_depth()?;
        let result = self.parse_assignment();
        self.depth -= 1;
        result
    }

    fn parse_assignment(&mut self) -> Result<Expr, CompileError> {
        if let Some(lambda) = self.try_parse_lambda()? {
            return Ok(lambda);
        }
        let mut chain: Vec<(AssignOp, Expr, usize)> = Vec::new();
        let mut current = self.parse_conditional()?;
        let mut current_h = self.last_height;
        while let Some(op) = assign_op(&self.current().kind) {
            if !is_assignable(&current) {
                return Err(self.error_for_span(current.span(), "invalid assignment target"));
            }
            self.advance();
            chain.push((op, current, current_h));
            if chain.len() > MAX_CHAIN_HEIGHT {
                return Err(self.error_here(format!(
                    "maximum expression chain height of {MAX_CHAIN_HEIGHT} exceeded"
                )));
            }
            if let Some(lambda) = self.try_parse_lambda()? {
                current = lambda;
                current_h = self.last_height;
                break;
            }
            current = self.parse_conditional()?;
            current_h = self.last_height;
        }
        while let Some((op, target, target_h)) = chain.pop() {
            current_h = target_h.max(current_h).saturating_add(1);
            self.record_height(current_h)?;
            let span = target.span().merge(current.span());
            current = Expr::Assignment {
                op,
                target: Box::new(target),
                value: Box::new(current),
                span,
            };
        }
        self.last_height = current_h;
        Ok(current)
    }

    fn try_parse_lambda(&mut self) -> Result<Option<Expr>, CompileError> {
        if matches!(self.current().kind, TokenKind::Ident(_))
            && matches!(self.peek(1).kind, TokenKind::Arrow)
        {
            let start = self.current().span;
            let (name, name_span) = self.expect_ident("lambda parameter")?;
            self.expect_token(TokenKind::Arrow, "'->'")?;
            let parameters = vec![LambdaParameter {
                param_type: None,
                name,
                span: name_span,
            }];
            let (body, end, body_h) = self.parse_lambda_body()?;
            self.record_height(body_h.saturating_add(1))?;
            return Ok(Some(Expr::Lambda {
                parameters,
                body,
                span: start.merge(end),
            }));
        }

        if matches!(self.current().kind, TokenKind::LParen) && self.paren_followed_by_arrow() {
            let start = self.current().span;
            self.advance(); // '('
            let mut parameters = Vec::new();
            if matches!(self.current().kind, TokenKind::RParen) {
                self.advance();
            } else {
                loop {
                    parameters.push(self.parse_lambda_parameter()?);
                    if matches!(self.current().kind, TokenKind::Comma) {
                        self.advance();
                    } else if matches!(self.current().kind, TokenKind::RParen) {
                        self.advance();
                        break;
                    } else {
                        let found = self.current().kind.describe();
                        return Err(self.error_here(format!(
                            "expected ',' or ')' in lambda parameters, found {found}"
                        )));
                    }
                }
            }
            self.expect_token(TokenKind::Arrow, "'->'")?;
            let (body, end, body_h) = self.parse_lambda_body()?;
            self.record_height(body_h.saturating_add(1))?;
            return Ok(Some(Expr::Lambda {
                parameters,
                body,
                span: start.merge(end),
            }));
        }

        Ok(None)
    }

    fn paren_followed_by_arrow(&self) -> bool {
        let mut depth = 0usize;
        let mut idx = self.index;
        while idx < self.tokens.len() {
            match self.tokens[idx].kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return self
                            .tokens
                            .get(idx + 1)
                            .is_some_and(|token| matches!(token.kind, TokenKind::Arrow));
                    }
                }
                TokenKind::Eof => return false,
                _ => {}
            }
            idx += 1;
        }
        false
    }

    fn parse_lambda_parameter(&mut self) -> Result<LambdaParameter, CompileError> {
        let start = self.current().span;
        if matches!(self.current().kind, TokenKind::Ident(_))
            && matches!(self.peek(1).kind, TokenKind::Comma | TokenKind::RParen)
        {
            let (name, name_span) = self.expect_ident("lambda parameter")?;
            return Ok(LambdaParameter {
                param_type: None,
                name,
                span: start.merge(name_span),
            });
        }
        let param_type = self.parse_type()?;
        let (name, name_span) = self.expect_ident("lambda parameter name")?;
        Ok(LambdaParameter {
            param_type: Some(param_type),
            name,
            span: start.merge(name_span),
        })
    }

    fn parse_lambda_body(&mut self) -> Result<(LambdaBody, Span, usize), CompileError> {
        if matches!(self.current().kind, TokenKind::LBrace) {
            let block = self.parse_block()?;
            let end = block.span;
            Ok((LambdaBody::Block(block), end, 1))
        } else {
            let expr = self.parse_expression()?;
            let end = expr.span();
            Ok((LambdaBody::Expr(Box::new(expr)), end, self.last_height))
        }
    }

    fn parse_conditional(&mut self) -> Result<Expr, CompileError> {
        let mut ternaries: Vec<(Expr, usize, Expr, usize)> = Vec::new();
        let mut expr = self.parse_binary(1)?;
        let mut expr_h = self.last_height;
        loop {
            if matches!(self.current().kind, TokenKind::Question) {
                let start = expr.span();
                self.advance();
                if matches!(self.current().kind, TokenKind::Colon) {
                    self.advance();
                    let right = self.parse_expression()?;
                    let span = start.merge(right.span());
                    expr_h = expr_h.max(self.last_height).saturating_add(1);
                    self.record_height(expr_h)?;
                    expr = Expr::Elvis {
                        left: Box::new(expr),
                        right: Box::new(right),
                        span,
                    };
                    break;
                }
                let then_expr = self.parse_expression()?;
                let then_h = self.last_height;
                self.expect_token(TokenKind::Colon, "':'")?;
                ternaries.push((expr, expr_h, then_expr, then_h));
                if ternaries.len() > MAX_CHAIN_HEIGHT {
                    return Err(self.error_here(format!(
                        "maximum expression chain height of {MAX_CHAIN_HEIGHT} exceeded"
                    )));
                }
                if let Some(lambda) = self.try_parse_lambda()? {
                    expr = lambda;
                    expr_h = self.last_height;
                    break;
                }
                expr = self.parse_binary(1)?;
                expr_h = self.last_height;
            } else if matches!(self.current().kind, TokenKind::QuestionColon) {
                let start = expr.span();
                self.advance();
                let right = self.parse_expression()?;
                let span = start.merge(right.span());
                expr_h = expr_h.max(self.last_height).saturating_add(1);
                self.record_height(expr_h)?;
                expr = Expr::Elvis {
                    left: Box::new(expr),
                    right: Box::new(right),
                    span,
                };
                break;
            } else {
                break;
            }
        }
        while let Some((condition, cond_h, then_expr, then_h)) = ternaries.pop() {
            expr_h = cond_h.max(then_h).max(expr_h).saturating_add(1);
            self.record_height(expr_h)?;
            let span = condition.span().merge(expr.span());
            expr = Expr::Ternary {
                condition: Box::new(condition),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(expr),
                span,
            };
        }
        self.last_height = expr_h;
        Ok(expr)
    }

    fn parse_binary(&mut self, min_precedence: u8) -> Result<Expr, CompileError> {
        let mut left = self.parse_unary()?;
        let mut left_h = self.last_height;
        loop {
            if self.check_keyword(Keyword::InstanceOf) && 7 >= min_precedence {
                self.advance();
                let type_ref = self.parse_type()?;
                let span = left.span().merge(type_ref.span);
                left_h = left_h.saturating_add(1);
                self.record_height(left_h)?;
                left = Expr::InstanceOf {
                    expr: Box::new(left),
                    type_ref,
                    span,
                };
                continue;
            }
            let Some((op, precedence)) = binary_op(&self.current().kind) else {
                break;
            };
            if precedence < min_precedence {
                break;
            }
            // Pairwise-balance `&&` and `||` runs so long boolean expressions preserve exact
            // left-to-right short-circuit order while keeping AST height logarithmic.
            if matches!(op, BinaryOp::And | BinaryOp::Or) {
                let mut items = vec![(left, left_h)];
                while binary_op(&self.current().kind) == Some((op, precedence)) {
                    self.advance();
                    let rhs = self.parse_binary(precedence + 1)?;
                    items.push((rhs, self.last_height));
                }
                let (balanced, height) = balance_binary_run(op, items);
                self.record_height(height)?;
                left = balanced;
                left_h = height;
                continue;
            }
            self.advance();
            let right = self.parse_binary(precedence + 1)?;
            let span = left.span().merge(right.span());
            left_h = left_h.max(self.last_height).saturating_add(1);
            self.record_height(left_h)?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span,
            };
        }
        self.last_height = left_h;
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, CompileError> {
        let token = self.current().clone();
        let unary_op = match token.kind {
            TokenKind::Bang => Some(UnaryOp::Not),
            TokenKind::Tilde => Some(UnaryOp::BitNot),
            TokenKind::Plus => Some(UnaryOp::Pos),
            TokenKind::Minus => Some(UnaryOp::Neg),
            TokenKind::PlusPlus => Some(UnaryOp::PreIncrement),
            TokenKind::MinusMinus => Some(UnaryOp::PreDecrement),
            _ => None,
        };
        if let Some(op) = unary_op {
            self.enter_depth()?;
            self.advance();
            let operand = self.parse_unary();
            self.depth -= 1;
            let operand = operand?;
            let span = token.span.merge(operand.span());
            self.record_height(self.last_height.saturating_add(1))?;
            return Ok(Expr::Unary {
                op,
                operand: Box::new(operand),
                span,
            });
        }
        if matches!(token.kind, TokenKind::LParen)
            && let Some(cast) = self.try_parse_cast()?
        {
            return Ok(cast);
        }
        self.parse_postfix()
    }

    fn try_parse_cast(&mut self) -> Result<Option<Expr>, CompileError> {
        let saved_index = self.index;
        let saved_tokens = self.tokens.clone();
        let saved_last = self.last_span;

        let lparen = self.advance(); // '('
        let Ok(type_ref) = self.parse_type() else {
            self.index = saved_index;
            self.tokens = saved_tokens;
            self.last_span = saved_last;
            return Ok(None);
        };
        if !matches!(self.current().kind, TokenKind::RParen) {
            self.index = saved_index;
            self.tokens = saved_tokens;
            self.last_span = saved_last;
            return Ok(None);
        }
        let next_kind = self.peek(1).kind.clone();
        if !type_may_be_cast(&type_ref) || !can_start_unary(&next_kind) {
            self.index = saved_index;
            self.tokens = saved_tokens;
            self.last_span = saved_last;
            return Ok(None);
        }
        self.advance(); // ')'
        self.enter_depth()?;
        let operand = self.parse_unary();
        self.depth -= 1;
        let operand = operand?;
        let span = lparen.span.merge(operand.span());
        self.record_height(self.last_height.saturating_add(1))?;
        Ok(Some(Expr::Cast {
            type_ref,
            expr: Box::new(operand),
            span,
        }))
    }

    fn parse_postfix(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_primary()?;
        let mut expr_h = self.last_height;
        loop {
            match self.current().kind.clone() {
                TokenKind::LParen => {
                    let start = expr.span();
                    self.advance();
                    let (arguments, close_span, args_h) = self.parse_argument_list_after_open()?;
                    let null_safe = matches!(
                        &expr,
                        Expr::Member {
                            null_safe: true,
                            ..
                        } | Expr::Index {
                            null_safe: true,
                            ..
                        }
                    );
                    let is_method_call = matches!(&expr, Expr::Member { .. });
                    if !is_method_call {
                        expr_h = expr_h.saturating_add(1);
                    }
                    expr_h = expr_h.max(args_h);
                    self.record_height(expr_h)?;
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        arguments,
                        null_safe,
                        span: start.merge(close_span),
                    };
                }
                TokenKind::Dot | TokenKind::QuestionDot => {
                    let null_safe = matches!(self.current().kind, TokenKind::QuestionDot);
                    self.advance();
                    let (property, property_span) = self.expect_property_name()?;
                    let span = expr.span().merge(property_span);
                    expr_h = expr_h.saturating_add(1);
                    self.record_height(expr_h)?;
                    expr = Expr::Member {
                        object: Box::new(expr),
                        property,
                        null_safe,
                        span,
                    };
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.parse_expression()?;
                    let close = self.expect_token(TokenKind::RBracket, "']'")?;
                    let span = expr.span().merge(close.span);
                    expr_h = expr_h.max(self.last_height).saturating_add(1);
                    self.record_height(expr_h)?;
                    expr = Expr::Index {
                        object: Box::new(expr),
                        index: Box::new(index),
                        null_safe: false,
                        span,
                    };
                }
                TokenKind::PlusPlus => {
                    let token = self.advance();
                    let span = expr.span().merge(token.span);
                    expr_h = expr_h.saturating_add(1);
                    self.record_height(expr_h)?;
                    expr = Expr::Postfix {
                        op: PostfixOp::Increment,
                        operand: Box::new(expr),
                        span,
                    };
                }
                TokenKind::MinusMinus => {
                    let token = self.advance();
                    let span = expr.span().merge(token.span);
                    expr_h = expr_h.saturating_add(1);
                    self.record_height(expr_h)?;
                    expr = Expr::Postfix {
                        op: PostfixOp::Decrement,
                        operand: Box::new(expr),
                        span,
                    };
                }
                TokenKind::ColonColon => {
                    let start = expr.span();
                    self.advance();
                    let (method, method_span) = self.expect_property_name()?;
                    expr_h = expr_h.saturating_add(1);
                    self.record_height(expr_h)?;
                    expr = Expr::MethodRef {
                        receiver: Box::new(expr),
                        method,
                        span: start.merge(method_span),
                    };
                }
                _ => break,
            }
        }
        self.last_height = expr_h;
        Ok(expr)
    }

    fn parse_argument_list_after_open(&mut self) -> Result<(Vec<Expr>, Span, usize), CompileError> {
        let mut arguments = Vec::new();
        let mut max_h = 0usize;
        if matches!(self.current().kind, TokenKind::RParen) {
            let close = self.advance();
            return Ok((arguments, close.span, max_h));
        }
        loop {
            arguments.push(self.parse_expression()?);
            max_h = max_h.max(self.last_height);
            if matches!(self.current().kind, TokenKind::Comma) {
                self.advance();
            } else {
                let close = self.expect_token(TokenKind::RParen, "')'")?;
                return Ok((arguments, close.span, max_h));
            }
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, CompileError> {
        let token = self.current().clone();
        let span = token.span;
        self.last_height = 1;
        match token.kind {
            TokenKind::Int(value) => {
                self.advance();
                Ok(Expr::Literal {
                    value: Literal::Int(value),
                    span,
                })
            }
            TokenKind::Long(value) => {
                self.advance();
                Ok(Expr::Literal {
                    value: Literal::Long(value),
                    span,
                })
            }
            TokenKind::Float(value) => {
                self.advance();
                Ok(Expr::Literal {
                    value: Literal::Float(value),
                    span,
                })
            }
            TokenKind::Double(value) => {
                self.advance();
                Ok(Expr::Literal {
                    value: Literal::Double(value),
                    span,
                })
            }
            TokenKind::String(value) => {
                self.advance();
                Ok(Expr::Literal {
                    value: Literal::String(value),
                    span,
                })
            }
            TokenKind::Regex(regex) => {
                self.advance();
                Ok(Expr::Literal {
                    value: Literal::Regex(regex),
                    span,
                })
            }
            TokenKind::Ident(name) => {
                self.advance();
                Ok(Expr::Ident { name, span })
            }
            TokenKind::Keyword(Keyword::True) => {
                self.advance();
                Ok(Expr::Literal {
                    value: Literal::Bool(true),
                    span,
                })
            }
            TokenKind::Keyword(Keyword::False) => {
                self.advance();
                Ok(Expr::Literal {
                    value: Literal::Bool(false),
                    span,
                })
            }
            TokenKind::Keyword(Keyword::Null) => {
                self.advance();
                Ok(Expr::Literal {
                    value: Literal::Null,
                    span,
                })
            }
            TokenKind::Keyword(Keyword::This) => {
                self.advance();
                Ok(Expr::This { span })
            }
            TokenKind::Keyword(Keyword::Super) => {
                self.advance();
                Ok(Expr::Super { span })
            }
            TokenKind::Keyword(Keyword::New) => self.parse_new_expression(),
            TokenKind::LParen => {
                self.advance();
                let expr = self.parse_expression()?;
                self.expect_token(TokenKind::RParen, "')'")?;
                Ok(expr)
            }
            TokenKind::LBracket => self.parse_list_or_map_literal(),
            _ => Err(self.error_for_span(
                span,
                format!("unexpected token {} in expression", token.kind.describe()),
            )),
        }
    }

    fn parse_list_or_map_literal(&mut self) -> Result<Expr, CompileError> {
        let open = self.expect_token(TokenKind::LBracket, "'['")?;
        let start = open.span;
        if matches!(self.current().kind, TokenKind::RBracket) {
            let close = self.advance();
            self.record_height(1)?;
            return Ok(Expr::ListLiteral {
                elements: Vec::new(),
                span: start.merge(close.span),
            });
        }
        if matches!(self.current().kind, TokenKind::Colon) {
            self.advance();
            let close = self.expect_token(TokenKind::RBracket, "']'")?;
            self.record_height(1)?;
            return Ok(Expr::MapLiteral {
                entries: Vec::new(),
                span: start.merge(close.span),
            });
        }

        let first = self.parse_expression()?;
        let mut max_h = self.last_height;
        if matches!(self.current().kind, TokenKind::Colon) {
            self.advance();
            let first_value = self.parse_expression()?;
            max_h = max_h.max(self.last_height);
            let first_span = first.span().merge(first_value.span());
            let mut entries = vec![MapEntry {
                key: first,
                value: first_value,
                span: first_span,
            }];
            while matches!(self.current().kind, TokenKind::Comma) {
                self.advance();
                if matches!(self.current().kind, TokenKind::RBracket) {
                    break;
                }
                let key = self.parse_expression()?;
                max_h = max_h.max(self.last_height);
                self.expect_token(TokenKind::Colon, "':'")?;
                let value = self.parse_expression()?;
                max_h = max_h.max(self.last_height);
                let entry_span = key.span().merge(value.span());
                entries.push(MapEntry {
                    key,
                    value,
                    span: entry_span,
                });
            }
            let close = self.expect_token(TokenKind::RBracket, "']'")?;
            self.record_height(max_h.saturating_add(1))?;
            return Ok(Expr::MapLiteral {
                entries,
                span: start.merge(close.span),
            });
        }

        let mut elements = vec![first];
        while matches!(self.current().kind, TokenKind::Comma) {
            self.advance();
            if matches!(self.current().kind, TokenKind::RBracket) {
                break;
            }
            elements.push(self.parse_expression()?);
            max_h = max_h.max(self.last_height);
        }
        let close = self.expect_token(TokenKind::RBracket, "']'")?;
        self.record_height(max_h.saturating_add(1))?;
        Ok(Expr::ListLiteral {
            elements,
            span: start.merge(close.span),
        })
    }

    fn parse_new_expression(&mut self) -> Result<Expr, CompileError> {
        let new_token = self.advance(); // 'new'
        let mut base_type = self.parse_type_base()?;
        if matches!(self.current().kind, TokenKind::LBracket) {
            self.advance();
            let mut max_h = 0usize;
            let size = if matches!(self.current().kind, TokenKind::RBracket) {
                None
            } else {
                let size_expr = self.parse_expression()?;
                max_h = max_h.max(self.last_height);
                Some(Box::new(size_expr))
            };
            let close = self.expect_token(TokenKind::RBracket, "']'")?;
            let mut last_span = close.span;
            let mut more_sizes = Vec::new();
            while matches!(self.current().kind, TokenKind::LBracket) {
                self.advance();
                if size.is_some() {
                    more_sizes.push(self.parse_expression()?);
                    max_h = max_h.max(self.last_height);
                }
                last_span = self.expect_token(TokenKind::RBracket, "']'")?.span;
                base_type.array_dimensions += 1;
            }
            let initializer = if matches!(self.current().kind, TokenKind::LBrace) {
                self.advance();
                let mut elements = Vec::new();
                if matches!(self.current().kind, TokenKind::RBrace) {
                    last_span = self.advance().span;
                } else {
                    loop {
                        elements.push(self.parse_expression()?);
                        max_h = max_h.max(self.last_height);
                        if matches!(self.current().kind, TokenKind::Comma) {
                            self.advance();
                            if matches!(self.current().kind, TokenKind::RBrace) {
                                last_span = self.advance().span;
                                break;
                            }
                        } else {
                            let brace = self.expect_token(TokenKind::RBrace, "'}'")?;
                            last_span = brace.span;
                            break;
                        }
                    }
                }
                Some(elements)
            } else {
                None
            };
            if size.is_none() && initializer.is_none() {
                return Err(self.error_here("array creation requires a dimension or initializer"));
            }
            self.record_height(max_h.saturating_add(1))?;
            return Ok(Expr::NewArray {
                element_type: base_type,
                size,
                more_sizes,
                initializer,
                span: new_token.span.merge(last_span),
            });
        }
        if matches!(self.current().kind, TokenKind::LParen) {
            self.advance();
            let (arguments, close_span, args_h) = self.parse_argument_list_after_open()?;
            self.record_height(args_h.saturating_add(1))?;
            return Ok(Expr::NewObject {
                type_ref: base_type,
                arguments,
                span: new_token.span.merge(close_span),
            });
        }
        let found = self.current().kind.describe();
        Err(self.error_here(format!(
            "expected '(' or '[' after type in new expression, found {found}"
        )))
    }
}

fn balance_binary_run(op: BinaryOp, mut items: Vec<(Expr, usize)>) -> (Expr, usize) {
    while items.len() > 1 {
        let mut next = Vec::with_capacity(items.len().div_ceil(2));
        let mut iter = items.into_iter();
        while let Some((left, lh)) = iter.next() {
            if let Some((right, rh)) = iter.next() {
                let span = left.span().merge(right.span());
                next.push((
                    Expr::Binary {
                        op,
                        left: Box::new(left),
                        right: Box::new(right),
                        span,
                    },
                    lh.max(rh).saturating_add(1),
                ));
            } else {
                next.push((left, lh));
            }
        }
        items = next;
    }
    items.pop().expect("non-empty binary run")
}

fn binary_op(kind: &TokenKind) -> Option<(BinaryOp, u8)> {
    Some(match kind {
        TokenKind::PipePipe => (BinaryOp::Or, 1),
        TokenKind::AmpAmp => (BinaryOp::And, 2),
        TokenKind::Pipe => (BinaryOp::BitOr, 3),
        TokenKind::Caret => (BinaryOp::BitXor, 4),
        TokenKind::Amp => (BinaryOp::BitAnd, 5),
        TokenKind::EqEq => (BinaryOp::Eq, 6),
        TokenKind::BangEq => (BinaryOp::NotEq, 6),
        TokenKind::EqEqEq => (BinaryOp::RefEq, 6),
        TokenKind::BangEqEq => (BinaryOp::RefNotEq, 6),
        TokenKind::Match => (BinaryOp::Match, 6),
        TokenKind::FullMatch => (BinaryOp::FullMatch, 6),
        TokenKind::Lt => (BinaryOp::Lt, 7),
        TokenKind::Le => (BinaryOp::Le, 7),
        TokenKind::Gt => (BinaryOp::Gt, 7),
        TokenKind::Ge => (BinaryOp::Ge, 7),
        TokenKind::Shl => (BinaryOp::Shl, 8),
        TokenKind::Shr => (BinaryOp::Shr, 8),
        TokenKind::UShr => (BinaryOp::UShr, 8),
        TokenKind::Plus => (BinaryOp::Add, 9),
        TokenKind::Minus => (BinaryOp::Sub, 9),
        TokenKind::Star => (BinaryOp::Mul, 10),
        TokenKind::Slash => (BinaryOp::Div, 10),
        TokenKind::Percent => (BinaryOp::Mod, 10),
        _ => return None,
    })
}

fn assign_op(kind: &TokenKind) -> Option<AssignOp> {
    Some(match kind {
        TokenKind::Eq => AssignOp::Assign,
        TokenKind::PlusEq => AssignOp::AddAssign,
        TokenKind::MinusEq => AssignOp::SubAssign,
        TokenKind::StarEq => AssignOp::MulAssign,
        TokenKind::SlashEq => AssignOp::DivAssign,
        TokenKind::PercentEq => AssignOp::ModAssign,
        TokenKind::AmpEq => AssignOp::BitAndAssign,
        TokenKind::PipeEq => AssignOp::BitOrAssign,
        TokenKind::CaretEq => AssignOp::BitXorAssign,
        TokenKind::ShlEq => AssignOp::ShlAssign,
        TokenKind::ShrEq => AssignOp::ShrAssign,
        TokenKind::UShrEq => AssignOp::UShrAssign,
        _ => return None,
    })
}

fn is_assignable(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident { .. } | Expr::Member { .. } | Expr::Index { .. }
    )
}

fn type_may_be_cast(type_ref: &TypeRef) -> bool {
    if type_ref.name == "void" {
        return false;
    }
    if type_ref.name == "def"
        || type_ref.is_primitive()
        || type_ref.array_dimensions > 0
        || !type_ref.type_arguments.is_empty()
        || type_ref.is_diamond
    {
        return true;
    }
    type_ref
        .name
        .rsplit('.')
        .next()
        .and_then(|segment| segment.chars().next())
        .is_some_and(char::is_uppercase)
}

fn can_start_unary(kind: &TokenKind) -> bool {
    match kind {
        TokenKind::Int(_)
        | TokenKind::Long(_)
        | TokenKind::Float(_)
        | TokenKind::Double(_)
        | TokenKind::String(_)
        | TokenKind::Regex(_)
        | TokenKind::Ident(_)
        | TokenKind::LParen
        | TokenKind::LBracket
        | TokenKind::Bang
        | TokenKind::Tilde
        | TokenKind::Plus
        | TokenKind::Minus
        | TokenKind::PlusPlus
        | TokenKind::MinusMinus => true,
        TokenKind::Keyword(keyword) => {
            matches!(
                keyword,
                Keyword::New
                    | Keyword::This
                    | Keyword::Super
                    | Keyword::True
                    | Keyword::False
                    | Keyword::Null
            ) || keyword.is_type_keyword()
        }
        _ => false,
    }
}

/// Parses a complete Painless script into an AST.
pub fn parse(source: &str) -> Result<Script, CompileError> {
    Parser::new(source)?.parse_script()
}

/// Parses a single Painless expression (convenience for callers/tests).
pub fn parse_expression(source: &str) -> Result<Expr, CompileError> {
    let mut parser = Parser::new(source)?;
    let expr = parser.parse_expression()?;
    if !matches!(parser.current().kind, TokenKind::Eof) {
        return Err(parser.error_here(format!(
            "unexpected trailing token {} after expression",
            parser.current().kind.describe()
        )));
    }
    Ok(expr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::RegexLiteral;

    #[test]
    fn parses_expression_script_without_semicolon() {
        let script = parse("doc['likes'].value * params.factor").expect("parse");
        assert_eq!(script.statements.len(), 1);
        let Stmt::Expr { expr, .. } = &script.statements[0] else {
            panic!("expected expression statement");
        };
        assert!(matches!(
            expr,
            Expr::Binary {
                op: BinaryOp::Mul,
                ..
            }
        ));
    }

    #[test]
    fn parses_regex_operators_and_pattern_literals() {
        let script = parse("doc['email'].value =~ /@example\\.com$/i").expect("parse");
        let Stmt::Expr { expr, .. } = &script.statements[0] else {
            panic!("expected expression statement");
        };
        match expr {
            Expr::Binary {
                op: BinaryOp::Match,
                right,
                ..
            } => match &**right {
                Expr::Literal {
                    value: Literal::Regex(RegexLiteral { pattern, flags }),
                    ..
                } => {
                    assert_eq!(pattern, "@example\\.com$");
                    assert_eq!(flags, "i");
                }
                other => panic!("unexpected rhs: {other:?}"),
            },
            other => panic!("unexpected expr: {other:?}"),
        }
    }

    #[test]
    fn parses_control_flow_lambdas_and_types() {
        let source = r#"
            Map<String, List<Integer>> rows = params.rows;
            int total = 0;
            for (def row : rows.entrySet()) {
                for (int i = 0; i < row.getValue().size(); i++) {
                    if (i > 10) { break; } else if (i == 1) { continue; }
                    total += row.getValue().get(i);
                }
            }
            def fn = (a, b) -> a + b;
            return fn(total, params.offset ?: 0);
        "#;
        let script = parse(source).expect("parse");
        assert_eq!(script.statements.len(), 5);
    }

    #[test]
    fn parses_helper_function_and_method_reference() {
        let source = r#"
            int helper(int a) { return a * 2; }
            def f = this::helper;
            return helper(3);
        "#;
        let script = parse(source).expect("parse");
        assert_eq!(script.statements.len(), 3);
        assert!(matches!(script.statements[0], Stmt::Function(_)));
    }
}
