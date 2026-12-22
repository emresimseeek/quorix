//! Custom OpenSearch 3.10.1 SQL lexer, parser, AST, and typed logical IR.

pub mod ast;
pub mod error;
pub mod ir;
pub mod lexer;
pub mod parser;

pub use ast::{
    BinaryOp, DataType, Expr, JoinClause, JoinKind, Literal, NullsOrder, OrderByItem, SelectItem,
    SelectStmt, SetOperator, SortDir, Statement, TableRef, UnaryOp,
};
pub use error::{Span, SqlError, SqlErrorKind};
pub use ir::{
    AggFunc, FullTextKind, IrContext, IrExpr, IrProjection, IrSortItem, IrValueCard, LogicalPlan,
    lower_statement, lower_statement_with_context,
};
pub use lexer::{Lexer, NumberLiteral, Token, TokenKind};
pub use parser::Parser;

/// Parses an OpenSearch SQL string into a [`Statement`] AST.
pub fn parse_sql(input: &str) -> Result<Statement, SqlError> {
    Parser::parse_statement(input)
}

/// Parses and lowers an OpenSearch SQL string into a typed [`LogicalPlan`] IR.
pub fn lower_sql(input: &str) -> Result<LogicalPlan, SqlError> {
    let stmt = parse_sql(input)?;
    lower_statement(&stmt)
}

/// Alias for [`lower_sql`] matching convenience entry points.
pub fn parse_and_lower(input: &str) -> Result<LogicalPlan, SqlError> {
    lower_sql(input)
}
