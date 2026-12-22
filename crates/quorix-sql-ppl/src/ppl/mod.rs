//! OpenSearch 3.10.1 PPL (Piped Processing Language) lexer, parser, and logical IR.

pub mod ast;
pub mod ir;
pub mod lexer;
pub mod parser;

pub use ast::{
    EvalAssignment, FillNullMode, JoinTarget, LookupOutputMode, PatternsMethod, PplAggExpr,
    PplBinaryOp, PplCommand, PplExpr, PplGroupExpr, PplJoinType, PplLiteral, PplQuery, PplUnaryOp,
    RexMode, SortKey,
};
pub use ir::{
    MultiValueDemand, PplIrAggExpr, PplIrEvalAssignment, PplIrExpr, PplIrFillNullMode,
    PplIrGroupExpr, PplLogicalPlan, analyze_multi_value_demand, is_array_constructor,
    is_multi_value_function, lower_ppl,
};
pub use lexer::{DurationUnit, Token, TokenKind, tokenize};
pub use parser::parse_ppl;

use crate::sql::error::SqlError;

/// Parses and lowers an OpenSearch 3.10.1 PPL query into a validated [`PplLogicalPlan`].
pub fn parse_and_lower_ppl(input: &str) -> Result<PplLogicalPlan, SqlError> {
    let query = parse_ppl(input)?;
    lower_ppl(&query)
}
