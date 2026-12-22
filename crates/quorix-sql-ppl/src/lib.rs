//! OpenSearch SQL/PPL parser and IR backed by Apache DataFusion execution.

pub mod api;
pub mod executor;
pub mod field_order;
pub mod ppl;
pub mod ppl_exec;
pub mod scan;
pub mod sql;

pub use api::{
    CursorError, DatasourceRecord, DatasourceStore, OutputFormat, QueryEngineStats,
    SqlCursorManager, SqlPplService, SqlPplSettings, arrow_cell_to_json, arrow_type_to_opensearch,
    arrow_type_to_opensearch_ppl, explain_ppl_plan, explain_sql_plan, serialize_batches,
    serialize_batches_ppl,
};
pub use executor::{QuorixSqlExecutor, collect_sql_multi_value_fields};
pub use ppl::{
    DurationUnit, MultiValueDemand, PplCommand, PplExpr, PplIrExpr, PplJoinType, PplLiteral,
    PplLogicalPlan, PplQuery, analyze_multi_value_demand, lower_ppl, parse_and_lower_ppl,
    parse_ppl,
};
pub use ppl_exec::{
    CompiledGrok, CompiledParse, CompiledRex, DedupExec, EvalExec, EventStatsExec, FillNullExec,
    JoinAppendExec, LookupExec, MvExpandExec, ParseGrokRexExec, ParseGrokRexKind, PplExecutor,
    SpathExec, StreamStatsExec, TopRareExec, TopRareMode, extract_quorix_error,
};
pub use scan::{
    QuorixScanExec, QuorixTableProvider, SCORE_COLUMN_NAME, discover_schema, field_type_to_arrow,
    keyword_dictionary_type, translate_expr_to_query,
};
pub use sql::{
    AggFunc, FullTextKind, IrContext, IrExpr, IrProjection, IrValueCard, LogicalPlan, Parser, Span,
    SqlError, SqlErrorKind, Statement, lower_sql, lower_statement, lower_statement_with_context,
    parse_and_lower, parse_sql,
};

/// Canonical crate identifier for diagnostics and workspace checks.
pub const CRATE_NAME: &str = "quorix-sql-ppl";

/// Direct internal DAG dependencies enforced by `cargo xtask check-dag`.
pub const UPSTREAM_CRATES: &[&str] = &[
    quorix_common::CRATE_NAME,
    quorix_index::CRATE_NAME,
    quorix_query::CRATE_NAME,
    quorix_agg::CRATE_NAME,
    quorix_search::CRATE_NAME,
];

#[cfg(test)]
mod tests {
    use super::CRATE_NAME;

    #[test]
    fn crate_name_matches_package() {
        assert_eq!(CRATE_NAME, "quorix-sql-ppl");
    }
}
