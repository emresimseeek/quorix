//! OpenSearch SQL/PPL parser and IR backed by Apache DataFusion execution.

pub mod api;
pub mod executor;
pub mod field_order;
pub mod ppl;
pub mod ppl_exec;
pub mod remote_scan;
pub mod scan;
pub mod sql;

pub use api::{
    CursorError, DatasourceRecord, DatasourceStore, OutputFormat, QueryEngineStats,
    SqlCursorManager, SqlPplService, SqlPplSettings, arrow_cell_to_json, arrow_type_to_opensearch,
    arrow_type_to_opensearch_ppl, explain_ppl_plan, explain_sql_plan, serialize_batches,
    serialize_batches_ppl, substitute_sql_parameters,
};
pub use datafusion::arrow;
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
pub use remote_scan::{
    DEFAULT_SCAN_PAGE_ROWS, MAX_SCAN_PAGE_BYTES, OpenCursorList, OpenedUnit, RemoteScanExec,
    RemoteUnitSource, ScanCursor, ScanOpenRequest, ScanPage, TableExplainSource, UnitSpec,
    align_batch_to_schema, align_batch_to_schema_with_index, annotate_explain_sources,
    collect_ppl_tables, collect_sql_tables, combine_query_dsl,
    combine_query_dsl_with_alias_filters, decode_ipc_page, encode_ipc_page, format_explain_units,
    is_retryable_copy_error, plan_mentions_index_col_ppl, plan_mentions_index_col_sql,
    query_to_dsl_json, quorix_to_df_err,
};
pub use scan::{
    FIELD_CONFLICT_METADATA_KEY, FIELD_MIXED_METADATA_KEY, FIELD_TYPE_METADATA_KEY,
    INDEX_COLUMN_NAME, LocalIndexMember, MultiIndexScanExec, QuorixScanExec, QuorixTableProvider,
    SCORE_COLUMN_NAME, build_record_batch_from_docs, collect_matching_docs_on_segment,
    discover_merged_schema, discover_schema, field_type_to_arrow, is_safe_member_cast,
    keyword_dictionary_type, merge_field_types, translate_expr_to_query,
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
