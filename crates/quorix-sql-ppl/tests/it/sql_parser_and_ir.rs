//! Comprehensive tests for the OpenSearch 3.10.1 SQL lexer, parser, and typed logical IR.

use quorix_sql_ppl::sql::{
    AggFunc, BinaryOp, DataType, FullTextKind, IrContext, IrExpr, IrValueCard, JoinKind, Literal,
    LogicalPlan, SetOperator, SortDir, SqlErrorKind, Statement, TableRef, lower_sql,
    lower_statement_with_context, parse_sql,
};

fn unwrap_scan(plan: &LogicalPlan) -> (&str, &Option<String>, &[String]) {
    match plan {
        LogicalPlan::Scan {
            index_pattern,
            alias,
            required_fields,
        } => (index_pattern, alias, required_fields),
        LogicalPlan::Project { input, .. }
        | LogicalPlan::Filter { input, .. }
        | LogicalPlan::Sort { input, .. }
        | LogicalPlan::Limit { input, .. }
        | LogicalPlan::Aggregate { input, .. }
        | LogicalPlan::NestedUnnest { input, .. } => unwrap_scan(input),
        other => panic!("expected Scan inside plan, got {other:?}"),
    }
}

#[test]
fn parses_unquoted_hyphenated_and_wildcard_indices() {
    let plan = lower_sql("SELECT * FROM logs-2026-*").expect("parse logs-2026-*");
    let (index, alias, required) = unwrap_scan(&plan);
    assert_eq!(index, "logs-2026-*");
    assert!(alias.is_none());
    assert_eq!(required, &["*".to_owned()]);

    let plan = lower_sql(
        "SELECT user.address.city, host.name.keyword \
         FROM prod-events-2026.01-* \
         WHERE status = 200",
    )
    .expect("parse dotted fields and wildcard index");
    let (index, _, required) = unwrap_scan(&plan);
    assert_eq!(index, "prod-events-2026.01-*");
    assert_eq!(
        required,
        &[
            "host.name.keyword".to_owned(),
            "status".to_owned(),
            "user.address.city".to_owned(),
        ]
    );

    let stmt = parse_sql("SELECT * FROM a-b,c-d").expect("parse comma-joined index pattern");
    match stmt {
        Statement::Select(sel) => match &sel.from[0] {
            TableRef::Index { name, quoted, .. } => {
                assert_eq!(name, "a-b,c-d");
                assert!(!quoted);
            }
            other => panic!("expected index ref, got {other:?}"),
        },
        other => panic!("expected select, got {other:?}"),
    }
}

#[test]
fn parses_backtick_identifiers_comments_show_describe_explain() {
    let stmt = parse_sql(
        "-- leading comment\n\
         SELECT `my-field`, \"other-field\" /* inline */ \
         FROM `my-index-01` AS idx \
         WHERE msg = 'it''s ok';",
    )
    .expect("parse backtick and escaped quote");
    match stmt {
        Statement::Select(sel) => {
            assert_eq!(sel.projections.len(), 2);
            match &sel.from[0] {
                TableRef::Index {
                    name,
                    quoted,
                    alias,
                    ..
                } => {
                    assert_eq!(name, "my-index-01");
                    assert!(*quoted);
                    assert_eq!(alias.as_deref(), Some("idx"));
                }
                other => panic!("expected quoted index, got {other:?}"),
            }
        }
        other => panic!("expected select, got {other:?}"),
    }

    assert_eq!(
        lower_sql("SHOW TABLES LIKE 'logs-%'").expect("show tables like"),
        LogicalPlan::ShowTables {
            pattern: Some("logs-%".to_owned())
        }
    );
    assert_eq!(
        lower_sql("SHOW TABLES").expect("show tables"),
        LogicalPlan::ShowTables { pattern: None }
    );
    assert_eq!(
        lower_sql("DESCRIBE TABLES LIKE 'logs-%'").expect("describe tables like"),
        LogicalPlan::DescribeTables {
            pattern: Some("logs-%".to_owned())
        }
    );
    assert_eq!(
        lower_sql("DESCRIBE logs-2026-*").expect("describe index"),
        LogicalPlan::DescribeTables {
            pattern: Some("logs-2026-*".to_owned())
        }
    );

    match lower_sql("EXPLAIN SELECT status FROM logs-2026-*").expect("explain") {
        LogicalPlan::Explain(inner) => {
            assert!(matches!(*inner, LogicalPlan::Project { .. }));
        }
        other => panic!("expected Explain plan, got {other:?}"),
    }
}

#[test]
fn parses_and_lowers_full_text_functions_and_score() {
    let sql = "SELECT title, SCORE() AS relevance, _SCORE() AS raw_score \
               FROM articles-2026 \
               WHERE MATCH(title, 'rust search', operator='AND', fuzziness='AUTO') \
                 AND MATCH_PHRASE(body, 'zero copy') \
                 AND MATCH_PHRASE_PREFIX(summary, 'vec') \
                 AND MULTI_MATCH(['title', 'body'], 'opensearch') \
                 AND QUERY('status:200 AND level:error') \
                 AND SIMPLE_QUERY_STRING(['title', 'tags'], 'rust + fast')";
    let plan = lower_sql(sql).expect("full-text query");

    let LogicalPlan::Project { exprs, input, .. } = plan else {
        panic!("expected Project root");
    };
    assert!(matches!(exprs[1].expr, IrExpr::Score { boost_expr: None }));
    assert!(matches!(exprs[2].expr, IrExpr::Score { boost_expr: None }));
    assert_eq!(exprs[1].cardinality, IrValueCard::Scalar);

    let LogicalPlan::Filter { predicate, .. } = *input else {
        panic!("expected Filter below Project");
    };

    let mut kinds = Vec::new();
    collect_full_text_kinds(&predicate, &mut kinds);
    assert_eq!(
        kinds,
        vec![
            FullTextKind::Match,
            FullTextKind::MatchPhrase,
            FullTextKind::MatchPhrasePrefix,
            FullTextKind::MultiMatch,
            FullTextKind::QueryString,
            FullTextKind::SimpleQueryString,
        ]
    );
}

fn collect_full_text_kinds(expr: &IrExpr, out: &mut Vec<FullTextKind>) {
    match expr {
        IrExpr::FullText { kind, .. } => out.push(*kind),
        IrExpr::BinaryOp {
            op: BinaryOp::And | BinaryOp::Or,
            left,
            right,
            ..
        } => {
            collect_full_text_kinds(left, out);
            collect_full_text_kinds(right, out);
        }
        _ => {}
    }
}

#[test]
fn lowers_nested_unnest_and_classifies_scalar_vs_multi_valued() {
    let sql = "SELECT title, \
                      NESTED(items, items.price) AS item_prices, \
                      LOWER(NESTED(items, items.name)) AS item_names, \
                      COUNT(NESTED(items, items.sku)) AS sku_count \
               FROM orders-2026";
    let plan = lower_sql(sql).expect("nested query");

    let LogicalPlan::Project { exprs, input, .. } = plan else {
        panic!("expected Project");
    };
    assert_eq!(exprs[0].cardinality, IrValueCard::Scalar);
    assert_eq!(exprs[1].cardinality, IrValueCard::MultiValued);
    assert_eq!(exprs[2].cardinality, IrValueCard::MultiValued);
    // Aggregates collapse multi-valued nested input back to a scalar value.
    assert_eq!(exprs[3].cardinality, IrValueCard::Scalar);

    let LogicalPlan::Aggregate {
        input: agg_input,
        aggs,
        ..
    } = *input
    else {
        panic!("expected Aggregate");
    };
    assert_eq!(aggs.len(), 1);
    assert!(matches!(
        &aggs[0],
        IrExpr::Aggregate {
            func: AggFunc::Count,
            ..
        }
    ));

    match *agg_input {
        LogicalPlan::NestedUnnest { path, fields, .. } => {
            assert_eq!(path, "items");
            assert_eq!(
                fields,
                vec![
                    "items.name".to_owned(),
                    "items.price".to_owned(),
                    "items.sku".to_owned(),
                ]
            );
        }
        other => panic!("expected NestedUnnest, got {other:?}"),
    }

    // Schema hint classification for multi-valued non-nested fields.
    let ctx = IrContext::new().with_multi_valued_field("tags");
    let stmt = parse_sql("SELECT title, tags FROM docs").expect("parse");
    let plan = lower_statement_with_context(&stmt, &ctx).expect("lower with context");
    let LogicalPlan::Project { exprs, .. } = plan else {
        panic!("expected Project");
    };
    assert_eq!(exprs[0].cardinality, IrValueCard::Scalar);
    assert_eq!(exprs[1].cardinality, IrValueCard::MultiValued);
}

#[test]
fn parses_complex_join_group_having_order_limit_and_expressions() {
    let sql = "SELECT DISTINCT a.service, \
                      COUNT(*) AS total, \
                      SUM(CASE WHEN a.status >= 500 THEN 1 ELSE 0 END) AS errors, \
                      CAST(a.latency AS DOUBLE) AS latency_d \
               FROM logs-2026-* a \
               LEFT JOIN meta-services b ON a.service = b.name \
               WHERE a.status IN (200, 404, 500) \
                 AND a.latency BETWEEN 10 AND 500 \
                 AND a.path LIKE '/api/%' \
                 AND a.trace_id IS NOT NULL \
               GROUP BY a.service, CAST(a.latency AS DOUBLE) \
               HAVING COUNT(*) > 5 \
               ORDER BY total DESC NULLS LAST \
               LIMIT 25 OFFSET 50";
    let plan = lower_sql(sql).expect("complex query");

    let LogicalPlan::Limit {
        limit,
        offset,
        input,
    } = plan
    else {
        panic!("expected Limit");
    };
    assert_eq!(limit, Some(25));
    assert_eq!(offset, Some(50));

    let LogicalPlan::Sort { items, input } = *input else {
        panic!("expected Sort");
    };
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].dir, SortDir::Desc);

    let LogicalPlan::Project {
        exprs,
        input,
        distinct,
    } = *input
    else {
        panic!("expected Project");
    };
    assert!(distinct);
    assert!(matches!(
        &exprs[3].expr,
        IrExpr::Cast {
            data_type: DataType::Double,
            ..
        }
    ));

    // HAVING filter sits above Aggregate
    let LogicalPlan::Filter { input, .. } = *input else {
        panic!("expected HAVING Filter");
    };
    let LogicalPlan::Aggregate { input, .. } = *input else {
        panic!("expected Aggregate");
    };
    // WHERE filter sits above Join
    let LogicalPlan::Filter { input, .. } = *input else {
        panic!("expected WHERE Filter");
    };
    match *input {
        LogicalPlan::Join { kind, .. } => assert_eq!(kind, JoinKind::Left),
        other => panic!("expected Left Join, got {other:?}"),
    }
}

#[test]
fn parses_subqueries_exists_and_union_all() {
    let sub_sql = "SELECT id FROM (SELECT id FROM logs-2026-01) sub \
                   WHERE id IN (SELECT id FROM allowlist) \
                     AND EXISTS (SELECT 1 FROM flags WHERE active = TRUE)";
    let plan = lower_sql(sub_sql).expect("subqueries");
    assert!(matches!(plan, LogicalPlan::Project { .. }));

    let union_stmt =
        parse_sql("SELECT id FROM a-1 UNION ALL SELECT id FROM b-2").expect("union all");
    match union_stmt {
        Statement::SetOp { op, .. } => assert_eq!(op, SetOperator::UnionAll),
        other => panic!("expected SetOp, got {other:?}"),
    }

    let union_plan =
        lower_sql("SELECT id FROM a-1 UNION ALL SELECT id FROM b-2").expect("union all plan");
    assert!(matches!(union_plan, LogicalPlan::Union { all: true, .. }));
}

#[test]
fn reports_syntax_and_semantic_error_envelopes_with_line_col() {
    // Syntax error on line 2.
    let err = lower_sql("SELECT a\nFROM logs-2026-* WHERE = 1").expect_err("syntax error");
    assert_eq!(err.kind, SqlErrorKind::SyntaxCheckException);
    assert_eq!(err.line, Some(2));
    assert!(err.col.is_some());
    let env = err.to_envelope();
    assert_eq!(env.status, 400);
    assert_eq!(env.error.error_type, "SyntaxCheckException");
    assert_eq!(env.error.line, Some(2));
    assert!(err.to_json_string().contains("SyntaxCheckException"));

    // HAVING without GROUP BY or aggregate -> SemanticCheckException.
    let err = lower_sql("SELECT a FROM idx HAVING a > 1").expect_err("having error");
    assert_eq!(err.kind, SqlErrorKind::SemanticCheckException);
    assert_eq!(err.to_envelope().status, 400);
    assert_eq!(err.to_envelope().error.error_type, "SemanticCheckException");

    // Negative LIMIT -> SemanticCheckException.
    let err = lower_sql("SELECT a FROM idx LIMIT -5").expect_err("limit error");
    assert_eq!(err.kind, SqlErrorKind::SemanticCheckException);

    // Duplicate explicit alias -> SemanticCheckException.
    let err = lower_sql("SELECT a AS x, b AS x FROM idx").expect_err("alias error");
    assert_eq!(err.kind, SqlErrorKind::SemanticCheckException);

    // Invalid MATCH arity -> SemanticCheckException.
    let err = lower_sql("SELECT * FROM idx WHERE MATCH(title)").expect_err("match arity");
    assert_eq!(err.kind, SqlErrorKind::SemanticCheckException);

    // CROSS JOIN with ON -> SemanticCheckException.
    let err = lower_sql("SELECT * FROM a CROSS JOIN b ON a.id = b.id").expect_err("cross join on");
    assert_eq!(err.kind, SqlErrorKind::SemanticCheckException);

    // Ensure literal float parsing and negative number expressions work.
    let stmt = parse_sql("SELECT -1.5e2 FROM idx").expect("scientific float");
    match stmt {
        Statement::Select(sel) => assert_eq!(sel.projections.len(), 1),
        _ => panic!("expected select"),
    }
    let _ = Literal::Float(-150.0);
}

#[test]
fn long_chains_are_parsed_up_to_a_limit() {
    for chain in ["n=1 AND ", "n=1 OR ", "1 + ", "'a' || "] {
        let query = |terms: usize| format!("SELECT * FROM d WHERE {}n=1", chain.repeat(terms));
        parse_sql(&query(500)).unwrap_or_else(|e| panic!("500 times {chain:?}: {}", e.reason));
        let err = parse_sql(&query(20_000)).expect_err("20,000 terms");
        assert_eq!(err.kind, SqlErrorKind::SyntaxCheckException, "{chain:?}");
    }
    let union = |n: usize| {
        format!(
            "{}SELECT id FROM d",
            "SELECT id FROM d UNION ALL ".repeat(n)
        )
    };
    assert!(parse_sql(&union(200)).is_ok());
    assert!(parse_sql(&union(20_000)).is_err());
    assert!(parse_sql(&format!("SELECT a{} FROM d", " IS NULL".repeat(20_000))).is_err());
}
