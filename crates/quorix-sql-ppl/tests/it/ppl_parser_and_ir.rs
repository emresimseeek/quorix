//! Integration tests for OpenSearch 3.10.1 PPL lexer, parser, and multi-value IR.

use quorix_sql_ppl::ppl::{
    DurationUnit, FillNullMode, JoinTarget, LookupOutputMode, PatternsMethod, PplCommand, PplExpr,
    PplJoinType, PplLiteral, PplLogicalPlan, PplQuery, RexMode, TokenKind,
    analyze_multi_value_demand, parse_and_lower_ppl, parse_ppl, tokenize,
};
use quorix_sql_ppl::{IrValueCard, SqlErrorKind};

#[test]
fn lexer_handles_operators_durations_and_backticks() {
    let tokens = tokenize(
        "source=logs-2026-* | where status >= 500 && latency < 100ms || `user-agent` != \"bot\" | stats count() by span(@timestamp, 5m), 1h, 30s, 7d, 1w, 1M, 1y",
    )
    .expect("tokenize should succeed");

    let has_dur = |n: i64, u: DurationUnit| {
        tokens
            .iter()
            .any(|t| t.kind == TokenKind::DurationLit(n, u))
    };
    assert!(has_dur(100, DurationUnit::Milliseconds));
    assert!(has_dur(5, DurationUnit::Minutes));
    assert!(has_dur(1, DurationUnit::Hours));
    assert!(has_dur(30, DurationUnit::Seconds));
    assert!(has_dur(7, DurationUnit::Days));
    assert!(has_dur(1, DurationUnit::Weeks));
    assert!(has_dur(1, DurationUnit::Months));
    assert!(has_dur(1, DurationUnit::Years));
    assert!(
        tokens
            .iter()
            .any(|t| t.kind == TokenKind::BacktickIdent("user-agent".to_string()))
    );
    assert!(tokens.iter().any(|t| t.kind == TokenKind::AndAnd));
    assert!(tokens.iter().any(|t| t.kind == TokenKind::OrOr));
}

#[test]
fn dashboards_discover_scalar_pipeline_keeps_mv_empty() {
    let q =
        "source=logs-2026-* | where status >= 500 | stats count() by host | sort - count | head 10";
    let plan = parse_and_lower_ppl(q).expect("scalar pipeline should lower");

    let mv = plan
        .scan_multi_value_fields()
        .expect("linear pipeline has scan");
    assert!(
        mv.is_empty(),
        "scalar pipeline must not demand multi-value fields, got {mv:?}"
    );
    assert_eq!(plan.cardinality(), IrValueCard::Scalar);

    match plan {
        PplLogicalPlan::Head { limit, from, input } => {
            assert_eq!(limit, 10);
            assert_eq!(from, 0);
            match *input {
                PplLogicalPlan::Sort { keys, input, .. } => {
                    assert_eq!(keys.len(), 1);
                    assert_eq!(keys[0].field, "count");
                    assert!(keys[0].descending);
                    match *input {
                        PplLogicalPlan::Stats {
                            aggs,
                            by,
                            cardinality,
                            input,
                        } => {
                            assert_eq!(cardinality, IrValueCard::Scalar);
                            assert_eq!(aggs.len(), 1);
                            assert_eq!(by.len(), 1);
                            match *input {
                                PplLogicalPlan::Filter {
                                    cardinality, input, ..
                                } => {
                                    assert_eq!(cardinality, IrValueCard::Scalar);
                                    match *input {
                                        PplLogicalPlan::Scan {
                                            index_pattern,
                                            multi_value_fields,
                                            required_fields,
                                        } => {
                                            assert_eq!(index_pattern, "logs-2026-*");
                                            assert!(multi_value_fields.is_empty());
                                            assert!(required_fields.contains("status"));
                                            assert!(required_fields.contains("host"));
                                        }
                                        other => panic!("expected Scan, got {other:?}"),
                                    }
                                }
                                other => panic!("expected Filter, got {other:?}"),
                            }
                        }
                        other => panic!("expected Stats, got {other:?}"),
                    }
                }
                other => panic!("expected Sort, got {other:?}"),
            }
        }
        other => panic!("expected Head, got {other:?}"),
    }
}

#[test]
fn observability_span_and_dotted_field_query() {
    let q = "search source=metrics-prod-* | stats count() as hits, avg(latency) as avg_lat by span(@timestamp, 5m), service.name | sort 5 - hits";
    let ast = parse_ppl(q).expect("parse observability query");
    let demand = analyze_multi_value_demand(&ast);
    assert!(demand.multi_value_fields.is_empty());
    assert!(demand.required_fields.contains("@timestamp"));
    assert!(demand.required_fields.contains("service.name"));
    assert!(demand.required_fields.contains("latency"));

    let plan = parse_and_lower_ppl(q).expect("lower observability query");
    assert_eq!(plan.cardinality(), IrValueCard::Scalar);
    if let PplLogicalPlan::Sort { limit, keys, .. } = plan {
        assert_eq!(limit, Some(5));
        assert_eq!(keys[0].field, "hits");
        assert!(keys[0].descending);
    } else {
        panic!("expected Sort root");
    }
}

#[test]
fn multi_value_demand_tagging_for_mv_functions_and_commands() {
    let mv_idx = parse_and_lower_ppl(
        "source=logs-2026-* | eval first_tag = mvindex(tags, 0) | fields host, first_tag",
    )
    .expect("mvindex query should lower");
    let mv_set = mv_idx.scan_multi_value_fields().expect("has scan");
    assert!(mv_set.contains("tags"));
    assert!(!mv_set.contains("host"));

    let mv_join = parse_and_lower_ppl("source=logs-2026-* | eval joined = mvjoin(labels, ',')")
        .expect("mvjoin query should lower");
    assert!(
        mv_join
            .scan_multi_value_fields()
            .unwrap()
            .contains("labels")
    );

    let mv_expand = parse_and_lower_ppl("source=logs-2026-* | mvexpand items limit=50")
        .expect("mvexpand query should lower");
    assert_eq!(mv_expand.cardinality(), IrValueCard::MultiValued);
    assert!(
        mv_expand
            .scan_multi_value_fields()
            .unwrap()
            .contains("items")
    );

    let spath =
        parse_and_lower_ppl("source=logs-2026-* | spath input=payload output=user_id path=user.id")
            .expect("spath query should lower");
    assert_eq!(spath.cardinality(), IrValueCard::MultiValued);
    assert!(spath.scan_multi_value_fields().unwrap().contains("payload"));

    let array_eval =
        parse_and_lower_ppl("source=logs-2026-* | eval arr = [1, 2, 3], arr2 = ARRAY('a', 'b')")
            .expect("array eval should lower");
    if let PplLogicalPlan::Eval {
        assignments,
        cardinality,
        ..
    } = array_eval
    {
        assert_eq!(cardinality, IrValueCard::MultiValued);
        assert_eq!(assignments[0].cardinality, IrValueCard::MultiValued);
        assert_eq!(assignments[1].cardinality, IrValueCard::MultiValued);
    } else {
        panic!("expected Eval");
    }
}

#[test]
fn parses_all_pipe_commands_and_subsearches() {
    let q = r#"
        source=logs-2026-* status >= 200
        | where host in [ search source=active-hosts | fields host ]
        | fields + host, message, latency, status, tags
        | rename latency as lat_ms
        | eval bucket = if(lat_ms > 500, 'slow', 'fast'), score = round(lat_ms / 10, 2)
        | eventstats avg(lat_ms) as avg_lat by host
        | streamstats current=false window=5 global=true count() as running_cnt by host
        | top 10 host by region
        | rare 5 host by region
        | dedup 2 host keepempty=true consecutive=false
        | fillnull with 0 in lat_ms, running_cnt
        | parse message 'user=(?<user>\w+)'
        | grok message '%{IP:client_ip} %{WORD:method}'
        | rex field=message mode=extract max_match=3 '(?<code>\d{3})'
        | patterns new_field=msg_pat pattern_field=pat method=brain message by host
        | join type=left left=l right=r on l.host = r.host [ search source=cmdb-hosts | fields host, owner ]
        | append [ search source=logs-archive-* | where status >= 500 ]
        | lookup geo_table client_ip as ip replace country, city
        | head 25 from 5
    "#;

    let ast = parse_ppl(q).expect("full pipeline should parse");
    let PplQuery::Search {
        source,
        filter,
        commands,
        ..
    } = &ast
    else {
        panic!("expected Search query");
    };
    assert_eq!(source, "logs-2026-*");
    assert!(filter.is_some());
    assert_eq!(commands.len(), 18);

    assert!(matches!(
        &commands[0],
        PplCommand::Where {
            expr: PplExpr::InSubsearch { .. },
            ..
        }
    ));
    assert!(matches!(
        &commands[1],
        PplCommand::Fields { include: true, .. }
    ));
    assert!(matches!(&commands[2], PplCommand::Rename { .. }));
    assert!(matches!(&commands[3], PplCommand::Eval { .. }));
    assert!(matches!(&commands[4], PplCommand::EventStats { .. }));
    assert!(matches!(
        &commands[5],
        PplCommand::StreamStats {
            current: false,
            window: Some(5),
            global: true,
            ..
        }
    ));
    assert!(matches!(&commands[6], PplCommand::Top { limit: 10, .. }));
    assert!(matches!(&commands[7], PplCommand::Rare { limit: 5, .. }));
    assert!(matches!(
        &commands[8],
        PplCommand::Dedup {
            count: 2,
            keep_empty: true,
            consecutive: false,
            ..
        }
    ));
    assert!(matches!(
        &commands[9],
        PplCommand::FillNull {
            mode: FillNullMode::WithFields {
                value: PplExpr::Literal(PplLiteral::Int(0), _),
                ..
            },
            ..
        }
    ));
    assert!(matches!(&commands[10], PplCommand::Parse { .. }));
    assert!(matches!(&commands[11], PplCommand::Grok { .. }));
    assert!(matches!(
        &commands[12],
        PplCommand::Rex {
            mode: RexMode::Extract,
            max_match: Some(3),
            ..
        }
    ));
    assert!(matches!(
        &commands[13],
        PplCommand::Patterns {
            method: Some(PatternsMethod::Brain),
            ..
        }
    ));
    assert!(matches!(
        &commands[14],
        PplCommand::Join {
            join_type: PplJoinType::Left,
            right: JoinTarget::Subsearch(_),
            ..
        }
    ));
    assert!(matches!(&commands[15], PplCommand::Append { .. }));
    assert!(matches!(
        &commands[16],
        PplCommand::Lookup {
            output_mode: Some(LookupOutputMode::Replace),
            ..
        }
    ));
    assert!(matches!(
        &commands[17],
        PplCommand::Head {
            limit: 25,
            from: 5,
            ..
        }
    ));

    let plan = parse_and_lower_ppl(q).expect("full pipeline should lower");
    assert!(matches!(plan, PplLogicalPlan::Head { .. }));
}

#[test]
fn parses_fillnull_variants_and_describe_explain() {
    let p1 =
        parse_and_lower_ppl("source=idx | fillnull value='n/a' a, b").expect("fillnull value=");
    assert!(matches!(p1, PplLogicalPlan::FillNull { .. }));

    let p2 = parse_and_lower_ppl("source=idx | fillnull using a=0, b='unknown'")
        .expect("fillnull using");
    assert!(matches!(p2, PplLogicalPlan::FillNull { .. }));

    let desc = parse_and_lower_ppl("describe logs-2026-*").expect("describe");
    assert!(matches!(
        desc,
        PplLogicalPlan::Describe { index_pattern } if index_pattern == "logs-2026-*"
    ));

    let exp = parse_and_lower_ppl("explain source=logs-2026-* | head 5").expect("explain");
    assert!(matches!(exp, PplLogicalPlan::Explain { .. }));
}

#[test]
fn syntax_and_semantic_errors_carry_line_col_envelopes() {
    let syn = parse_and_lower_ppl("source=logs-* | boguscmd foo").expect_err("unknown cmd");
    assert_eq!(syn.kind, SqlErrorKind::SyntaxCheckException);
    assert_eq!(syn.line, Some(1));
    assert!(syn.col.is_some());
    assert_eq!(syn.to_envelope().status, 400);

    let unterminated = parse_ppl("source=logs-* | where msg = 'abc").expect_err("unterminated");
    assert_eq!(unterminated.kind, SqlErrorKind::SyntaxCheckException);
    assert!(
        unterminated
            .to_json_string()
            .contains("SyntaxCheckException")
    );

    let sem_mvindex =
        parse_and_lower_ppl("source=logs-* | eval x = mvindex(tags)").expect_err("mvindex arity");
    assert_eq!(sem_mvindex.kind, SqlErrorKind::SemanticCheckException);
    assert_eq!(sem_mvindex.line, Some(1));
    assert!(
        sem_mvindex
            .to_json_string()
            .contains("SemanticCheckException")
    );

    let sem_stats = parse_and_lower_ppl("source=logs-* | stats by host").expect_err("empty stats");
    assert_eq!(sem_stats.kind, SqlErrorKind::SemanticCheckException);

    let sem_dedup = parse_and_lower_ppl("source=logs-* | dedup 0 host").expect_err("dedup 0");
    assert_eq!(sem_dedup.kind, SqlErrorKind::SemanticCheckException);
}

#[test]
fn balances_logical_chains_and_rejects_deep_arithmetic_chains() {
    let handle = std::thread::Builder::new()
        .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
        .spawn(|| {
            let and_q = format!("source=d | where {}n=1", "n=1 and ".repeat(4_000));
            assert!(parse_and_lower_ppl(&and_q).is_ok());

            let or_q = format!("source=d | where {}n=1", "n=1 or ".repeat(4_000));
            assert!(parse_and_lower_ppl(&or_q).is_ok());

            let ok_plus = format!("source=d | eval x = {}1", "1 + ".repeat(150));
            assert!(parse_ppl(&ok_plus).is_ok());

            let plus_q = format!("source=d | eval x = {}1", "1 + ".repeat(20_000));
            let err = parse_ppl(&plus_q).expect_err("long + chain must fail");
            assert_eq!(err.kind, SqlErrorKind::SyntaxCheckException);
            assert!(err.reason.contains("chained operators"));

            let pipes_q = format!("source=d{}", " | where n=1".repeat(5_000));
            let err = parse_ppl(&pipes_q).expect_err("deep pipeline must fail");
            assert_eq!(err.kind, SqlErrorKind::SyntaxCheckException);
            assert!(err.reason.contains("stages"));
        })
        .expect("spawn");
    handle.join().expect("thread must not overflow");
}
