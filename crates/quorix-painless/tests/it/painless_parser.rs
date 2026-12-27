//! Real-world OpenSearch 3.10.1 Painless script corpus and negative parser/lexer tests.

use quorix_painless::{
    AssignOp, BinaryOp, Expr, Literal, MAX_CHAIN_HEIGHT, MAX_PARSE_DEPTH, Stmt, TokenKind, lex,
    parse, parse_expression,
};

/// Realistic Painless scripts across score, filter, derived, update, aggs, ingest,
/// and scripting contexts.
const REAL_WORLD_SCRIPTS: &[&str] = &[
    // Scoring / script_score
    "doc['likes'].value * params.factor",
    "(doc['likes'].value + 1) * params.boost",
    "Math.log(doc['likes'].value + 1.0) * params.factor",
    "Math.sqrt(doc['views'].value)",
    "params.query.weight * doc['bm25'].value",
    "return (double) doc['count'].value;",
    "return params.count > 0 ? params.count : 1;",
    "return params.a?.b?.c;",
    "return !(params.a && params.b) || params.c;",
    // Filtering / script query
    "doc['status'].value == 'active'",
    "doc['price'].value >= params.min && doc['price'].value <= params.max",
    "!doc['deleted'].value",
    "doc['category'].value != 'spam' && doc['score'].value > 0.5",
    "doc['date'].value.getYear() >= params.year",
    "return doc['age'].value != null && doc['age'].value >= 18;",
    "if (params.value instanceof String) { return params.value.length(); } return 0;",
    // Derived fields (emit)
    "emit(doc['bytes'].value / 1024.0)",
    "emit(params._source.price * 1.15)",
    "if (doc['bytes'].value > 0) { emit(doc['bytes'].value); } else { emit(0); }",
    "for (def item : params._source.items) { emit(item); }",
    // Update scripts (ctx._source)
    "ctx._source.likes += params.count",
    "ctx._source['likes'] = ctx._source.likes + 1",
    "ctx._source.tags.add(params.tag)",
    "ctx._source.tags.remove(params.tag)",
    "ctx._source.remove('flag')",
    "ctx.op = 'noop'",
    "if (ctx._source.count == null) { ctx._source.count = 0; } ctx._source.count += 1;",
    "ctx._source.nested.field = params.value",
    "ctx._source.meta = ['source': 'sync', 'version': 2]",
    "ctx._source.meta = [:]",
    "ctx._source.list = [1, 2, 3]",
    "ctx._source['nested']['field'] = 1;",
    "if (ctx._source.containsKey('x')) { ctx._source.x = 1; }",
    "if (params.value < 0) { throw new IllegalArgumentException('negative'); } ctx._source.value = params.value;",
    "ctx._source.x *= 2; ctx._source.x |= 1; ctx._source.x <<= 2;",
    // Scripted metric aggregations (state)
    "state.transactions.add(doc['amount'].value)",
    "state.total += doc['amount'].value",
    "state.count++",
    "if (state.min == null || doc['amount'].value < state.min) { state.min = doc['amount'].value; }",
    "def result = [:] ; result['total'] = state.total; return result;",
    // Regex operators (=~ find, ==~ full match)
    "doc['email'].value =~ /@example\\.com$/",
    "doc['code'].value ==~ /[A-Z]{3}-\\d{4}/",
    "params.pattern.matcher(doc['message'].value).find()",
    "params.pattern.matcher(doc['message'].value).matches()",
    "doc['name'].value =~ /foo/i",
    "doc['path'].value =~ /^\\/api\\/v[0-9]+\\//",
    "def ratio = doc['a'].value / doc['b'].value / 2.0; return ratio;",
    "def p = /abc/; return params.text ==~ p;",
    "def matcher = params.regex.matcher(doc['text'].value); return matcher.find() ? matcher.group(0) : null;",
    // Lambdas and method references
    "params.items.stream().map(x -> x * 2).count()",
    "params.items.stream().filter(x -> x > params.min).count()",
    "def fn = (a, b) -> a + b; return fn(params.x, params.y);",
    "def fn = (a, b) -> { return a * b; }; return fn(2, 3);",
    "params.items.stream().map(String::length).count()",
    // User helper functions and static/local types
    "int helper(int a) { return a * 2 + 1; } return helper(doc['x'].value);",
    "def helper(def x) { return x; } return helper(1);",
    "def f = this::helper; int helper(int x) { return x + 1; } return f(1);",
    "boolean isHot = doc['temp'].value > 90; return isHot;",
    "def xs = [1, 2, 3]; return xs.size();",
    "def m = ['a': 1, 'b': 2]; return m['a'];",
    "def nested = ['a': ['b': [1, 2, 3]]]; return nested['a']['b'][0];",
    "int a = 1, b = 2; return a + b;",
    "String s = params.s; return s.substring(0, 1);",
    // Try/catch/finally and multi-catch
    "try { return doc['x'].value; } catch (Exception e) { return 0; }",
    "try { ctx._source.x = 1; } catch (IllegalArgumentException | IllegalStateException e) { ctx.op = 'noop'; } finally { ctx._source.done = true; }",
    // Loops and control flow
    "int sum = 0; for (int i = 0; i < 10; i++) { sum += i; } return sum;",
    "int total = 0; for (int x : params.nums) { total += x; } return total;",
    "int total = 0; for (def x : params.nums) { total += x; } return total;",
    "int i = 0; while (i < 10) { i++; } return i;",
    "int i = 0; do { i++; } while (i < 3); return i;",
    "for (int i = 0, j = 10; i < j; i++, j--) { } return i;",
    "def total = 0; for (def row : params.rows) { for (def cell : row) { total += cell; } } return total;",
    "def e = false; while (!e) { e = true; } return e;",
    "if (params.kind == 'a') { return 1; } else if (params.kind == 'b') { return 2; } else { return 3; }",
    // Elvis, null-safe navigation, casts
    "return params.nickname ?: 'anonymous';",
    "return params.user?.name ?: 'unknown';",
    "return params.map?.get('key');",
    "return (int) params.value;",
    "return (int) Math.round(params.value);",
    "def x = params.x == null ? 0 : params.x; return x;",
    // Construction, generics, arrays, indexing
    "def list = new ArrayList(); return list;",
    "def map = new HashMap(); return map;",
    "def map = new HashMap<>(); return map;",
    "int[] arr = new int[10]; return arr.length;",
    "int[] arr = new int[] {1, 2, 3}; return arr[0];",
    "List<Map<String, def>> rows = params.rows; return rows.size();",
    "Map<String, List<Integer>> m = params.m; return m;",
    "Map<String, List<Map<String, long>>> deep = params.deep; return deep;",
    "int[] nums = params.nums; return nums[0];",
    "return params.arr[0] + params.arr[1];",
    "def list = [['a': 1], ['a': 2]]; return list;",
    "def x = new StringBuilder(); x.append('a'); return x.toString();",
    // Literals, comments, operators
    "// leading comment\n/* block comment */\nreturn doc['x'].value + 1;",
    "return (1 << 4) >>> 1;",
    "def x = 0; x++; ++x; x--; --x; return x;",
    "def a = 0xFF; def b = 0b1010; def c = 077; def d = 1_000L; def e = 3.5f; def f = 2.5d; def g = 1e3; return a + b + c + d + e + f + g;",
    "def s = \"line\\nnext\\t\\\"quoted\\\" \\u0130\"; return s;",
    "ctx._source.scores = [10, 20, 30]; ctx._source.scores[0] = 5;",
    "def x = params.a; x += 1; x -= 2; x *= 3; x /= 4; x %= 5; return x;",
    "doc['tags'].values.contains(params.tag)",
    "params._source.category == 'book'",
];

#[test]
fn parses_more_than_fifty_real_world_scripts() {
    assert!(
        REAL_WORLD_SCRIPTS.len() >= 50,
        "corpus must contain 50+ scripts, got {}",
        REAL_WORLD_SCRIPTS.len()
    );
    for (idx, source) in REAL_WORLD_SCRIPTS.iter().enumerate() {
        let script = parse(source)
            .unwrap_or_else(|err| panic!("script #{idx} failed to parse: {source}\n{err}"));
        assert!(
            !script.statements.is_empty(),
            "script #{idx} produced no statements"
        );
        assert!(
            script.span.length > 0,
            "script #{idx} has empty top-level span"
        );
    }
}

#[test]
fn parses_regex_find_and_full_match_operators() {
    let find = parse_expression("doc['email'].value =~ /@example\\.com$/i").expect("parse find");
    match find {
        Expr::Binary {
            op: BinaryOp::Match,
            left,
            right,
            ..
        } => {
            assert!(matches!(*left, Expr::Member { .. } | Expr::Index { .. }));
            assert!(matches!(
                *right,
                Expr::Literal {
                    value: Literal::Regex(_),
                    ..
                }
            ));
        }
        other => panic!("unexpected AST: {other:?}"),
    }

    let full = parse_expression("doc['code'].value ==~ /[A-Z]{3}-\\d{4}/").expect("parse full");
    match full {
        Expr::Binary {
            op: BinaryOp::FullMatch,
            ..
        } => {}
        other => panic!("unexpected AST: {other:?}"),
    }

    let ref_eq = parse_expression("a === b && a !== c").expect("parse reference eq");
    assert!(matches!(
        ref_eq,
        Expr::Binary {
            op: BinaryOp::And,
            ..
        }
    ));
}

#[test]
fn parses_lambdas_and_method_references_into_ast() {
    let lambda = parse_expression("(a, b) -> { return a + b; }").expect("parse lambda");
    match lambda {
        Expr::Lambda {
            parameters, body, ..
        } => {
            assert_eq!(parameters.len(), 2);
            assert_eq!(parameters[0].name, "a");
            assert_eq!(parameters[1].name, "b");
            assert!(matches!(
                body,
                quorix_painless::LambdaBody::Block(block) if block.statements.len() == 1
            ));
        }
        other => panic!("unexpected lambda AST: {other:?}"),
    }

    let method_ref = parse_expression("String::length").expect("parse method ref");
    match method_ref {
        Expr::MethodRef { method, .. } => assert_eq!(method, "length"),
        other => panic!("unexpected method ref AST: {other:?}"),
    }

    let this_ref = parse_expression("this::helper").expect("parse this method ref");
    match this_ref {
        Expr::MethodRef {
            receiver, method, ..
        } => {
            assert!(matches!(*receiver, Expr::This { .. }));
            assert_eq!(method, "helper");
        }
        other => panic!("unexpected this method ref AST: {other:?}"),
    }
}

#[test]
fn parses_null_safe_navigation_and_elvis_into_ast() {
    let elvis = parse_expression("params.user?.name ?: 'anonymous'").expect("parse elvis");
    match elvis {
        Expr::Elvis { left, .. } => match *left {
            Expr::Member {
                object,
                property,
                null_safe,
                ..
            } => {
                assert_eq!(property, "name");
                assert!(null_safe);
                assert!(matches!(
                    *object,
                    Expr::Member {
                        null_safe: false,
                        ..
                    }
                ));
            }
            other => panic!("unexpected elvis lhs: {other:?}"),
        },
        other => panic!("unexpected elvis AST: {other:?}"),
    }
}

#[test]
fn parses_helper_function_and_generic_types() {
    let script = parse(
        "int helper(int a) { return a * 2 + 1; }\n\
         Map<String, List<Map<String, long>>> rows = params.rows;\n\
         return helper(rows.size());",
    )
    .expect("parse helper script");
    assert_eq!(script.statements.len(), 3);
    match &script.statements[0] {
        Stmt::Function(function) => {
            assert_eq!(function.name, "helper");
            assert_eq!(function.parameters.len(), 1);
            assert_eq!(function.parameters[0].name, "a");
        }
        other => panic!("expected function declaration: {other:?}"),
    }
    match &script.statements[1] {
        Stmt::VarDecl(decl) => {
            assert_eq!(decl.var_type.name, "Map");
            assert_eq!(decl.var_type.type_arguments.len(), 2);
            assert_eq!(decl.var_type.type_arguments[0].name, "String");
            assert_eq!(decl.var_type.type_arguments[1].name, "List");
        }
        other => panic!("expected var decl: {other:?}"),
    }
}

#[test]
fn parses_try_catch_multi_catch_and_finally() {
    let source = "try { ctx._source.x = 1; } catch (IllegalArgumentException | IllegalStateException e) { ctx.op = 'noop'; } finally { ctx._source.done = true; }";
    let script = parse(source).expect("parse try");
    match &script.statements[0] {
        Stmt::Try {
            catches, finally, ..
        } => {
            assert_eq!(catches.len(), 1);
            assert_eq!(catches[0].exception_types.len(), 2);
            assert_eq!(catches[0].name, "e");
            assert!(finally.is_some());
        }
        other => panic!("expected try statement: {other:?}"),
    }
}

#[test]
fn parses_method_chains_lambdas_and_regex_in_expression() {
    let script =
        parse("params.items.stream().map(x -> x =~ /foo/i ? x : 0).filter(x -> x != null).count()")
            .expect("parse stream chain");
    let Stmt::Expr { expr, .. } = &script.statements[0] else {
        panic!("expected expression statement");
    };
    assert_eq!(expr.span().line, 1);
}

#[test]
fn rejects_not_match_operator_with_structured_location() {
    let source = "def x = doc['name'].value;\nreturn x !~ /bad/;";
    let err = parse(source).expect_err("!~ must be rejected");
    assert_eq!(err.line, 2);
    assert_eq!(err.col, 10);
    assert_eq!(err.position, source.find("!~").expect("find !~"));
    assert_eq!(err.snippet, "!~");
    assert!(err.reason.contains("!~"));
    assert!(err.reason.contains("=~"));

    let quorix_err = err.to_script_exception();
    assert_eq!(quorix_err.status_code(), 400);
    assert_eq!(quorix_err.error_type(), "script_exception");
    let json = quorix_err
        .to_envelope()
        .to_json_string()
        .expect("serialize script exception");
    assert!(json.contains("script_exception"));
    assert!(json.contains("compile error"));
    assert!(json.contains("\"script_stack\""));

    let envelope = err.to_envelope();
    assert_eq!(envelope.status, 400);
    assert_eq!(envelope.error.error_type, "script_exception");
    assert_eq!(envelope.error.line, Some(2));
    assert_eq!(envelope.error.col, Some(10));
}

#[test]
fn rejects_unclosed_strings_regexes_and_comments_with_spans() {
    let cases = [
        ("def x = 'unterminated", "string literal", 9),
        ("def x = \"unterminated", "string literal", 9),
        ("def x = /unterminated", "regular expression", 9),
        ("def x = /abc\nreturn x;", "regular expression", 9),
        ("/* unterminated comment", "block comment", 1),
        ("def x = \"bad \\q escape\";", "escape", 14),
        ("def x = \"\\u12\";", "unicode escape", 10),
    ];
    for (source, expected_reason, expected_col) in cases {
        let err = parse(source).expect_err("must fail to lex");
        assert_eq!(err.line, 1, "line mismatch for {source}");
        assert_eq!(err.col, expected_col, "col mismatch for {source}");
        assert!(!err.snippet.is_empty(), "empty snippet for {source}");
        assert!(
            err.reason.contains(expected_reason),
            "reason '{}' for {source} should contain '{expected_reason}'",
            err.reason
        );
    }
}

#[test]
fn rejects_deep_recursion_dos_above_max_parse_depth() {
    let handle = std::thread::Builder::new()
        .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
        .spawn(|| {
            let depth = MAX_PARSE_DEPTH + 64;
            let source = format!("{}1{}", "(".repeat(depth), ")".repeat(depth));
            let err = parse(&source).expect_err("deep nesting must be rejected");
            assert!(err.reason.contains("maximum parse depth"));
            assert!(err.line >= 1);
            assert!(err.col >= 1);

            let unary = format!("{}true", "!".repeat(depth));
            let err = parse(&unary).expect_err("deep unary chain must be rejected");
            assert!(err.reason.contains("maximum parse depth"));

            let blocks = format!("{}{}", "if (true) { ".repeat(200), "}".repeat(200));
            let err = parse(&blocks).expect_err("deep statement nesting must be rejected");
            assert!(err.reason.contains("maximum parse depth"));
        })
        .expect("spawn");
    handle.join().expect("thread must not overflow");
}

#[test]
fn rejects_deep_left_associative_expression_chains() {
    let handle = std::thread::Builder::new()
        .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
        .spawn(|| {
            let over = MAX_CHAIN_HEIGHT + 10;
            let plus = format!("return {}1", "1+".repeat(over));
            let err = parse(&plus).expect_err("deep binary chain must be rejected");
            assert!(err.reason.contains("chain height"));
            assert_eq!(err.to_script_exception().status_code(), 400);
            assert_eq!(err.to_script_exception().error_type(), "script_exception");

            let member = format!("return a{}", ".b".repeat(over));
            let err = parse(&member).expect_err("deep member chain must be rejected");
            assert!(err.reason.contains("chain height"));

            let index = format!("return a{}", "[0]".repeat(over));
            let err = parse(&index).expect_err("deep index chain must be rejected");
            assert!(err.reason.contains("chain height"));

            let call = format!("return a{}", "()".repeat(over));
            let err = parse(&call).expect_err("deep call chain must be rejected");
            assert!(err.reason.contains("chain height"));

            let instanceof = format!("return a{}", " instanceof Object".repeat(over));
            let err = parse(&instanceof).expect_err("deep instanceof chain must be rejected");
            assert!(err.reason.contains("chain height"));

            let mref = format!("return a{}", "::b".repeat(over));
            let err = parse(&mref).expect_err("deep method ref chain must be rejected");
            assert!(err.reason.contains("chain height"));

            let elseif = format!(
                "int x=5; {} return 0",
                (0..over)
                    .map(|i| format!("if(x=={i})return {i};"))
                    .collect::<Vec<_>>()
                    .join(" else ")
            );
            let err = parse(&elseif).expect_err("deep else-if chain must be rejected");
            assert!(err.reason.contains("chain length"));

            // Chains accepted by OpenSearch stay accepted within MAX_CHAIN_HEIGHT (and balanced `&&` beyond it).
            let ok_plus = format!("int x=1; return {}", vec!["x"; 900].join("+"));
            assert!(parse(&ok_plus).is_ok());
            let ok_and = format!("boolean x=true; return {}", vec!["x"; 2_000].join("&&"));
            assert!(parse(&ok_and).is_ok());
            let ok_elseif = format!(
                "int x=5; {} return 0",
                (0..900)
                    .map(|i| format!("if(x=={i})return {i};"))
                    .collect::<Vec<_>>()
                    .join(" else ")
            );
            assert!(parse(&ok_elseif).is_ok());
            let ok_ternary = format!(
                "int x=5; return {}0",
                (0..900).map(|i| format!("x=={i}?{i}:")).collect::<String>()
            );
            assert!(parse(&ok_ternary).is_ok());
            let ok_method = format!(
                "StringBuilder s=new StringBuilder(); return s{}.toString()",
                ".append('a')".repeat(900)
            );
            assert!(parse(&ok_method).is_ok());
        })
        .expect("spawn");
    handle.join().expect("thread must not overflow");
}

#[test]
fn rejects_invalid_tokens_and_malformed_literals() {
    let lex_cases = [
        ("def x = `bad`;", "unexpected character"),
        ("def x = 0x;", "hexadecimal"),
        ("def x = 0b2;", "binary"),
        ("def x = 08;", "octal"),
        ("def x = 1e;", "exponent"),
        ("def x = 1__2;", "underscore"),
        ("def x = 99999999999999999999999999;", "range"),
    ];
    for (source, expected) in lex_cases {
        let err = lex(source).expect_err("lexing must fail");
        assert!(
            err.reason.contains(expected),
            "reason '{}' for {source} should contain '{expected}'",
            err.reason
        );
        assert!(!err.snippet.is_empty());
        assert!(err.line >= 1 && err.col >= 1);
    }
}

#[test]
fn rejects_invalid_syntax_with_accurate_spans() {
    let source = "def x = 1;\nif (x > 0) {\n  return x\n";
    let err = parse(source).expect_err("unclosed block must fail");
    assert_eq!(err.line, 4);
    assert!(err.reason.contains("expected '}'"));
    assert!(!err.reason.is_empty());

    let assign = parse("1 = 2;").expect_err("literal assignment must fail");
    assert!(assign.reason.contains("assignment target"));
    assert_eq!(assign.line, 1);
    assert_eq!(assign.col, 1);

    let missing_semi = parse("def x = 1 y = 2;").expect_err("missing semicolon must fail");
    assert!(missing_semi.reason.contains("expected ';'"));
    assert_eq!(missing_semi.line, 1);
    assert_eq!(missing_semi.col, 11);
    assert_eq!(missing_semi.snippet, "y");

    let missing_paren = parse("if (x > 0 { return 1; }").expect_err("missing ')' must fail");
    assert!(missing_paren.reason.contains("expected ')'"));

    let missing_new = parse("def x = new Foo;").expect_err("malformed new must fail");
    assert!(missing_new.reason.contains("expected '(' or '['"));

    let at = parse("def x = @;").expect_err("stray @ must fail");
    assert!(at.reason.contains("unexpected token '@'"));
    assert_eq!(at.snippet, "@");

    let trailing = parse_expression("1 2").expect_err("trailing token must fail");
    assert!(trailing.reason.contains("trailing token"));
    assert_eq!(trailing.col, 3);
    assert_eq!(trailing.snippet, "2");

    let bad_number_assign = parse("def x = 1__2;").expect_err("bad number must fail");
    assert_eq!(bad_number_assign.line, 1);
    assert_eq!(bad_number_assign.col, 10);
}

#[test]
fn lexes_and_retokenizes_division_and_regex_contexts() {
    let tokens = lex(
        "def ratio = a / b / 2; def p = /a\\/b/i; def full = x ==~ /ok/; def find = y =~ /yes/;",
    )
    .expect("lex mixed regex/division");
    let slash_count = tokens
        .iter()
        .filter(|token| matches!(token.kind, TokenKind::Slash))
        .count();
    assert_eq!(slash_count, 2);
    let regexes: Vec<_> = tokens
        .iter()
        .filter_map(|token| match &token.kind {
            TokenKind::Regex(regex) => Some((regex.pattern.as_str(), regex.flags.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(regexes, vec![("a\\/b", "i"), ("ok", ""), ("yes", "")]);
    assert!(tokens.iter().any(|t| t.kind == TokenKind::Match));
    assert!(tokens.iter().any(|t| t.kind == TokenKind::FullMatch));
}

#[test]
fn parses_ast_spans_across_lines() {
    let script = parse("def x = 1;\nreturn x + 2;").expect("parse multiline");
    assert_eq!(script.statements.len(), 2);
    assert_eq!(script.statements[0].span().line, 1);
    assert_eq!(script.statements[1].span().line, 2);
    assert_eq!(script.span.line, 1);
}

#[test]
fn parses_compound_assignment_and_update_operators() {
    let script = parse("x += 1; x -= 2; x *= 3; x /= 4; x %= 5; x &= 6; x |= 7; x ^= 8; x <<= 1; x >>= 2; x >>>= 3;")
        .expect("parse compound assignments");
    let expected = [
        AssignOp::AddAssign,
        AssignOp::SubAssign,
        AssignOp::MulAssign,
        AssignOp::DivAssign,
        AssignOp::ModAssign,
        AssignOp::BitAndAssign,
        AssignOp::BitOrAssign,
        AssignOp::BitXorAssign,
        AssignOp::ShlAssign,
        AssignOp::ShrAssign,
        AssignOp::UShrAssign,
    ];
    assert_eq!(script.statements.len(), expected.len());
    for (stmt, expected_op) in script.statements.iter().zip(expected) {
        match stmt {
            Stmt::Expr {
                expr: Expr::Assignment { op, .. },
                ..
            } => assert_eq!(*op, expected_op),
            other => panic!("expected assignment, got {other:?}"),
        }
    }
}
