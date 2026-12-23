//! Static type checker, arity-only dispatch, security allowlist, context and
//! unboxed fast-path tests.

use quorix_painless::{
    AllowlistError, PainlessType, ScriptContext, TypedExpr, TypedExprKind, TypedScript, TypedStmt,
    UnboxedKind, allowlist, compile_to_ir, parse, typecheck,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn compile(source: &str, context: ScriptContext) -> TypedScript {
    compile_to_ir(source, context)
        .unwrap_or_else(|err| panic!("script failed to compile in {context}: {source}\n{err}"))
}

fn assert_compile_error(source: &str, context: ScriptContext, expected: &[&str]) -> String {
    let err = compile_to_ir(source, context).expect_err(&format!(
        "script must fail to compile in {context}: {source}"
    ));
    for term in expected {
        assert!(
            err.reason.contains(term),
            "reason '{}' for `{source}` should contain '{term}'",
            err.reason
        );
    }
    assert!(
        err.line >= 1 && err.col >= 1,
        "diagnostic lacks location: {err}"
    );
    assert!(!err.snippet.is_empty(), "diagnostic lacks snippet: {err}");
    err.reason
}

fn returned_expr(ir: &TypedScript) -> &TypedExpr {
    match ir.statements.last().expect("script has a statement") {
        TypedStmt::Return {
            value: Some(expr), ..
        } => expr,
        TypedStmt::Expr { expr, .. } => expr,
        other => panic!("last statement is not an expression/return: {other:?}"),
    }
}

fn var_decl<'a>(ir: &'a TypedScript, name: &str) -> &'a quorix_painless::TypedVarDeclarator {
    for stmt in &ir.statements {
        if let TypedStmt::VarDecl(decl) = stmt
            && let Some(declarator) = decl.declarators.iter().find(|d| d.name == name)
        {
            return declarator;
        }
    }
    panic!("variable '{name}' not found");
}

fn find_resolved<'a>(
    ir: &'a TypedScript,
    method: &str,
) -> Option<&'a quorix_painless::ResolvedMethod> {
    for expr in ir.collect_expressions() {
        if let TypedExprKind::Call {
            resolved: Some(resolved),
            ..
        } = &expr.kind
            && resolved.name == method
        {
            return Some(resolved);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 1. Security allowlist suite (compile-time rejection, zero runtime execution)
// ---------------------------------------------------------------------------

#[test]
fn security_suite_rejects_reflection_io_network_process_and_unlisted_apis() {
    let cases: &[(&str, ScriptContext, &[&str])] = &[
        (
            "return new Class();",
            ScriptContext::PainlessTest,
            &["Class", "allowlist"],
        ),
        (
            "return Class.forName('java.lang.String');",
            ScriptContext::PainlessTest,
            &["Class", "allowlist"],
        ),
        (
            "return ClassLoader.getSystemClassLoader();",
            ScriptContext::PainlessTest,
            &["ClassLoader", "allowlist"],
        ),
        (
            "return new java.lang.reflect.Method();",
            ScriptContext::PainlessTest,
            &["Method", "allowlist"],
        ),
        (
            "return Runtime.getRuntime().exec('id');",
            ScriptContext::PainlessTest,
            &["Runtime", "allowlist"],
        ),
        (
            "return new ProcessBuilder('id').start();",
            ScriptContext::PainlessTest,
            &["ProcessBuilder", "allowlist"],
        ),
        (
            "return new File('/tmp/secret');",
            ScriptContext::PainlessTest,
            &["File", "allowlist"],
        ),
        (
            "Files.readAllBytes(Paths.get('/tmp/secret'));",
            ScriptContext::PainlessTest,
            &["Files", "allowlist"],
        ),
        (
            "return Paths.get('/tmp/secret');",
            ScriptContext::PainlessTest,
            &["Paths", "allowlist"],
        ),
        (
            "return new Socket('localhost', 80);",
            ScriptContext::PainlessTest,
            &["Socket", "allowlist"],
        ),
        (
            "return new URL('http://example.com/');",
            ScriptContext::PainlessTest,
            &["URL", "allowlist"],
        ),
        (
            "return new Thread();",
            ScriptContext::PainlessTest,
            &["Thread", "allowlist"],
        ),
        (
            "return Thread.sleep(10);",
            ScriptContext::PainlessTest,
            &["Thread", "allowlist"],
        ),
        (
            "return System.exit(0);",
            ScriptContext::PainlessTest,
            &["System", "allowlist"],
        ),
        (
            "return Unsafe.getUnsafe();",
            ScriptContext::PainlessTest,
            &["Unsafe", "allowlist"],
        ),
        (
            "return params.x.getClass();",
            ScriptContext::PainlessTest,
            &["getClass", "allowlist"],
        ),
        (
            "return 'abc'.getClass();",
            ScriptContext::PainlessTest,
            &["getClass", "allowlist"],
        ),
        (
            "return params.x.class;",
            ScriptContext::PainlessTest,
            &["class", "allowlist"],
        ),
        (
            "return 'abc'.notifyAll();",
            ScriptContext::PainlessTest,
            &["notifyAll", "allowlist"],
        ),
        (
            "return 'abc'.wait(1);",
            ScriptContext::PainlessTest,
            &["wait", "allowlist"],
        ),
        (
            "return new StringBuilder(1, 2);",
            ScriptContext::PainlessTest,
            &["StringBuilder"],
        ),
        (
            "return new ArrayList(1, 2);",
            ScriptContext::PainlessTest,
            &["ArrayList"],
        ),
        (
            "return Math.PHI;",
            ScriptContext::PainlessTest,
            &["PHI", "allowlist"],
        ),
        (
            "return Integer.TYPE;",
            ScriptContext::PainlessTest,
            &["TYPE", "allowlist"],
        ),
        (
            "return String::getClass;",
            ScriptContext::PainlessTest,
            &["getClass", "allowlist"],
        ),
        (
            "Runtime r = params.r; return r;",
            ScriptContext::PainlessTest,
            &["Runtime", "allowlist"],
        ),
        (
            "return java.lang.Runtime.getRuntime();",
            ScriptContext::PainlessTest,
            &["java.lang.Runtime", "allowlist"],
        ),
        (
            "return java.io.File.separator;",
            ScriptContext::PainlessTest,
            &["java.io.File", "allowlist"],
        ),
    ];
    for (source, context, expected) in cases {
        let err = compile_to_ir(*source, *context)
            .expect_err(&format!("security violation compiled: {source}"));
        for term in *expected {
            assert!(
                err.reason.contains(term),
                "reason '{}' for `{source}` should contain '{term}'",
                err.reason
            );
        }
        assert_eq!(err.to_envelope().status, 400);
        assert_eq!(err.to_envelope().error.error_type, "script_exception");
        assert!(!err.snippet.is_empty());
    }
}

#[test]
fn allowlist_api_matches_required_classes_and_dangerous_classes() {
    for blocked in [
        "Class",
        "ClassLoader",
        "Method",
        "Runtime",
        "ProcessBuilder",
        "File",
        "Files",
        "Paths",
        "Socket",
        "URL",
        "Thread",
        "Unsafe",
        "java.lang.Runtime",
        "java.lang.reflect.Field",
    ] {
        assert!(
            !allowlist::is_class_allowed(blocked),
            "{blocked} must be blocked"
        );
    }
    for allowed in [
        "String",
        "Math",
        "List",
        "ArrayList",
        "Map",
        "HashMap",
        "Set",
        "HashSet",
        "Collection",
        "Stream",
        "Pattern",
        "Matcher",
        "StringBuilder",
        "CharSequence",
        "Integer",
        "Long",
        "Float",
        "Double",
        "Boolean",
        "Number",
        "Objects",
        "Arrays",
        "Collections",
        "ZonedDateTime",
        "Instant",
        "LocalDate",
        "Duration",
        "ZoneId",
        "DocValues",
        "Field",
        "Score",
        "Debug",
        "GeoPoint",
        "GeoShape",
        "IllegalArgumentException",
        "IllegalStateException",
        "Exception",
    ] {
        assert!(
            allowlist::is_class_allowed(allowed),
            "{allowed} must be allowed"
        );
    }

    // `System` offers its two clocks and nothing else.
    for clock in ["currentTimeMillis", "nanoTime"] {
        let ir = compile(
            &format!("return System.{clock}();"),
            ScriptContext::PainlessTest,
        );
        assert_eq!(returned_expr(&ir).ty, PainlessType::Long);
    }
    for refused in [
        "System.exit(0);",
        "System.gc();",
        "return System.getProperty('a');",
        "return System.getenv();",
        "return System.getenv('PATH');",
        "return System.out;",
        "return new System();",
    ] {
        assert!(
            compile_to_ir(refused, ScriptContext::PainlessTest).is_err(),
            "{refused} must be refused"
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Arity-only method dispatch
// ---------------------------------------------------------------------------

#[test]
fn arity_only_dispatch_matcher_named_group_and_group_overloads() {
    let ir = compile(
        "Matcher m = params.regex.matcher(params.text); return m.namedGroup('name');",
        ScriptContext::PainlessTest,
    );
    let expr = returned_expr(&ir);
    assert_eq!(expr.ty, PainlessType::String);
    assert_eq!(expr.unboxed_kind, UnboxedKind::BoxedDef);
    let resolved = find_resolved(&ir, "namedGroup").expect("namedGroup resolved");
    assert_eq!(resolved.owner, "Matcher");
    assert_eq!(resolved.arity, 1);
    assert_eq!(resolved.return_type, PainlessType::String);

    let zero_arg = compile(
        "Matcher m = params.regex.matcher(params.text); return m.group();",
        ScriptContext::PainlessTest,
    );
    assert_eq!(returned_expr(&zero_arg).ty, PainlessType::String);
    let resolved_zero = find_resolved(&zero_arg, "group").expect("group() resolved");
    assert_eq!(resolved_zero.arity, 0);
    assert_eq!(resolved_zero.return_type, PainlessType::String);

    let one_arg_int = compile(
        "Matcher m = params.regex.matcher(params.text); return m.group(0);",
        ScriptContext::PainlessTest,
    );
    assert_eq!(returned_expr(&one_arg_int).ty, PainlessType::String);
    let resolved_int = find_resolved(&one_arg_int, "group").expect("group(int) resolved");
    assert_eq!(resolved_int.arity, 1);
    assert_eq!(resolved_int.return_type, PainlessType::String);

    let one_arg_name = compile(
        "Matcher m = params.regex.matcher(params.text); return m.group('name');",
        ScriptContext::PainlessTest,
    );
    assert_eq!(returned_expr(&one_arg_name).ty, PainlessType::String);
    let resolved_name = find_resolved(&one_arg_name, "group").expect("group(String) resolved");
    assert_eq!(resolved_name.arity, 1);

    assert_compile_error(
        "Matcher m = params.regex.matcher(params.text); return m.group(1, 2);",
        ScriptContext::PainlessTest,
        &["group", "2 argument", "allowlist"],
    );
    assert_compile_error(
        "Matcher m = params.regex.matcher(params.text); return m.namedGroup();",
        ScriptContext::PainlessTest,
        &["namedGroup", "0 argument", "allowlist"],
    );
    assert_compile_error(
        "Matcher m = params.regex.matcher(params.text); return m.namedGroup(0);",
        ScriptContext::PainlessTest,
        &["namedGroup", "compatible"],
    );
}

#[test]
fn arity_only_dispatch_string_substring_and_overload_tie_breaks() {
    let one = compile(
        "String s = params.s; return s.substring(1);",
        ScriptContext::PainlessTest,
    );
    assert_eq!(returned_expr(&one).ty, PainlessType::String);
    assert_eq!(
        find_resolved(&one, "substring").expect("substring1").arity,
        1
    );

    let two = compile(
        "String s = params.s; return s.substring(1, 3);",
        ScriptContext::PainlessTest,
    );
    assert_eq!(returned_expr(&two).ty, PainlessType::String);
    assert_eq!(
        find_resolved(&two, "substring").expect("substring2").arity,
        2
    );

    assert_compile_error(
        "String s = params.s; return s.substring();",
        ScriptContext::PainlessTest,
        &["substring", "0 argument", "allowed arities: 1, 2"],
    );
    assert_compile_error(
        "String s = params.s; return s.substring(1, 2, 3);",
        ScriptContext::PainlessTest,
        &["substring", "3 argument", "allowed arities: 1, 2"],
    );
    assert_compile_error(
        "String s = params.s; return s.length(1);",
        ScriptContext::PainlessTest,
        &["length", "1 argument", "allowed arities: 0"],
    );

    // Same-arity Math overloads are resolved deterministically from static arg types.
    let int_max = compile("return Math.max(1, 2);", ScriptContext::Score);
    assert_eq!(returned_expr(&int_max).ty, PainlessType::Int);
    let long_max = compile("return Math.max(1L, 2L);", ScriptContext::Score);
    assert_eq!(returned_expr(&long_max).ty, PainlessType::Long);
    let double_max = compile("return Math.max(1, 2.0);", ScriptContext::Score);
    assert_eq!(returned_expr(&double_max).ty, PainlessType::Double);
}

// ---------------------------------------------------------------------------
// 3. Java integer division & numeric promotion
// ---------------------------------------------------------------------------

#[test]
fn java_integer_division_does_not_promote_to_double() {
    let int_div = compile("return 5 / 2;", ScriptContext::Score);
    let expr = returned_expr(&int_div);
    assert_eq!(expr.ty, PainlessType::Int);
    assert_eq!(expr.unboxed_kind, UnboxedKind::I32);
    assert_eq!(expr.unboxed, UnboxedKind::I32);

    let long_div = compile("return 5L / 2;", ScriptContext::Score);
    let expr = returned_expr(&long_div);
    assert_eq!(expr.ty, PainlessType::Long);
    assert_eq!(expr.unboxed_kind, UnboxedKind::I64);

    let int_div_double = compile("return 5 / 2.0;", ScriptContext::Score);
    let expr = returned_expr(&int_div_double);
    assert_eq!(expr.ty, PainlessType::Double);
    assert_eq!(expr.unboxed_kind, UnboxedKind::F64);

    let int_div_float = compile("return 5 / 2.0f;", ScriptContext::Score);
    let expr = returned_expr(&int_div_float);
    assert_eq!(expr.ty, PainlessType::Float);
    assert_eq!(expr.unboxed_kind, UnboxedKind::F32);

    let double_div = compile("return 5.0 / 2;", ScriptContext::Score);
    assert_eq!(returned_expr(&double_div).ty, PainlessType::Double);

    let mod_int = compile("return 5 % 2;", ScriptContext::Score);
    assert_eq!(returned_expr(&mod_int).ty, PainlessType::Int);
}

#[test]
fn java_binary_numeric_promotion_rules() {
    let cases: &[(&str, PainlessType, UnboxedKind)] = &[
        ("return 1 + 2;", PainlessType::Int, UnboxedKind::I32),
        ("return 1 + 2L;", PainlessType::Long, UnboxedKind::I64),
        ("return 1L + 2;", PainlessType::Long, UnboxedKind::I64),
        ("return 1L + 2.0f;", PainlessType::Float, UnboxedKind::F32),
        ("return 1.0f + 2;", PainlessType::Float, UnboxedKind::F32),
        ("return 1.0f + 2.0;", PainlessType::Double, UnboxedKind::F64),
        ("return 1 + 2.0;", PainlessType::Double, UnboxedKind::F64),
        (
            "byte b = 1; short s = 2; return b + s;",
            PainlessType::Int,
            UnboxedKind::I32,
        ),
        (
            "byte b = 1; return b * 2;",
            PainlessType::Int,
            UnboxedKind::I32,
        ),
    ];
    for (source, expected_ty, expected_unboxed) in cases {
        let ir = compile(source, ScriptContext::Score);
        let expr = returned_expr(&ir);
        assert_eq!(expr.ty, *expected_ty, "type mismatch for `{source}`");
        assert_eq!(
            expr.unboxed_kind, *expected_unboxed,
            "unboxed mismatch for `{source}`"
        );
    }

    assert_compile_error(
        "return 'a' - 1;",
        ScriptContext::Score,
        &["operator", "String", "int"],
    );
    assert_compile_error(
        "return true / false;",
        ScriptContext::Score,
        &["operator", "boolean"],
    );
}

// ---------------------------------------------------------------------------
// 4. UnboxedKind fast-path tagging
// ---------------------------------------------------------------------------

#[test]
fn unboxed_kind_tags_primitives_and_boxed_dynamic_values() {
    let primitives = compile(
        "int i = 1; long l = 2L; float f = 3.0f; double d = 4.0; boolean b = true; return d;",
        ScriptContext::Score,
    );
    assert_eq!(var_decl(&primitives, "i").ty, PainlessType::Int);
    assert_eq!(var_decl(&primitives, "i").unboxed_kind, UnboxedKind::I32);
    assert_eq!(var_decl(&primitives, "l").unboxed_kind, UnboxedKind::I64);
    assert_eq!(var_decl(&primitives, "f").unboxed_kind, UnboxedKind::F32);
    assert_eq!(var_decl(&primitives, "d").unboxed_kind, UnboxedKind::F64);
    assert_eq!(var_decl(&primitives, "b").unboxed_kind, UnboxedKind::Bool);
    assert_eq!(returned_expr(&primitives).unboxed_kind, UnboxedKind::F64);

    let numeric_call = compile("return Math.log(params.x + 1.0);", ScriptContext::Score);
    let expr = returned_expr(&numeric_call);
    assert_eq!(expr.ty, PainlessType::Double);
    assert_eq!(expr.unboxed_kind, UnboxedKind::F64);

    let string_len = compile(
        "String s = params.s; return s.length();",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&string_len).ty, PainlessType::Int);
    assert_eq!(returned_expr(&string_len).unboxed_kind, UnboxedKind::I32);

    let bool_call = compile(
        "Matcher m = params.regex.matcher(params.text); return m.find();",
        ScriptContext::Filter,
    );
    assert_eq!(returned_expr(&bool_call).ty, PainlessType::Boolean);
    assert_eq!(returned_expr(&bool_call).unboxed_kind, UnboxedKind::Bool);

    let dynamic = compile("def x = params.x; return x;", ScriptContext::Score);
    assert_eq!(var_decl(&dynamic, "x").ty, PainlessType::Def);
    assert_eq!(var_decl(&dynamic, "x").unboxed_kind, UnboxedKind::BoxedDef);
    assert_eq!(returned_expr(&dynamic).unboxed_kind, UnboxedKind::BoxedDef);

    let string_var = compile("String s = 'a'; return s;", ScriptContext::PainlessTest);
    assert_eq!(
        var_decl(&string_var, "s").unboxed_kind,
        UnboxedKind::BoxedDef
    );
    assert!(!returned_expr(&string_var).unboxed_kind.is_unboxed());
}

// ---------------------------------------------------------------------------
// 5. All eight ScriptContexts, bound globals, and return constraints
// ---------------------------------------------------------------------------

#[test]
fn all_eight_script_contexts_accept_valid_scripts() {
    let score = compile(
        "return doc['likes'].value * params.factor;",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&score).ty, PainlessType::Def);
    assert_eq!(returned_expr(&score).unboxed_kind, UnboxedKind::BoxedDef);

    let score_var = compile("return _score * 2;", ScriptContext::Score);
    assert!(matches!(
        returned_expr(&score_var).ty,
        PainlessType::Float | PainlessType::Double
    ));

    let filter = compile("doc['status'].value == 'active'", ScriptContext::Filter);
    assert_eq!(returned_expr(&filter).ty, PainlessType::Boolean);
    assert_eq!(filter.result_type, Some(PainlessType::Boolean));

    let field = compile(
        "String s = params.s; return s.substring(0, 2);",
        ScriptContext::Field,
    );
    assert_eq!(returned_expr(&field).ty, PainlessType::String);

    let derived = compile("emit(doc['bytes'].value / 1024.0);", ScriptContext::Derived);
    assert_eq!(returned_expr(&derived).ty, PainlessType::Void);
    assert_eq!(returned_expr(&derived).unboxed_kind, UnboxedKind::BoxedDef);

    let derived_if = compile(
        "if (doc['bytes'].value > 0) { emit(doc['bytes'].value); } else { emit(0); }",
        ScriptContext::Derived,
    );
    assert!(matches!(
        derived_if.statements.first(),
        Some(TypedStmt::If { .. })
    ));

    let update = compile("ctx._source.likes += params.count;", ScriptContext::Update);
    assert_eq!(update.context, ScriptContext::Update);
    let update_op = compile("ctx.op = 'noop';", ScriptContext::Update);
    // The update `ctx` is a plain map too, so its entries are `def`.
    assert_eq!(returned_expr(&update_op).ty, PainlessType::Def);

    let ingest = compile("ctx._source.tags.add(params.tag);", ScriptContext::Ingest);
    assert_eq!(ingest.context, ScriptContext::Ingest);
    let ingest_idx = compile("ctx._index = 'new-index';", ScriptContext::Ingest);
    // The ingest `ctx` is a plain map, so its entries are `def`.
    assert_eq!(returned_expr(&ingest_idx).ty, PainlessType::Def);

    let aggs = compile(
        "state.total += doc['amount'].value; return state;",
        ScriptContext::Aggs,
    );
    assert_eq!(returned_expr(&aggs).ty, PainlessType::Def);

    let test_ctx = compile(
        "def total = params.a + params.b; return total;",
        ScriptContext::PainlessTest,
    );
    assert_eq!(returned_expr(&test_ctx).ty, PainlessType::Def);

    let debug = compile("Debug.log('hello');", ScriptContext::PainlessTest);
    assert_eq!(returned_expr(&debug).ty, PainlessType::Void);
    let debug_logger = compile(
        "Debug.logger.log('hello', params);",
        ScriptContext::PainlessTest,
    );
    assert_eq!(returned_expr(&debug_logger).ty, PainlessType::Void);
}

#[test]
fn context_forbidden_globals_and_return_constraints_fail_at_compile_time() {
    // emit(...) is only valid in Derived.
    for context in [
        ScriptContext::Score,
        ScriptContext::Filter,
        ScriptContext::Field,
        ScriptContext::Update,
        ScriptContext::Ingest,
        ScriptContext::Aggs,
        ScriptContext::PainlessTest,
    ] {
        assert_compile_error("emit(1);", context, &["emit", context.as_str()]);
    }

    // ctx is only valid in Update/Ingest.
    for context in [
        ScriptContext::Score,
        ScriptContext::Filter,
        ScriptContext::Field,
        ScriptContext::Derived,
        ScriptContext::Aggs,
        ScriptContext::PainlessTest,
    ] {
        assert_compile_error("return ctx._source.x;", context, &["ctx"]);
    }

    // state is only valid in Aggs.
    for context in [
        ScriptContext::Score,
        ScriptContext::Filter,
        ScriptContext::Field,
        ScriptContext::Derived,
        ScriptContext::Update,
        ScriptContext::Ingest,
        ScriptContext::PainlessTest,
    ] {
        assert_compile_error("return state.x;", context, &["state"]);
    }

    // _score is only valid in Score.
    for context in [
        ScriptContext::Filter,
        ScriptContext::Field,
        ScriptContext::Derived,
        ScriptContext::Update,
        ScriptContext::Ingest,
        ScriptContext::Aggs,
        ScriptContext::PainlessTest,
    ] {
        assert_compile_error("return _score;", context, &["_score"]);
    }

    // doc is not bound in update/ingest/painless_test.
    for context in [
        ScriptContext::Update,
        ScriptContext::Ingest,
        ScriptContext::PainlessTest,
    ] {
        assert_compile_error("return doc['x'].value;", context, &["doc"]);
    }

    // Return-type constraints.
    assert_compile_error(
        "return 'not-a-number';",
        ScriptContext::Score,
        &["String", "score", "numeric"],
    );
    assert_compile_error(
        "return true;",
        ScriptContext::Score,
        &["boolean", "score", "numeric"],
    );
    assert_compile_error(
        "return 1;",
        ScriptContext::Filter,
        &["int", "filter", "boolean"],
    );
    assert_compile_error(
        "return 'x';",
        ScriptContext::Filter,
        &["String", "filter", "boolean"],
    );
    assert_compile_error("return 1;", ScriptContext::Derived, &["derived", "void"]);
    assert_compile_error("42;", ScriptContext::Derived, &["derived", "void", "emit"]);
    assert_compile_error("emit();", ScriptContext::Derived, &["emit", "1 argument"]);
    assert_compile_error("return 1;", ScriptContext::Update, &["update", "void"]);
    assert_compile_error("return 'x';", ScriptContext::Ingest, &["ingest", "void"]);
    assert_compile_error("emit(1);", ScriptContext::Update, &["emit", "update"]);

    // Context helpers agree with the checker.
    for context in ScriptContext::ALL {
        assert_eq!(ScriptContext::from_name(context.as_str()), Some(context));
        assert!(context.allowed_globals().contains(&"params"));
    }
}

// ---------------------------------------------------------------------------
// 6. Operators, casts, lambdas, method refs, helpers, try/catch/finally
// ---------------------------------------------------------------------------

#[test]
fn equality_regex_elvis_null_safe_casts_and_instanceof_are_typed() {
    let structural = compile("return params.a == params.b;", ScriptContext::Filter);
    assert_eq!(returned_expr(&structural).ty, PainlessType::Boolean);
    let reference = compile("return params.a === params.b;", ScriptContext::Filter);
    assert_eq!(returned_expr(&reference).ty, PainlessType::Boolean);
    let negated_ref = compile("return params.a !== params.b;", ScriptContext::Filter);
    assert_eq!(returned_expr(&negated_ref).ty, PainlessType::Boolean);
    let string_ref = compile("return 'a' === 'b';", ScriptContext::Filter);
    assert_eq!(returned_expr(&string_ref).ty, PainlessType::Boolean);
    assert_compile_error(
        "return 1 === 1;",
        ScriptContext::Filter,
        &["reference equality", "reference operands", "int"],
    );

    let find = compile(
        "doc['email'].value =~ /@example\\.com$/",
        ScriptContext::Filter,
    );
    assert_eq!(returned_expr(&find).ty, PainlessType::Boolean);
    let full = compile(
        "doc['code'].value ==~ /[A-Z]{3}-\\d{4}/",
        ScriptContext::Filter,
    );
    assert_eq!(returned_expr(&full).ty, PainlessType::Boolean);
    let pattern_var = compile(
        "def p = /abc/; return params.text ==~ p;",
        ScriptContext::Filter,
    );
    assert_eq!(returned_expr(&pattern_var).ty, PainlessType::Boolean);
    assert_compile_error(
        "return 1 =~ /abc/;",
        ScriptContext::Filter,
        &["regex", "left operand"],
    );

    let elvis = compile(
        "return params.nickname ?: 'anonymous';",
        ScriptContext::PainlessTest,
    );
    assert_eq!(returned_expr(&elvis).ty, PainlessType::Def);
    let null_safe = compile(
        "return params.user?.name?.value;",
        ScriptContext::PainlessTest,
    );
    assert_eq!(returned_expr(&null_safe).ty, PainlessType::Def);
    let elvis_string = compile("def s = 'a'; return s ?: 'b';", ScriptContext::PainlessTest);
    assert_eq!(returned_expr(&elvis_string).ty, PainlessType::Def);

    let cast = compile(
        "return (int) Math.round(params.value);",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&cast).ty, PainlessType::Int);
    assert_eq!(returned_expr(&cast).unboxed_kind, UnboxedKind::I32);
    let cast_double = compile("return (double) doc['count'].value;", ScriptContext::Score);
    assert_eq!(returned_expr(&cast_double).ty, PainlessType::Double);
    assert_eq!(returned_expr(&cast_double).unboxed_kind, UnboxedKind::F64);
    assert_compile_error(
        "return (int) 'abc';",
        ScriptContext::Score,
        &["cannot cast", "String", "int"],
    );

    let instance = compile(
        "if (params.value instanceof String) { return params.value.length(); } return 0;",
        ScriptContext::Score,
    );
    assert!(matches!(
        instance.statements.first(),
        Some(TypedStmt::If { condition, .. }) if condition.ty == PainlessType::Boolean
    ));
    assert_compile_error(
        "return params.x instanceof Class;",
        ScriptContext::PainlessTest,
        &["Class", "allowlist"],
    );
}

#[test]
fn lambdas_method_refs_helpers_and_try_catch_finally_typecheck() {
    let lambda = compile(
        "params.items.stream().map(x -> x * 2).count()",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&lambda).ty, PainlessType::Long);
    let method_ref = compile(
        "params.items.stream().map(String::length).count()",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&method_ref).ty, PainlessType::Long);
    let fn_var = compile(
        "def fn = (a, b) -> a + b; return fn(params.x, params.y);",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&fn_var).ty, PainlessType::Def);
    let fn_block = compile(
        "def fn = (a, b) -> { return a * b; }; return fn(2, 3);",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&fn_block).ty, PainlessType::Def);

    let helper = compile(
        "int helper(int a) { return a * 2 + 1; } return helper(doc['x'].value);",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&helper).ty, PainlessType::Int);
    let this_ref = compile(
        "def f = this::helper; int helper(int x) { return x + 1; } return f(1);",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&this_ref).ty, PainlessType::Def);
    assert_compile_error(
        "def f = this::missing; return f(1);",
        ScriptContext::Score,
        &["missing", "helper function"],
    );
    assert_compile_error(
        "int helper(int a) { return a; } return helper();",
        ScriptContext::Score,
        &["helper", "0 argument", "allowed arities: 1"],
    );
    assert_compile_error(
        "int helper(int a) { return 'bad'; } return helper(1);",
        ScriptContext::Score,
        &["helper", "String", "int"],
    );

    let caught = compile(
        "try { return doc['x'].value; } catch (Exception e) { return 0; }",
        ScriptContext::Score,
    );
    assert_eq!(caught.context, ScriptContext::Score);
    let multi = compile(
        "try { ctx._source.x = 1; } catch (IllegalArgumentException | IllegalStateException e) { ctx.op = 'noop'; } finally { ctx._source.done = true; }",
        ScriptContext::Update,
    );
    assert!(matches!(
        multi.statements.first(),
        Some(TypedStmt::Try { .. })
    ));
    assert_compile_error(
        "try { return 1; } catch (RuntimeException e) { return 0; }",
        ScriptContext::Score,
        &["RuntimeException", "allowlist"],
    );
    assert_compile_error(
        "throw 'not-an-exception';",
        ScriptContext::PainlessTest,
        &["thrown", "String", "exception"],
    );
}

#[test]
fn collections_arrays_maps_and_indexing_are_typed() {
    let list = compile(
        "def xs = [1, 2, 3]; return xs.size();",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&list).ty, PainlessType::Int);
    let map = compile(
        "def m = ['a': 1, 'b': 2]; return m['a'];",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&map).ty, PainlessType::Def);
    let array_len = compile(
        "int[] arr = new int[10]; return arr.length;",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&array_len).ty, PainlessType::Int);
    let array_idx = compile(
        "int[] arr = new int[] {1, 2, 3}; return arr[0];",
        ScriptContext::Score,
    );
    assert_eq!(returned_expr(&array_idx).ty, PainlessType::Int);
    assert_eq!(returned_expr(&array_idx).unboxed_kind, UnboxedKind::I32);
    assert_compile_error(
        "String s = 'x'; return s[0];",
        ScriptContext::PainlessTest,
        &["String", "indexing"],
    );
    assert_compile_error(
        "int[] arr = new int[1]; arr['x'] = 1; return arr[0];",
        ScriptContext::Score,
        &["array index", "integral", "String"],
    );
    assert_compile_error(
        "int x = 1; x = 'bad'; return x;",
        ScriptContext::Score,
        &["cannot assign", "String", "int"],
    );
    assert_compile_error(
        "doc.x = 1;",
        ScriptContext::PainlessTest,
        &["doc", "read-only"],
    );
}

// ---------------------------------------------------------------------------
// 7. Real-world OpenSearch 3.10.1 corpus (from tests/painless_parser.rs)
// ---------------------------------------------------------------------------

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
    "int n = 0; for (int i = 0, j = 10; i < j; i++, j--) { n++; } return n;",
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
fn typechecks_real_world_opensearch_3101_script_corpus() {
    assert!(REAL_WORLD_SCRIPTS.len() >= 50);
    for (idx, source) in REAL_WORLD_SCRIPTS.iter().enumerate() {
        let context = if source.contains("emit(") {
            ScriptContext::Derived
        } else if source.contains("ctx.") {
            ScriptContext::Update
        } else if source.contains("state.") {
            ScriptContext::Aggs
        } else {
            let mut last_error = None;
            let mut chosen = None;
            for candidate in [
                ScriptContext::Score,
                ScriptContext::Filter,
                ScriptContext::Field,
                ScriptContext::PainlessTest,
            ] {
                match compile_to_ir(*source, candidate) {
                    Ok(ir) => {
                        chosen = Some(ir);
                        break;
                    }
                    Err(err) => last_error = Some((candidate, err)),
                }
            }
            let Some(ir) = chosen else {
                let (candidate, err) = last_error.expect("at least one candidate context");
                panic!(
                    "corpus script #{idx} failed in all matching contexts:\n{source}\nlast context {candidate}: {err}"
                );
            };
            assert!(
                !ir.statements.is_empty(),
                "script #{idx} produced no statements"
            );
            continue;
        };
        let ir = compile_to_ir(*source, context).unwrap_or_else(|err| {
            panic!("corpus script #{idx} failed in {context}: {source}\n{err}")
        });
        assert!(
            !ir.statements.is_empty(),
            "script #{idx} produced no statements"
        );
    }
}

#[test]
fn typecheck_accepts_both_ast_and_source_inputs() {
    let script = parse("return 5 / 2;").expect("parse");
    let from_ast = typecheck(&script, ScriptContext::Score).expect("typecheck AST");
    let from_owned = typecheck(script, ScriptContext::Score).expect("typecheck owned AST");
    let from_source = typecheck("return 5 / 2;", ScriptContext::Score).expect("typecheck source");
    assert_eq!(returned_expr(&from_ast).ty, returned_expr(&from_owned).ty);
    assert_eq!(returned_expr(&from_ast).ty, returned_expr(&from_source).ty);
}

#[test]
fn allowlist_resolution_reports_structured_errors() {
    let matcher = PainlessType::Object("Matcher".to_owned());
    assert!(matches!(
        allowlist::resolve_method(&matcher, "getClass", 0, &[]),
        Err(AllowlistError::MethodNotAllowed { .. })
    ));
    assert!(matches!(
        allowlist::resolve_method(&matcher, "namedGroup", 2, &[]),
        Err(AllowlistError::MethodNotAllowed { .. })
    ));
    assert!(matches!(
        allowlist::resolve_method(
            &matcher,
            "group",
            2,
            &[PainlessType::Int, PainlessType::Int]
        ),
        Err(AllowlistError::MethodNotAllowed { .. })
    ));
    assert!(allowlist::resolve_method(&matcher, "find", 0, &[]).is_ok());
    assert!(allowlist::resolve_method(&matcher, "find", 1, &[PainlessType::Int]).is_ok());
    assert!(allowlist::resolve_method(&matcher, "find", 2, &[]).is_err());
}

#[test]
fn variables_of_the_context_cannot_be_redefined() {
    let already = ["variable [params] is already defined"];
    for source in [
        "int params = 1; return params",
        "def params = 1; return params",
        "for (params in [1]) { return params } return 0",
        "return [1].stream().mapToInt(params -> params).sum()",
    ] {
        assert_compile_error(source, ScriptContext::Score, &already);
    }
    assert_compile_error(
        "int doc = 1; return doc",
        ScriptContext::Filter,
        &["variable [doc] is already defined"],
    );
    assert_compile_error(
        "int _score = 1; return _score",
        ScriptContext::Score,
        &["variable [_score] is already defined"],
    );
    assert_compile_error(
        "int ctx = 1;",
        ScriptContext::Update,
        &["variable [ctx] is already defined"],
    );
    // Names that the context does not provide stay free.
    compile("int doc = 1; return doc", ScriptContext::PainlessTest);
    compile("int ctx = 1; return ctx", ScriptContext::Score);
}

#[test]
fn instanceof_accepts_class_names_of_the_allowlist() {
    compile(
        "for (e in params.m.entrySet()) { if (e instanceof Map.Entry) { return 1 } } return 0",
        ScriptContext::Score,
    );
}

#[test]
fn function_parameters_and_aggregation_scripts_may_reuse_context_names() {
    compile(
        "int f(int doc, int params) { return doc + params } return f(1, 2)",
        ScriptContext::Score,
    );
    compile(
        "def doc = 1; def state = 2; return doc + state",
        ScriptContext::Aggs,
    );
}
