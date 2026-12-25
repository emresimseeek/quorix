//! Expressions with the answers of OpenSearch, one table per group of Java packages. A line is
//! `statements ;; expression => text`; both execution tiers must agree.

use quorix_painless::arena::ScriptArena;
use quorix_painless::context::ScriptContext;
use quorix_painless::vm::{ExecutionOutput, Tier0Inputs, Tier0Vm};
use quorix_painless::{
    DefValue, DocValuesFieldKind, DocValuesProvider, DocValuesRef, GeoPoint, ScriptError, ValueTag,
    compile_tier0, compile_tier1,
};

fn text(arena: &ScriptArena, result: Result<ExecutionOutput, ScriptError>) -> String {
    match result {
        Ok(out) => match (out.value.tag(), out.value.as_chunk_ref()) {
            (ValueTag::Str, Some(handle)) => arena.get_str(handle).unwrap_or("?").to_owned(),
            _ => format!("? {:?}", out.value),
        },
        Err(error) => {
            let message = match &error {
                ScriptError::UnsupportedOperation => String::new(),
                error => error.detail_message(),
            };
            // An exception without a message prints as null.
            format!("E {}", if message.is_empty() { "null" } else { &message })
        }
    }
}

/// The value as a response shows it.
fn json(arena: &ScriptArena, value: DefValue) -> String {
    let handle = value.as_chunk_ref();
    match (value.tag(), handle) {
        (ValueTag::Str, Some(handle)) => format!("\"{}\"", arena.get_str(handle).unwrap_or("?")),
        (ValueTag::List, Some(handle)) => {
            let items = (0..arena.list_len(handle).unwrap_or(0))
                .filter_map(|at| arena.list_get(handle, at))
                .map(|item| json(arena, item))
                .collect::<Vec<_>>();
            format!("[{}]", items.join(", "))
        }
        (ValueTag::I32, _) => value.as_i32().unwrap_or(0).to_string(),
        (ValueTag::I64, _) => value.as_i64().unwrap_or(0).to_string(),
        (ValueTag::F64, _) => value.as_f64().unwrap_or(0.0).to_string(),
        _ => format!("? {value:?}"),
    }
}

/// One document with a field of each kind.
struct Document;

impl DocValuesProvider for Document {
    fn field_kind(&self, field: &str) -> Option<DocValuesFieldKind> {
        Some(match field {
            "g" | "no_g" => DocValuesFieldKind::GeoPoint,
            "k" => DocValuesFieldKind::Keyword,
            "n" => DocValuesFieldKind::NumericLong,
            "f" => DocValuesFieldKind::NumericDouble,
            "d" => DocValuesFieldKind::DateMillis,
            "b" => DocValuesFieldKind::Boolean,
            "u" => DocValuesFieldKind::UnsignedLong,
            _ => return None,
        })
    }

    fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>> {
        const POINTS: &[GeoPoint] = &[
            GeoPoint::new(9.999999990686774, -20.500000035390258),
            GeoPoint::new(40.49999997485429, 29.24999998882413),
        ];
        Some(match field {
            "g" => DocValuesRef::GeoPoint(POINTS),
            "k" => DocValuesRef::Keyword(&["a", "b"]),
            "n" => DocValuesRef::Long(&[3, 5]),
            "f" => DocValuesRef::Double(&[1.5, 2.0]),
            "d" => DocValuesRef::DateMillis(&[1_612_229_400_000]),
            "b" => DocValuesRef::Boolean(&[false, true]),
            "u" => DocValuesRef::UnsignedLong(&[7]),
            _ => return None,
        })
    }
}

/// Text of the result, or `E ` and the message of the exception.
fn answer(case: &str) -> String {
    answer_in(case, ScriptContext::PainlessTest, &Tier0Inputs::new())
}

fn answer_in(case: &str, context: ScriptContext, inputs: &Tier0Inputs<'_>) -> String {
    let (statements, expression) = case.rsplit_once(" ;; ").unwrap_or(("", case));
    let source = format!(
        "{statements}{} return '' + ({expression});",
        if statements.is_empty() { "" } else { ";" }
    );
    let program = match compile_tier0(&source, context) {
        Ok(program) => program,
        Err(error) => return format!("C {error}"),
    };
    let mut arena = ScriptArena::with_default_limits();
    let result = Tier0Vm::new().execute(&program, &mut arena, inputs);
    let found = text(&arena, result);
    // Tier 1 refuses what it cannot run, and must not answer differently.
    if let Ok(compiled) = compile_tier1(&source, context) {
        let mut arena = ScriptArena::with_default_limits();
        let result = compiled.execute(&mut arena, inputs);
        // The caller runs such a script again in the interpreter.
        let refused = matches!(result, Err(ScriptError::NotInTier1(_)));
        let other = text(&arena, result);
        if other != found && !refused {
            return format!("{found} but {other} in tier 1");
        }
    }
    found
}

fn check(table: &str) {
    check_with(table, answer);
}

fn check_with(table: &str, answer: impl Fn(&str) -> String) {
    let mut wrong = Vec::new();
    for line in table.lines().filter(|line| !line.is_empty()) {
        let (case, expected) = line.split_once(" => ").expect("a case with its answer");
        let found = answer(case).replace('\n', "\\n");
        if found != expected {
            wrong.push(format!("{case}\n  expected {expected}\n  found    {found}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn language_and_text_methods() {
    check(include_str!("tables/lang.txt"));
}

#[test]
fn values_of_a_document() {
    let inputs = Tier0Inputs::new().with_doc_values(&Document);
    check_with(include_str!("tables/doc.txt"), |case| {
        answer_in(case, ScriptContext::Field, &inputs)
    });
}

#[test]
fn big_numbers() {
    check(include_str!("tables/math.txt"));
}

#[test]
fn collections_streams_and_helpers() {
    check(include_str!("tables/util.txt"));
}

#[test]
fn dates_and_times() {
    check(include_str!("tables/time.txt"));
}

#[test]
fn number_and_date_formats() {
    check(include_str!("tables/text.txt"));
}

#[test]
fn returned_values_take_the_form_of_a_response() {
    let mut wrong = Vec::new();
    for line in include_str!("tables/returned.txt").lines() {
        let (source, expected) = line.split_once(" => ").expect("a script with its answer");
        let program = compile_tier0(source, ScriptContext::PainlessTest).expect(source);
        let mut arena = ScriptArena::with_default_limits();
        let found = match Tier0Vm::new().execute(&program, &mut arena, &Tier0Inputs::new()) {
            Ok(out) => json(&arena, out.value),
            Err(error) => format!("E {}", error.detail_message()),
        };
        if found != expected {
            wrong.push(format!(
                "{source}\n  expected {expected}\n  found    {found}"
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn an_exception_without_its_catch_goes_on_after_the_finally_block() {
    let source = "def r = ''; try { try { throw new IllegalStateException('s') } \
                  catch (ArithmeticException e) { r = 'a' } finally { r += 'f' } } \
                  catch (IllegalStateException e) { r += e.getMessage() } def q = r ;; q";
    assert_eq!(answer(source), "fs");
}

#[test]
fn statements_without_a_use_are_refused() {
    for line in include_str!("tables/unused.txt").lines() {
        let (source, expected) = line.split_once(" => ").expect("a script with its answer");
        let found = compile_tier0(source, ScriptContext::PainlessTest)
            .map(|_| "accepted".to_owned())
            .unwrap_or_else(|error| error.to_string());
        assert!(
            found.contains(expected),
            "{source}\n  {expected}\n  {found}"
        );
    }
}

/// Every loop and every large value ends at the limits of a script.
#[test]
fn large_work_ends_at_the_limits() {
    for source in [
        "return IntStream.range(0, 2000000000).sum()",
        "return LongStream.rangeClosed(0L, 9000000000L).boxed().collect(Collectors.toList()).size()",
        "return new Random(1L).ints(2000000000L).sum()",
        "return new BigInteger('2').shiftLeft(2000000000).bitLength()",
        "return new BigInteger('3').pow(2000000000).bitLength()",
        "return new BigDecimal('1.1').pow(900000000).scale()",
        "return new BigDecimal('1E+2000000000').toPlainString().length()",
        "return new BigDecimal('1E+2000000000').add(BigDecimal.ONE).precision()",
        "return String.format('%2000000000d', new def[] {1}).length()",
        "return Collections.nCopies(2000000000, 'a').size()",
        "BitSet b = new BitSet(); b.set(2000000000); return b.cardinality()",
        "int[][] a = new int[100000][100000]; return a.length",
        "List l = new ArrayList(); for (;;) { l.add(new BigDecimal('1')); }",
        "TreeMap m = new TreeMap(); int i = 0; for (;;) { m.put(i++, i); }",
    ] {
        let program = compile_tier0(source, ScriptContext::PainlessTest)
            .unwrap_or_else(|error| panic!("{source}: {error}"));
        let mut arena = ScriptArena::with_default_limits();
        let result = Tier0Vm::new().execute(&program, &mut arena, &Tier0Inputs::new());
        assert!(
            result.is_err(),
            "{source}: {:?}",
            result.map(|out| out.value)
        );
    }
}
