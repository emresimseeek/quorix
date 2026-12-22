//! Date, date_nanos and unsigned_long `doc[...]` values: `ZonedDateTime` and unsigned identity.

use quorix_common::SecurityContext;
use quorix_painless::{
    DocValuesFieldKind, DocValuesProvider, DocValuesRef, ScriptArena, ScriptContext, Tier0Inputs,
    Tier0Vm, ValueTag, compile_tier0,
};

struct DateProvider;

impl DocValuesProvider for DateProvider {
    fn field_kind(&self, field: &str) -> Option<DocValuesFieldKind> {
        match field {
            "dt" => Some(DocValuesFieldKind::DateMillis),
            "dn" => Some(DocValuesFieldKind::DateNanos),
            "ul" | "ul_small" => Some(DocValuesFieldKind::UnsignedLong),
            "n" => Some(DocValuesFieldKind::NumericLong),
            _ => None,
        }
    }

    fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>> {
        // 2021-02-02T01:30:00Z and 2024-01-02T00:00:00.000000001Z.
        const MILLIS: &[i64] = &[1_612_229_400_000];
        const NANOS: &[i64] = &[1_704_153_600_000_000_001];
        const BIG: &[u64] = &[u64::MAX];
        const SMALL: &[u64] = &[7];
        const LONGS: &[i64] = &[40];
        match field {
            "dt" => Some(DocValuesRef::DateMillis(MILLIS)),
            "dn" => Some(DocValuesRef::DateNanos(NANOS)),
            "ul" => Some(DocValuesRef::UnsignedLong(BIG)),
            "ul_small" => Some(DocValuesRef::UnsignedLong(SMALL)),
            "n" => Some(DocValuesRef::Long(LONGS)),
            _ => None,
        }
    }
}

fn run_text(source: &str) -> String {
    let security = SecurityContext::unrestricted();
    let provider = DateProvider;
    let inputs = Tier0Inputs::new()
        .with_doc_values(&provider)
        .with_security(&security);
    let mut arena = ScriptArena::with_default_limits();
    let compiled = compile_tier0(source, ScriptContext::Field).expect("compile");
    let output = Tier0Vm::new()
        .execute(&compiled, &mut arena, &inputs)
        .expect("execute");
    match output.value.tag() {
        ValueTag::Str => arena
            .get_str(output.value.as_chunk_ref().expect("chunk"))
            .expect("string")
            .to_owned(),
        ValueTag::I32 | ValueTag::I64 => output.value.as_i64().expect("int").to_string(),
        ValueTag::Bool => output.value.as_bool().expect("bool").to_string(),
        other => panic!("unexpected tag {other:?}"),
    }
}

#[test]
fn date_value_prints_like_zoned_date_time() {
    assert_eq!(
        run_text("return doc['dt'].value.toString();"),
        "2021-02-02T01:30Z"
    );
    assert_eq!(
        run_text("return doc['dn'].value.toString();"),
        "2024-01-02T00:00:00.000000001Z"
    );
}

#[test]
fn date_value_exposes_calendar_accessors() {
    assert_eq!(run_text("return doc['dt'].value.getYear();"), "2021");
    assert_eq!(run_text("return doc['dt'].value.getMonthValue();"), "2");
    assert_eq!(run_text("return doc['dt'].value.getDayOfMonth();"), "2");
    assert_eq!(run_text("return doc['dt'].value.getHour();"), "1");
    assert_eq!(run_text("return doc['dt'].value.getMinute();"), "30");
    assert_eq!(
        run_text("return doc['dt'].value.getMillis();"),
        "1612229400000"
    );
    assert_eq!(run_text("return doc['dt'].value.millis;"), "1612229400000");
    assert_eq!(
        run_text("return doc['dt'].value.toInstant().toEpochMilli();"),
        "1612229400000"
    );
    assert_eq!(
        run_text("return doc['dt'].value.getDayOfWeekEnum().toString();"),
        "TUESDAY"
    );
    assert_eq!(run_text("return doc['dn'].value.getNano();"), "1");
}

#[test]
fn date_value_supports_comparison_and_plus() {
    assert_eq!(
        run_text("return doc['dt'].value.isBefore(doc['dn'].value);"),
        "true"
    );
    assert_eq!(
        run_text("return doc['dn'].value.isAfter(doc['dt'].value);"),
        "true"
    );
    assert_eq!(
        run_text("return doc['dt'].value.plusDays(1).toString();"),
        "2021-02-03T01:30Z"
    );
}

#[test]
fn script_returning_a_date_yields_iso_text() {
    assert_eq!(
        run_text("return doc['dt'].value;"),
        "2021-02-02T01:30:00.000Z"
    );
}

#[test]
fn unsigned_long_keeps_full_range() {
    assert_eq!(
        run_text("return doc['ul'].value.toString();"),
        "18446744073709551615"
    );
    assert_eq!(run_text("return doc['ul'].value.longValue();"), "-1");
}

#[test]
fn small_unsigned_and_plain_numbers_stay_numeric() {
    assert_eq!(run_text("return doc['ul_small'].value + 1;"), "8");
    assert_eq!(run_text("return doc['n'].value * 2;"), "80");
}
