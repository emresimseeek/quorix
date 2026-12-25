//! Tests for Painless stdlib (Math, primitive parsing,
//! Collections, bounded Streams, `java.time` via jiff) and the security-guarded
//! `doc['field']` Doc Values bridge.

use std::cmp::Ordering;
use std::collections::HashMap;

use quorix_common::{FieldMaskingRule, FlsPolicy, MaskingAlgorithm, SecurityContext};
use quorix_painless::{
    Arrays, Boolean, ChronoUnit, Collections, DateTimeFormatter, DayOfWeek, DefValue, DocValue,
    DocValuesFieldKind, DocValuesProvider, DocValuesRef, Double, Duration, EMPTY_FIELD_MESSAGE,
    Float, GeoPoint, Instant, Integer, LocalDate, LocalDateTime, LocalTime, Long, Math,
    PainlessList, PainlessMap, PainlessSet, Period, ScriptArena, ScriptDocValues, ScriptError,
    Stream, ValueTag, ZoneId, ZoneOffset, ZonedDateTime, fielddata_disabled_message,
    haversin_meters,
};

// ---------------------------------------------------------------------------
// Math & primitive parsing
// ---------------------------------------------------------------------------

#[test]
fn math_constants_and_all_standard_methods() {
    assert!((Math::PI - std::f64::consts::PI).abs() < f64::EPSILON);
    assert!((Math::E - std::f64::consts::E).abs() < f64::EPSILON);

    assert_eq!(Math::abs_i32(-9), 9);
    assert_eq!(Math::abs_i64(-9_000_000_000), 9_000_000_000);
    assert_eq!(Math::abs_f32(-1.5), 1.5);
    assert_eq!(Math::abs_f64(-1.5), 1.5);

    assert_eq!(Math::min_i32(2, 3), 2);
    assert_eq!(Math::min_i64(2, 3), 2);
    assert_eq!(Math::min_f32(2.0, 3.0), 2.0);
    assert_eq!(Math::min_f64(2.0, 3.0), 2.0);
    assert!(Math::min_f64(f64::NAN, 1.0).is_nan());
    assert!(Math::max_f64(1.0, f64::NAN).is_nan());
    assert!(Math::min_f64(0.0, -0.0).is_sign_negative());
    assert!(Math::max_f64(-0.0, 0.0).is_sign_positive());
    assert_eq!(Math::max_i32(2, 3), 3);
    assert_eq!(Math::max_i64(2, 3), 3);
    assert_eq!(Math::max_f32(2.0, 3.0), 3.0);
    assert_eq!(Math::max_f64(2.0, 3.0), 3.0);

    assert_eq!(Math::ceil(2.1), 3.0);
    assert_eq!(Math::floor(2.9), 2.0);
    assert_eq!(Math::round_f64(2.5), 3);
    assert_eq!(Math::round_f64(-2.5), -2);
    assert_eq!(Math::round_f64(f64::NAN), 0);
    assert_eq!(Math::round_f32(1.5), 2);
    assert_eq!(Math::rint(2.5), 2.0);
    assert_eq!(Math::rint(3.5), 4.0);

    assert!((Math::sqrt(9.0) - 3.0).abs() < 1e-12);
    assert!((Math::cbrt(27.0) - 3.0).abs() < 1e-12);
    assert!((Math::pow(2.0, 10.0) - 1024.0).abs() < 1e-12);
    assert!((Math::exp(1.0) - Math::E).abs() < 1e-12);
    assert!((Math::expm1(1e-8) - 1e-8).abs() < 1e-12);
    assert!((Math::log(Math::E) - 1.0).abs() < 1e-12);
    assert!((Math::log10(1000.0) - 3.0).abs() < 1e-12);
    assert!((Math::log1p(1e-8) - 1e-8).abs() < 1e-12);

    let x = 0.75;
    assert!((Math::sin(x).powi(2) + Math::cos(x).powi(2) - 1.0).abs() < 1e-12);
    assert!((Math::tan(0.5) - Math::sin(0.5) / Math::cos(0.5)).abs() < 1e-12);
    assert!((Math::asin(0.5) - std::f64::consts::FRAC_PI_6).abs() < 1e-12);
    assert!((Math::acos(0.5) - std::f64::consts::FRAC_PI_3).abs() < 1e-12);
    assert!((Math::atan(1.0) - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    assert!((Math::atan2(1.0, 1.0) - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    assert!((Math::sinh(0.5) - 0.5_f64.sinh()).abs() < 1e-12);
    assert!((Math::cosh(0.5) - 0.5_f64.cosh()).abs() < 1e-12);
    assert!((Math::tanh(0.5) - 0.5_f64.tanh()).abs() < 1e-12);
    assert!((Math::hypot(3.0, 4.0) - 5.0).abs() < 1e-12);
    assert_eq!(Math::signum(2.5), 1.0);
    assert_eq!(Math::signum(-2.5), -1.0);
    assert!(Math::signum(-0.0).is_sign_negative());
    assert!((Math::to_degrees(Math::PI) - 180.0).abs() < 1e-12);
    assert!((Math::to_radians(180.0) - Math::PI).abs() < 1e-12);

    assert_eq!(Math::floor_div_i32(-7, 3), Ok(-3));
    assert_eq!(Math::floor_mod_i32(-7, 3), Ok(2));
    assert_eq!(
        Math::add_exact_i32(i32::MAX, 1),
        Err(ScriptError::IllegalArgumentMessage(
            "integer overflow".to_owned()
        ))
    );
    assert_eq!(Math::to_int_exact(42), Ok(42));
}

#[test]
fn primitive_parsing_and_boxing_helpers() {
    assert_eq!(Integer::parse_int("42"), Ok(42));
    assert_eq!(Integer::parse_int("-2147483648"), Ok(i32::MIN));
    assert_eq!(Integer::parse_int_radix("ff", 16), Ok(255));
    assert_eq!(Integer::parseInt("1010"), Ok(1010));
    assert!(matches!(
        Integer::parse_int("2147483648"),
        Err(ScriptError::NumberFormat(_))
    ));
    assert!(matches!(
        Integer::parse_int("12x"),
        Err(ScriptError::NumberFormat(_))
    ));
    assert!(matches!(
        Integer::parse_int_radix("10", 1),
        Err(ScriptError::IllegalArgumentMessage(_))
    ));
    assert!(matches!(
        Integer::parse_int_radix("10", 37),
        Err(ScriptError::IllegalArgumentMessage(_))
    ));
    assert_eq!(Integer::to_string(-12), "-12");
    assert_eq!(Integer::to_string_radix(255, 16), Ok("ff".to_owned()));
    assert_eq!(Integer::compare(1, 2), -1);

    assert_eq!(Long::parse_long("9223372036854775807"), Ok(i64::MAX));
    assert!(Long::parse_long_radix("ffffffffffffffff", 16).is_err());
    assert_eq!(Long::parse_long_radix("7fffffffffffffff", 16), Ok(i64::MAX));
    assert_eq!(Long::parseLong("-10"), Ok(-10));
    assert!(matches!(
        Long::parse_long("1.5"),
        Err(ScriptError::NumberFormat(_))
    ));
    assert_eq!(Long::to_string_radix(-15, 16), Ok("-f".to_owned()));

    assert_eq!(Double::parse_double("1.5"), Ok(1.5));
    assert_eq!(Double::parse_double(" 2.5d "), Ok(2.5));
    assert!(Double::parse_double("NaN").expect("NaN").is_nan());
    assert_eq!(Double::parse_double("Infinity"), Ok(f64::INFINITY));
    assert_eq!(Double::parse_double("-Infinity"), Ok(f64::NEG_INFINITY));
    assert!(matches!(
        Double::parse_double("abc"),
        Err(ScriptError::NumberFormat(_))
    ));
    assert_eq!(Double::parseDouble("3.25"), Ok(3.25));
    assert_eq!(Double::to_string(1.0), "1.0");
    assert_eq!(Double::to_string(f64::INFINITY), "Infinity");
    assert!(Double::is_nan(f64::NAN));
    assert!(Double::is_infinite(f64::INFINITY));
    assert!(Double::isFinite(1.0));
    assert_eq!(Double::compare(f64::NAN, 1.0), 1);
    assert_eq!(Double::compare(-0.0, 0.0), -1);
    assert_eq!(Double::double_to_long_bits(f64::NAN), 0x7ff8_0000_0000_0000);

    assert_eq!(Float::parse_float("1.5f"), Ok(1.5));
    assert!(Float::parse_float("NaN").expect("NaN").is_nan());
    assert!(matches!(
        Float::parse_float("nope"),
        Err(ScriptError::NumberFormat(_))
    ));
    assert_eq!(Float::to_string(2.0), "2.0");
    assert_eq!(Float::compare(1.0, 2.0), -1);
    assert!(Float::isInfinite(f32::NEG_INFINITY));
    assert!(Float::isFinite(0.0));

    assert!(Boolean::parseBoolean("TRUE"));
    assert!(!Boolean::parse_boolean("yes"));
    assert_eq!(Boolean::to_string(true), "true");
    assert_eq!(Boolean::compare(false, true), -1);
    assert!(Boolean::logical_xor(true, false));

    // NumberFormatException maps to OpenSearch script_exception envelopes.
    let err = Integer::parse_int("bad").expect_err("bad int");
    assert_eq!(err.error_type(), "script_exception");
    assert!(
        err.to_envelope()
            .to_json_string()
            .expect("json")
            .contains("number_format_exception")
    );
}

// ---------------------------------------------------------------------------
// Collections & bounded Streams
// ---------------------------------------------------------------------------

#[test]
fn collections_arrays_and_collections_helpers() {
    let mut arena = ScriptArena::with_default_limits();
    let s1 = arena.alloc_str("beta").expect("str");
    let s2 = arena.alloc_str("alpha").expect("str");
    let h1 = s1.as_chunk_ref().expect("handle");
    let h2 = s2.as_chunk_ref().expect("handle");

    let mut list = PainlessList::new();
    assert!(list.is_empty());
    assert_eq!(list.add(s1), Ok(true));
    assert_eq!(list.add(s2), Ok(true));
    assert_eq!(list.add(DefValue::from_i64(7)), Ok(true));
    assert_eq!(list.size(), 3);
    assert_eq!(list.get(0).map(|v| v.tag()), Ok(ValueTag::Str));
    assert_eq!(list.get(9), Err(ScriptError::IndexOutOfBounds));
    assert!(list.contains(&s2, &arena));
    assert_eq!(list.index_of(&s2, &arena), Some(1));
    assert_eq!(list.sub_list(1, 3).expect("sub").size(), 2);
    let old = list.set(2, DefValue::from_i64(1)).expect("set");
    assert_eq!(old.as_i64(), Some(7));
    assert_eq!(list.remove(2).expect("remove").as_i64(), Some(1));
    assert_eq!(list.as_slice().len(), 2);

    // Arena list/map round-trip.
    let arena_list = list.to_arena(&mut arena).expect("to arena");
    let loaded = PainlessList::from_arena(&arena, arena_list).expect("from arena");
    assert_eq!(loaded.size(), 2);
    assert_eq!(loaded.get(0).expect("item"), s1);

    let mut map = PainlessMap::new();
    assert_eq!(map.put(s1, DefValue::from_i64(10), &arena), Ok(None));
    assert_eq!(
        map.put(s1, DefValue::from_i64(11), &arena),
        Ok(Some(DefValue::from_i64(10)))
    );
    assert_eq!(map.get(&s1, &arena), Some(DefValue::from_i64(11)));
    assert_eq!(
        map.get_or_default(&s2, DefValue::from_i64(99), &arena),
        DefValue::from_i64(99)
    );
    assert!(map.contains_key(&s1, &arena));
    assert!(map.contains_value(&DefValue::from_i64(11), &arena));
    assert_eq!(map.key_set().size(), 1);
    assert_eq!(map.values().size(), 1);
    assert_eq!(map.entry_set().len(), 1);
    let arena_map = map.to_arena(&mut arena).expect("to arena");
    let loaded_map = PainlessMap::from_arena(&arena, arena_map).expect("from arena");
    assert_eq!(loaded_map.get(&s1, &arena), Some(DefValue::from_i64(11)));
    assert_eq!(map.remove(&s1, &arena), Ok(Some(DefValue::from_i64(11))));

    let mut set = PainlessSet::new();
    assert_eq!(set.add(s1, &arena), Ok(true));
    assert_eq!(set.add(s1, &arena), Ok(false));
    assert_eq!(set.add(s2, &arena), Ok(true));
    assert_eq!(set.size(), 2);
    assert!(set.contains(&s2, &arena));
    assert_eq!(set.remove(&s2, &arena), Ok(true));
    assert_eq!(set.to_list().size(), 1);

    // Arrays helpers.
    let mut values = vec![
        DefValue::from_i64(3),
        DefValue::from_i64(1),
        DefValue::from_i64(2),
    ];
    Arrays::sort(&mut values, &arena).expect("array sort");
    assert_eq!(
        values.iter().filter_map(|v| v.as_i64()).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert_eq!(
        Arrays::binary_search(&values, &DefValue::from_i64(2), &arena),
        Ok(1)
    );
    assert_eq!(
        Arrays::binary_search(&values, &DefValue::from_i64(4), &arena),
        Ok(-4)
    );
    assert!(Arrays::equals(&values, &values, &arena));
    assert_eq!(Arrays::copy_of(&values, 5).len(), 5);
    assert_eq!(
        Arrays::copy_of_range(&values, 1, 4).expect("range").len(),
        3
    );
    let mut fill = vec![DefValue::from_i64(0); 2];
    Arrays::fill(&mut fill, DefValue::from_i64(9));
    assert_eq!(fill[1].as_i64(), Some(9));

    // Collections unmodifiable/sort/reverse/min/max/binarySearch.
    let mut col_list = PainlessList::from_items([
        DefValue::from_i64(5),
        DefValue::from_i64(1),
        DefValue::from_i64(3),
    ]);
    Collections::sort(&mut col_list, &arena).expect("sort");
    assert_eq!(col_list.get(0).expect("get").as_i64(), Some(1));
    assert_eq!(
        Collections::max(&col_list, &arena).expect("max").as_i64(),
        Some(5)
    );
    assert_eq!(
        Collections::min(&col_list, &arena).expect("min").as_i64(),
        Some(1)
    );
    assert_eq!(
        Collections::binary_search(&col_list, &DefValue::from_i64(3), &arena),
        Ok(1)
    );
    Collections::reverse(&mut col_list).expect("reverse");
    assert_eq!(col_list.get(0).expect("get").as_i64(), Some(5));
    assert_eq!(
        Collections::frequency(&col_list, &DefValue::from_i64(5), &arena),
        1
    );
    assert_eq!(Collections::empty_list().size(), 0);
    assert_eq!(Collections::singleton_list(DefValue::from_i64(1)).size(), 1);
    assert_eq!(Collections::empty_set().size(), 0);
    assert_eq!(Collections::empty_map().size(), 0);

    let mut unmodifiable =
        Collections::unmodifiable_list(PainlessList::from_items([DefValue::from_i64(1)]));
    assert!(matches!(
        unmodifiable.add(DefValue::from_i64(2)),
        Err(ScriptError::IllegalStateMessage(_))
    ));
    let mut unmodifiable_map = Collections::unmodifiable_map(PainlessMap::new());
    assert!(matches!(
        unmodifiable_map.put(DefValue::from_i64(1), DefValue::from_i64(2), &arena),
        Err(ScriptError::IllegalStateMessage(_))
    ));
    let mut unmodifiable_set = Collections::unmodifiable_set(PainlessSet::new());
    assert!(matches!(
        unmodifiable_set.add(DefValue::from_i64(1), &arena),
        Err(ScriptError::IllegalStateMessage(_))
    ));

    // Verify arena string handles still resolve after all operations.
    assert_eq!(arena.get_str(h1), Some("beta"));
    assert_eq!(arena.get_str(h2), Some("alpha"));
}

#[test]
fn collections_sort_and_ordering_use_structural_strings() {
    let mut arena = ScriptArena::with_default_limits();
    let a = arena.alloc_str("a").expect("a");
    let b = arena.alloc_str("b").expect("b");
    let mut list = PainlessList::from_items([b, a]);
    list.sort(&arena).expect("sort strings");
    assert_eq!(list.get(0).expect("first"), a);
    assert_eq!(list.get(1).expect("second"), b);
    list.sort_by(&arena, |_x, _y| Ok(Ordering::Equal))
        .expect("stable");
    assert_eq!(list.get(0).expect("first"), a);
}

#[test]
fn bounded_stream_pipeline_and_budgets() {
    let arena = ScriptArena::with_default_limits();
    let base: Vec<_> = [1_i64, 2, 2, 3, 4, 5]
        .into_iter()
        .map(DefValue::from_i64)
        .collect();

    let filtered = Stream::from_values(base.clone())
        .filter(|v| Ok(v.as_i64().is_some_and(|n| n % 2 == 0)))
        .expect("filter")
        .map(|v| Ok(DefValue::from_i64(v.as_i64().unwrap_or(0) * 10)))
        .expect("map")
        .distinct(&arena)
        .expect("distinct")
        .sorted(&arena)
        .expect("sorted")
        .to_vec();
    assert_eq!(
        filtered
            .iter()
            .filter_map(|v| v.as_i64())
            .collect::<Vec<_>>(),
        vec![20, 40]
    );

    let flat = Stream::from_values([DefValue::from_i64(2), DefValue::from_i64(3)])
        .flat_map(|v| {
            let n = v.as_i64().unwrap_or(0);
            Ok(vec![DefValue::from_i64(n), DefValue::from_i64(n * 10)])
        })
        .expect("flatMap")
        .collect()
        .expect("collect");
    assert_eq!(flat.size(), 4);

    assert_eq!(
        Stream::from_values(base.clone())
            .skip(2)
            .limit(2)
            .expect("limit")
            .count()
            .expect("count"),
        2
    );
    assert!((Stream::from_values(base.clone()).sum().expect("sum") - 17.0).abs() < 1e-12);
    assert!(
        (Stream::from_values([DefValue::from_i64(2), DefValue::from_i64(4)])
            .average()
            .expect("avg")
            - 3.0)
            .abs()
            < 1e-12
    );
    assert_eq!(
        Stream::from_values(base.clone())
            .min(&arena)
            .expect("min")
            .and_then(|v| v.as_i64()),
        Some(1)
    );
    assert_eq!(
        Stream::from_values(base.clone())
            .max(&arena)
            .expect("max")
            .and_then(|v| v.as_i64()),
        Some(5)
    );
    assert!(
        Stream::from_values(base.clone())
            .any_match(|v| Ok(v.as_i64() == Some(4)))
            .expect("any")
    );
    assert!(
        Stream::from_values([DefValue::from_i64(2), DefValue::from_i64(4)])
            .all_match(|v| Ok(v.as_i64().is_some_and(|n| n % 2 == 0)))
            .expect("all")
    );
    assert!(
        Stream::from_values(base.clone())
            .none_match(|v| Ok(v.as_i64() == Some(99)))
            .expect("none")
    );
    assert_eq!(
        Stream::from_values(base.clone())
            .find_first()
            .expect("first")
            .and_then(|v| v.as_i64()),
        Some(1)
    );
    assert_eq!(
        Stream::from_values(base.clone())
            .sorted(&arena)
            .expect("sort")
            .min(&arena)
            .expect("min")
            .and_then(|v| v.as_i64()),
        Some(1)
    );

    // Step budget terminates runaway pipelines cleanly.
    let big: Vec<_> = (0..40).map(DefValue::from_i64).collect();
    let step_err = Stream::with_budget(big.clone(), 8, 100)
        .filter(|_| Ok(true))
        .expect_err("step budget must trip");
    assert!(matches!(
        step_err,
        ScriptError::StreamLimitExceeded {
            kind: "steps",
            limit: 8
        }
    ));

    // Element budget caps materialization.
    let elem_err = Stream::with_budget(big, 1000, 5)
        .filter(|_| Ok(true))
        .expect_err("element budget must trip");
    assert!(matches!(
        elem_err,
        ScriptError::StreamLimitExceeded {
            kind: "elements",
            limit: 5
        }
    ));

    // Smaller budget under Miri stays tiny.
    if cfg!(miri) {
        let tiny: Vec<_> = (0..8).map(DefValue::from_i64).collect();
        assert!(
            Stream::with_budget(tiny, 2, 10)
                .filter(|_| Ok(true))
                .is_err()
        );
    }
}

// ---------------------------------------------------------------------------
// java.time via jiff
// ---------------------------------------------------------------------------

#[test]
fn instant_operations_and_duration() {
    let instant = Instant::of_epoch_millis(1_700_000_000_123).expect("instant");
    assert_eq!(instant.get_epoch_second(), 1_700_000_000);
    assert_eq!(instant.get_nano(), 123_000_000);
    assert_eq!(instant.to_epoch_milli(), 1_700_000_000_123);
    assert_eq!(
        Instant::of_epoch_second(1_700_000_000)
            .expect("sec")
            .get_epoch_second(),
        1_700_000_000
    );
    assert_eq!(
        Instant::of_epoch_second_nano(1, 500_000_000)
            .expect("nano")
            .get_nano(),
        500_000_000
    );
    let parsed = Instant::parse("2024-01-01T00:00:00Z").expect("parse");
    assert_eq!(parsed.get_epoch_second(), 1_704_067_200);
    assert_eq!(
        parsed.plus_seconds(60).expect("plus").get_epoch_second(),
        1_704_067_260
    );
    assert_eq!(
        parsed.minus_millis(1).expect("minus").get_nano(),
        999_000_000
    );
    assert_eq!(parsed.plus_nanos(5).expect("nanos").get_nano(), 5);
    assert_eq!(
        parsed.format("yyyy-MM-dd'T'HH:mm:ss'Z'").expect("fmt"),
        "2024-01-01T00:00:00Z"
    );

    let later = parsed.plus_nanos(1_500_000_000).expect("later");
    assert!(parsed.is_before(&later));
    assert!(later.is_after(&parsed));
    assert!(!later.is_equal(&parsed));
    assert_eq!(parsed.until(&later, ChronoUnit::Seconds).expect("until"), 1);
    assert_eq!(
        parsed.until(&later, ChronoUnit::Millis).expect("until"),
        1500
    );
    let truncated = later.truncated_to(ChronoUnit::Seconds).expect("trunc");
    assert_eq!(truncated.get_nano(), 0);

    let duration = Duration::parse("PT1H30M15.5S").expect("duration");
    assert_eq!(duration.get_seconds(), 5_415);
    assert_eq!(duration.get_nano(), 500_000_000);
    assert_eq!(duration.to_iso_string(), "PT1H30M15.5S");
    assert_eq!(duration.to_minutes(), 90);
    assert_eq!(duration.to_hours(), 1);
    assert_eq!(duration.to_millis(), 5_415_500);
    assert_eq!(
        Duration::of_seconds_nanos(-1, 500_000_000)
            .expect("neg")
            .get_seconds(),
        -1
    );
    assert_eq!(
        Duration::of_seconds_nanos(-1, 500_000_000)
            .expect("neg")
            .get_nano(),
        500_000_000
    );
    assert!(!duration.is_zero());
    assert!(!duration.is_negative());
    assert!(Duration::of_seconds(-1).expect("neg").is_negative());
    assert_eq!(
        Duration::between(parsed, later)
            .expect("between")
            .to_nanos(),
        1_500_000_000
    );
    assert_eq!(
        parsed.plus(&duration).expect("plus").get_epoch_second(),
        parsed.get_epoch_second() + 5415
    );
    assert_eq!(
        Duration::of_seconds(10)
            .expect("d")
            .plus(&Duration::of_seconds(5).expect("d"))
            .expect("plus")
            .get_seconds(),
        15
    );
    assert_eq!(Duration::of_millis(1500).expect("ms").to_seconds(), 1);
}

#[test]
fn zones_instant_and_zoned_arithmetic_handle_dst() {
    assert_eq!(
        ZoneOffset::parse("+03:00")
            .expect("offset")
            .get_total_seconds(),
        3 * 3600
    );
    assert_eq!(
        ZoneOffset::parse("-05:00")
            .expect("offset")
            .get_total_seconds(),
        -5 * 3600
    );
    assert_eq!(ZoneOffset::utc().id(), "Z");
    assert_eq!(ZoneOffset::parse("Z").expect("z").get_total_seconds(), 0);
    assert_eq!(ZoneOffset::of_hours(2).expect("2h").id(), "+02:00");
    assert!(ZoneOffset::parse("+25:00").is_err());

    let fixed = ZoneId::of("+03:00").expect("fixed");
    assert_eq!(fixed.id(), "+03:00");
    assert_eq!(
        fixed
            .fixed_offset()
            .expect("fixed offset")
            .get_total_seconds(),
        3 * 3600
    );
    let utc = ZoneId::of("UTC").expect("utc");
    assert_eq!(utc.id(), "UTC");
    let ny = ZoneId::of("America/New_York").expect("NY");
    let istanbul = ZoneId::of("Europe/Istanbul").expect("Istanbul");
    assert!(ZoneId::of("Not/AZone").is_err());
    assert!(!ZoneId::available_zone_ids().is_empty());

    let utc_instant = Instant::parse("2024-06-15T12:00:00Z").expect("instant");
    let in_ny = utc_instant.at_zone(&ny);
    let in_istanbul = utc_instant.at_zone(&istanbul);
    let in_fixed = utc_instant.at_zone(&fixed);
    assert_eq!(in_ny.get_hour(), 8);
    assert_eq!(in_ny.get_offset().id(), "-04:00");
    assert_eq!(in_istanbul.get_hour(), 15);
    assert_eq!(in_istanbul.get_offset().id(), "+03:00");
    assert_eq!(in_fixed.get_hour(), 15);
    assert_eq!(in_ny.with_zone_same_instant(&utc).get_hour(), 12);
    assert_eq!(in_ny.to_epoch_second(), utc_instant.get_epoch_second());
    assert_eq!(in_ny.to_instant(), utc_instant);
    assert!(in_ny.is_equal(&in_fixed));
    assert_eq!(in_ny.to_local_date().get_day_of_month(), 15);
    assert_eq!(in_ny.get_day_of_week(), DayOfWeek::Saturday);
    assert_eq!(in_ny.get_zone().id(), "America/New_York");
    assert_eq!(in_fixed.get_zone().id(), "+03:00");

    // Spring-forward DST gap: 01:30 EST + 1h = 03:30 EDT.
    let before_gap = ZonedDateTime::of(2024, 3, 10, 1, 30, 0, 0, &ny).expect("before gap");
    assert_eq!(before_gap.get_offset().id(), "-05:00");
    let after_hour = before_gap.plus_hours(1).expect("plus hour");
    assert_eq!(after_hour.get_hour(), 3);
    assert_eq!(after_hour.get_offset().id(), "-04:00");
    // Calendar plusDays preserves local wall time across the DST transition.
    let next_day = before_gap.plus_days(1).expect("plus day");
    assert_eq!((next_day.get_hour(), next_day.get_minute()), (1, 30));
    assert_eq!(next_day.get_day_of_month(), 11);

    // Fall-back fold: 01:30 EDT + 1h = 01:30 EST (different offset).
    let before_fold = ZonedDateTime::of(2024, 11, 3, 1, 30, 0, 0, &ny).expect("before fold");
    assert_eq!(before_fold.get_offset().id(), "-04:00");
    let after_fold = before_fold.plus_hours(1).expect("plus hour");
    assert_eq!(after_fold.get_hour(), 1);
    assert_eq!(after_fold.get_offset().id(), "-05:00");
    assert_eq!(
        before_fold
            .until(&after_fold, ChronoUnit::Hours)
            .expect("until"),
        1
    );

    // Zone conversions and period/duration arithmetic.
    let shifted = before_gap
        .plus_period(&Period::of_months(1))
        .expect("plus period");
    assert_eq!(shifted.get_month_value(), 4);
    assert_eq!(
        before_gap.plus_seconds(30).expect("plus sec").get_second(),
        30
    );
    assert_eq!(
        before_gap.minus_days(1).expect("minus").get_day_of_month(),
        9
    );
    let truncated = after_hour.truncated_to(ChronoUnit::Hours).expect("trunc");
    assert_eq!(truncated.get_hour(), 3);
}

#[test]
fn custom_patterns_optional_sections_and_local_types() {
    let formatter =
        DateTimeFormatter::of_pattern("yyyy-MM-dd['T'HH:mm:ss[XXX]]").expect("formatter");
    let date_only = ZonedDateTime::parse_with_formatter("2024-06-15", &formatter).expect("date");
    assert_eq!(date_only.get_year(), 2024);
    assert_eq!(date_only.get_month_value(), 6);
    assert_eq!(date_only.get_day_of_month(), 15);
    assert_eq!(date_only.get_hour(), 0);

    let full =
        ZonedDateTime::parse_pattern("2024-06-15T12:30:45+03:00", "yyyy-MM-dd['T'HH:mm:ss[XXX]]")
            .expect("full");
    assert_eq!(full.get_hour(), 12);
    assert_eq!(full.get_offset().id(), "+03:00");
    assert_eq!(
        full.format_with(&formatter).expect("format"),
        "2024-06-15T12:30:45+03:00"
    );

    let utc = ZonedDateTime::parse_pattern("2024-06-15T12:30:45Z", "yyyy-MM-dd['T'HH:mm:ss[XXX]]")
        .expect("utc z");
    assert_eq!(utc.get_offset().id(), "Z");
    assert_eq!(
        utc.format("yyyy-MM-dd['T'HH:mm:ss[XXX]]").expect("fmt"),
        "2024-06-15T12:30:45Z"
    );

    let space =
        LocalDateTime::parse_pattern("2024-06-15 12:30:45", "yyyy-MM-dd HH:mm:ss").expect("space");
    assert_eq!(space.get_hour(), 12);
    assert_eq!(space.get_minute(), 30);
    assert_eq!(space.get_second(), 45);
    assert_eq!(
        space.format("yyyy-MM-dd HH:mm:ss").expect("fmt"),
        "2024-06-15 12:30:45"
    );

    let slash = LocalDate::parse_pattern("15/06/2024", "dd/MM/yyyy").expect("slash");
    assert_eq!(slash, LocalDate::of(2024, 6, 15).expect("date"));
    assert_eq!(slash.format("dd/MM/yyyy").expect("fmt"), "15/06/2024");
    assert!(LocalDate::parse_pattern("2024-06-15", "dd/MM/yyyy").is_err());
    assert!(DateTimeFormatter::of_pattern("yyyy-Q").is_err());

    // LocalDate epoch-day round trip and arithmetic.
    let date = LocalDate::of(2024, 1, 31).expect("date");
    assert_eq!(
        LocalDate::of_epoch_day(date.to_epoch_day()).expect("epoch"),
        date
    );
    assert_eq!(date.plus_months(1).expect("month").get_day_of_month(), 29);
    assert_eq!(date.plus_years(1).expect("year").get_year(), 2025);
    assert_eq!(date.get_month().expect("month").value(), 1);
    assert!(LocalDate::of(2024, 2, 29).expect("leap").is_leap_year());
    assert_eq!(
        LocalDate::of(2024, 1, 1)
            .expect("jan")
            .until(&LocalDate::of(2024, 3, 1).expect("mar"), ChronoUnit::Days)
            .expect("days"),
        60
    );

    let start = LocalDate::of(2024, 1, 15).expect("start");
    let end = LocalDate::of(2025, 3, 20).expect("end");
    let period = Period::between(start, end).expect("period");
    assert_eq!(
        (period.get_years(), period.get_months(), period.get_days()),
        (1, 2, 5)
    );
    assert_eq!(start.plus(period).expect("plus period"), end);
    assert_eq!(
        Period::parse("P1Y2M3D").expect("parse"),
        Period::of(1, 2, 3)
    );
    assert_eq!(Period::of_weeks(2).expect("weeks").get_days(), 14);
    assert_eq!(
        period.plus(&Period::of_days(1)).expect("plus").get_days(),
        6
    );

    let local_dt = LocalDateTime::new(2024, 3, 10, 1, 30, 0, 0).expect("ldt");
    assert_eq!(local_dt.plus_hours(2).expect("plus").get_hour(), 3);
    assert_eq!(local_dt.to_local_date().get_day_of_month(), 10);
    assert_eq!(local_dt.to_local_time().get_minute(), 30);
    assert_eq!(
        local_dt
            .until(
                &local_dt.plus_minutes(90).expect("plus"),
                ChronoUnit::Minutes
            )
            .expect("until"),
        90
    );
    assert_eq!(
        local_dt
            .at_zone(&ZoneId::of("UTC").expect("utc"))
            .expect("at zone")
            .get_hour(),
        1
    );
    assert_eq!(LocalTime::of(12, 34).expect("time").get_minute(), 34);
    assert_eq!(
        LocalDateTime::parse("2024-06-15T12:30:45")
            .expect("parse")
            .get_second(),
        45
    );
    assert_eq!(
        LocalDate::parse("2024-06-15")
            .expect("parse")
            .get_day_of_week(),
        DayOfWeek::Saturday
    );
}

// ---------------------------------------------------------------------------
// doc['field'] Doc Values bridge
// ---------------------------------------------------------------------------

enum OwnedValues {
    Long(Vec<i64>),
    Double(Vec<f64>),
    Keyword(Vec<&'static str>),
    Boolean(Vec<bool>),
    GeoPoint(Vec<GeoPoint>),
    Text(Vec<&'static str>),
}

struct TestProvider {
    index: &'static str,
    fields: HashMap<&'static str, (DocValuesFieldKind, OwnedValues)>,
}

impl TestProvider {
    fn new() -> Self {
        let mut fields = HashMap::new();
        fields.insert(
            "counts",
            (
                DocValuesFieldKind::NumericLong,
                OwnedValues::Long(vec![30, 10, 20]),
            ),
        );
        fields.insert(
            "prices",
            (
                DocValuesFieldKind::NumericDouble,
                OwnedValues::Double(vec![f64::NAN, 3.5, -1.25]),
            ),
        );
        fields.insert(
            "tags",
            (
                DocValuesFieldKind::Keyword,
                OwnedValues::Keyword(vec!["zeta", "alpha", "mu"]),
            ),
        );
        fields.insert(
            "flags",
            (
                DocValuesFieldKind::Boolean,
                OwnedValues::Boolean(vec![true, false, true]),
            ),
        );
        fields.insert(
            "dates",
            (
                DocValuesFieldKind::DateMillis,
                OwnedValues::Long(vec![1_700_000_000_000, 1_600_000_000_000]),
            ),
        );
        fields.insert(
            "locations",
            (
                DocValuesFieldKind::GeoPoint,
                OwnedValues::GeoPoint(vec![
                    GeoPoint::new(40.7128, -74.0060),
                    GeoPoint::new(41.0082, 28.9784),
                ]),
            ),
        );
        fields.insert(
            "text_body",
            (
                DocValuesFieldKind::Text,
                OwnedValues::Text(vec!["lorem ipsum"]),
            ),
        );
        fields.insert(
            "secret",
            (
                DocValuesFieldKind::Keyword,
                OwnedValues::Keyword(vec!["top-secret"]),
            ),
        );
        fields.insert(
            "ssn",
            (
                DocValuesFieldKind::Keyword,
                OwnedValues::Keyword(vec!["123-45-6789"]),
            ),
        );
        Self {
            index: "logs-2024",
            fields,
        }
    }
}

impl DocValuesProvider for TestProvider {
    fn index_name(&self) -> &str {
        self.index
    }

    fn field_kind(&self, field: &str) -> Option<DocValuesFieldKind> {
        self.fields.get(field).map(|(kind, _)| *kind)
    }

    fn field_values(&self, field: &str) -> Option<DocValuesRef<'_>> {
        let (kind, values) = self.fields.get(field)?;
        Some(match (kind, values) {
            (DocValuesFieldKind::NumericLong, OwnedValues::Long(v)) => DocValuesRef::Long(v),
            (DocValuesFieldKind::NumericDouble, OwnedValues::Double(v)) => DocValuesRef::Double(v),
            (DocValuesFieldKind::Keyword, OwnedValues::Keyword(v)) => DocValuesRef::Keyword(v),
            (DocValuesFieldKind::Boolean, OwnedValues::Boolean(v)) => DocValuesRef::Boolean(v),
            (DocValuesFieldKind::DateMillis, OwnedValues::Long(v)) => DocValuesRef::DateMillis(v),
            (DocValuesFieldKind::GeoPoint, OwnedValues::GeoPoint(v)) => DocValuesRef::GeoPoint(v),
            (DocValuesFieldKind::Text, OwnedValues::Text(v)) => DocValuesRef::Text(v),
            _ => return None,
        })
    }
}

#[test]
fn doc_values_multi_value_sorted_min_and_accessors() {
    let provider = TestProvider::new();
    let security = SecurityContext::unrestricted();

    let counts = ScriptDocValues::new(&provider, "counts", &security).expect("counts");
    assert_eq!(counts.kind(), Some(DocValuesFieldKind::NumericLong));
    assert_eq!(counts.size(), 3);
    assert!(!counts.is_empty());
    assert_eq!(counts.value(), Ok(DocValue::Long(10)));
    assert_eq!(counts.get(1), Ok(DocValue::Long(10)));
    assert_eq!(counts.get(3), Err(ScriptError::IndexOutOfBounds));
    assert!(counts.contains(DocValue::Long(30)));
    assert!(counts.contains_long(20));
    assert!(!counts.contains_long(99));
    assert_eq!(counts.as_longs(), Some(&[30, 10, 20][..]));
    assert_eq!(counts.to_vec().len(), 3);
    assert_eq!(counts.iter().count(), 3);

    let prices = ScriptDocValues::new(&provider, "prices", &security).expect("prices");
    assert_eq!(prices.value(), Ok(DocValue::Double(-1.25)));

    let tags = ScriptDocValues::new(&provider, "tags", &security).expect("tags");
    assert_eq!(tags.value(), Ok(DocValue::Keyword("alpha")));
    assert!(tags.contains_keyword("mu"));
    assert_eq!(tags.as_keywords(), Some(&["zeta", "alpha", "mu"][..]));

    let flags = ScriptDocValues::new(&provider, "flags", &security).expect("flags");
    assert_eq!(flags.value(), Ok(DocValue::Boolean(false)));

    let dates = ScriptDocValues::new(&provider, "dates", &security).expect("dates");
    assert_eq!(dates.value(), Ok(DocValue::DateMillis(1_600_000_000_000)));

    // Empty/missing field .value exact OpenSearch IllegalState message.
    let missing = ScriptDocValues::new(&provider, "missing", &security).expect("missing");
    assert_eq!(missing.size(), 0);
    assert!(missing.is_empty());
    assert_eq!(missing.get(0), Err(ScriptError::IndexOutOfBounds));
    let err = missing.value().expect_err("empty value");
    assert!(
        matches!(&err, ScriptError::IllegalStateMessage(message) if message == EMPTY_FIELD_MESSAGE)
    );
    assert_eq!(err.detail_message(), EMPTY_FIELD_MESSAGE);
    assert!(err.detail_message().contains("doc[<field>].size()==0"));
}

#[test]
fn doc_values_text_fielddata_error_and_geo_distances() {
    let provider = TestProvider::new();
    let security = SecurityContext::unrestricted();

    let text_err = ScriptDocValues::new(&provider, "text_body", &security)
        .err()
        .expect("text must fail");
    assert!(matches!(text_err, ScriptError::IllegalArgumentMessage(_)));
    assert_eq!(
        text_err.detail_message(),
        fielddata_disabled_message("text_body", "logs-2024")
    );
    let message = text_err.detail_message();
    assert!(message.contains("Fielddata is disabled on [text_body] in [logs-2024]"));
    assert!(message.contains("Text fields are not optimised"));
    assert!(message.contains("fielddata=true"));

    let geo = ScriptDocValues::new(&provider, "locations", &security).expect("geo");
    // Multi-valued geo `.value` returns the lat/lon sorted minimum point.
    assert_eq!(
        geo.value(),
        Ok(DocValue::GeoPoint(GeoPoint::new(40.7128, -74.0060)))
    );
    assert_eq!(geo.get_lat(), Ok(40.7128));
    assert_eq!(geo.get_lon(), Ok(-74.0060));
    assert_eq!(geo.get_latitude(), Ok(40.7128));
    assert_eq!(geo.get_longitude(), Ok(-74.0060));
    assert_eq!(geo.as_geo_points().map(<[GeoPoint]>::len), Some(2));

    // NYC -> London great-circle distance is ~5,570 km.
    let distance = geo.arc_distance(51.5074, -0.1278).expect("arc");
    let expected = haversin_meters(40.7128, -74.0060, 51.5074, -0.1278);
    assert!((distance - expected).abs() < 1e-3);
    assert!((distance - 5_570_222.0).abs() < 25_000.0);
    let arc_default = geo
        .arc_distance_with_default(51.5074, -0.1278, -1.0)
        .expect("arc default");
    assert!((arc_default - distance).abs() < 1e-3);
    let plane = geo.plane_distance(51.5074, -0.1278).expect("plane");
    assert!(plane > 5_000_000.0 && plane < 6_000_000.0);
    let plane_default = geo
        .plane_distance_with_default(51.5074, -0.1278, -1.0)
        .expect("plane default");
    assert!((plane_default - plane).abs() < 1e-3);
    // Degrees outside the globe are not refused.
    assert!(geo.arc_distance(91.0, 0.0).is_ok());

    let missing = ScriptDocValues::new(&provider, "missing_geo", &security).expect("missing");
    assert_eq!(
        missing.arc_distance_with_default(0.0, 0.0, 123.0),
        Ok(123.0)
    );
    assert_eq!(
        missing.plane_distance_with_default(0.0, 0.0, 456.0),
        Ok(456.0)
    );
    assert!(matches!(
        missing.get_lat(),
        Err(ScriptError::IllegalStateMessage(message)) if message == EMPTY_FIELD_MESSAGE
    ));
    assert!(matches!(
        missing.arc_distance(0.0, 0.0),
        Err(ScriptError::IllegalStateMessage(_))
    ));
}

#[test]
fn doc_values_fls_and_masking_fail_closed() {
    let provider = TestProvider::new();

    // FLS exclude: field becomes an empty view; raw slice is never exposed.
    let exclude =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Exclude(vec!["secret".to_owned()]));
    let secret = ScriptDocValues::new(&provider, "secret", &exclude).expect("empty view");
    assert_eq!(secret.kind(), None);
    assert_eq!(secret.size(), 0);
    assert!(secret.is_empty());
    assert!(secret.raw_values().is_none());
    assert!(secret.as_keywords().is_none());
    assert!(!secret.contains_keyword("top-secret"));
    assert!(matches!(
        secret.value(),
        Err(ScriptError::IllegalStateMessage(message)) if message == EMPTY_FIELD_MESSAGE
    ));

    // FLS include allowlist fails closed for every omitted field.
    let include =
        SecurityContext::unrestricted().with_fls(FlsPolicy::Include(vec!["counts".to_owned()]));
    let allowed = ScriptDocValues::new(&provider, "counts", &include).expect("allowed");
    assert_eq!(allowed.value(), Ok(DocValue::Long(10)));
    let denied = ScriptDocValues::new(&provider, "tags", &include).expect("denied");

    assert_eq!(denied.size(), 0);

    // Empty include list fails closed for all fields.
    let empty_include = SecurityContext::unrestricted().with_fls(FlsPolicy::Include(Vec::new()));
    let none = ScriptDocValues::new(&provider, "counts", &empty_include).expect("empty");
    assert!(none.is_empty());

    // Masking rule: fail closed with a structured ScriptError and no raw data.
    let redacted = SecurityContext::unrestricted()
        .with_masking_rule(FieldMaskingRule::new("ssn", MaskingAlgorithm::Redact));
    let masked = ScriptDocValues::new(&provider, "ssn", &redacted)
        .err()
        .expect("masked error");
    assert!(matches!(masked, ScriptError::IllegalStateMessage(_)));
    assert!(masked.detail_message().contains("masked"));
    assert!(!masked.detail_message().contains("123-45-6789"));

    let regex_masked = SecurityContext::unrestricted().with_masking_rule(FieldMaskingRule::new(
        "ssn",
        MaskingAlgorithm::RegexReplace {
            pattern: r"\d".to_owned(),
            replacement: "*".to_owned(),
        },
    ));
    assert!(ScriptDocValues::new(&provider, "ssn", &regex_masked).is_err());
}
