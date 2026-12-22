//! ABI and conformance tests for `DefValue`, `ScriptArena`, and
//! the `extern "C"` `ScriptVmCtx` / `ScriptHelperVtable` trampolines.

use quorix_painless::{
    ChunkHandle, DEFAULT_MAX_CALL_DEPTH, DefValue, SCRIPT_ARENA_CHUNK_BYTES,
    SCRIPT_ARENA_DEFAULT_BYTES, SCRIPT_ARENA_MAX_CHUNKS, SCRIPT_ARENA_MAX_STRING_BYTES, SCRIPT_OK,
    ScriptArena, ScriptError, ScriptHelperVtable, ScriptVmCtx, ValueTag,
};

fn str_handle(value: DefValue) -> ChunkHandle {
    assert_eq!(value.tag(), ValueTag::Str);
    value.as_chunk_ref().expect("string chunk handle")
}

fn list_handle(value: DefValue) -> ChunkHandle {
    assert_eq!(value.tag(), ValueTag::List);
    value.as_chunk_ref().expect("list chunk handle")
}

fn map_handle(value: DefValue) -> ChunkHandle {
    assert_eq!(value.tag(), ValueTag::Map);
    value.as_chunk_ref().expect("map chunk handle")
}

#[test]
fn def_value_is_sixteen_bytes_aligned_eight() {
    assert_eq!(std::mem::size_of::<DefValue>(), 16);
    assert_eq!(std::mem::align_of::<DefValue>(), 8);
    assert_eq!(std::mem::size_of::<ChunkHandle>(), 4);
    assert_eq!(SCRIPT_ARENA_CHUNK_BYTES, 65_536);
    assert_eq!(SCRIPT_ARENA_MAX_CHUNKS, 256);
    assert_eq!(SCRIPT_ARENA_DEFAULT_BYTES, 16 * 1024 * 1024);
}

#[test]
fn def_value_round_trips_full_bit_ranges() {
    let null = DefValue::null();
    assert!(null.is_null());
    assert_eq!(null.tag(), ValueTag::Null);
    assert_eq!(null.as_bool(), None);
    assert_eq!(null.as_i32(), None);
    assert_eq!(null.as_i64(), None);
    assert_eq!(null.as_f64(), None);
    assert_eq!(null.as_chunk_ref(), None);

    for flag in [false, true] {
        let value = DefValue::from_bool(flag);
        assert_eq!(value.tag(), ValueTag::Bool);
        assert_eq!(value.as_bool(), Some(flag));
        assert!(!value.is_null());
    }

    for value in [i32::MIN, -1, 0, 1, i32::MAX] {
        let def = DefValue::from_i32(value);
        assert_eq!(def.tag(), ValueTag::I32);
        assert_eq!(def.as_i32(), Some(value));
        assert_eq!(def.as_i64(), Some(i64::from(value)));
        assert_eq!(def.as_f64(), None);
    }

    // Full 64-bit range: date_nanos and Snowflake IDs must survive untouched.
    let snowflake = 0x0123_4567_89AB_CDEF_i64;
    let date_nanos = 1_700_000_000_000_000_000_i64;
    for value in [
        i64::MIN,
        i64::MIN + 1,
        -1,
        0,
        1,
        i64::MAX - 1,
        i64::MAX,
        snowflake,
        date_nanos,
        -date_nanos,
    ] {
        let def = DefValue::from_i64(value);
        assert_eq!(def.tag(), ValueTag::I64);
        assert_eq!(def.as_i64(), Some(value));
        assert_eq!(def.payload, value as u64);
        assert_eq!(def.as_i32(), None);
        assert_eq!(def.as_f64(), None);
        let raw = def.to_le_bytes();
        assert_eq!(DefValue::from_le_bytes(raw), def);
    }

    // Full IEEE-754 patterns including -0.0 and NaN payload bits (no NaN-boxing).
    let values = [
        0.0_f64,
        -0.0_f64,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN,
        f64::MAX,
        f64::MIN_POSITIVE,
        std::f64::consts::PI,
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0x7ff8_dead_beef_cafe),
        f64::from_bits(0x7ff0_0000_0000_0000),
    ];
    for value in values {
        let def = DefValue::from_f64(value);
        assert_eq!(def.tag(), ValueTag::F64);
        let decoded = def.as_f64().expect("f64 payload");
        assert_eq!(decoded.to_bits(), value.to_bits());
        assert_eq!(def.payload, value.to_bits());
        assert_eq!(def.as_i64(), None);
        let raw = def.to_le_bytes();
        assert_eq!(DefValue::from_le_bytes(raw), def);
    }
    assert_eq!(DefValue::from_f64(-0.0).payload, 0x8000_0000_0000_0000);
}

#[test]
fn def_value_chunk_ref_encoding_and_reference_equality() {
    for tag in [
        ValueTag::Str,
        ValueTag::List,
        ValueTag::Map,
        ValueTag::Date,
        ValueTag::Pattern,
    ] {
        let handle = ChunkHandle::new(255, 65_535);
        let def = DefValue::from_chunk_ref(tag, handle);
        assert_eq!(def.tag(), tag);
        assert_eq!(def.payload, (255_u64 << 16) | 65_535);
        assert_eq!(def.as_chunk_ref(), Some(handle));
        assert!(def.is_chunk_ref());
        assert!(def.tag().is_chunk_ref());
    }
    let typed = DefValue::from_i64(7);
    assert!(!typed.is_chunk_ref());
    let forged = DefValue::from_parts(ValueTag::Str as u64, 1_u64 << 40);
    assert_eq!(forged.as_chunk_ref(), None);
    assert_eq!(ChunkHandle::decode(1 << 24), None);

    let a = DefValue::from_chunk_ref(ValueTag::List, ChunkHandle::new(1, 16));
    let b = DefValue::from_chunk_ref(ValueTag::List, ChunkHandle::new(1, 16));
    let c = DefValue::from_chunk_ref(ValueTag::List, ChunkHandle::new(1, 32));
    assert!(a.reference_eq(&b));
    assert!(!a.reference_eq(&c));
}

#[test]
fn arena_string_lifecycle_and_flags() {
    let mut arena = ScriptArena::with_default_limits();
    assert_eq!(arena.max_chunks(), 256);
    assert_eq!(arena.limit_bytes(), 16 * 1024 * 1024);
    assert_eq!(arena.used_bytes(), 0);
    assert_eq!(arena.allocated_chunks(), 0);

    let empty = arena.alloc_str("").expect("allocate empty string");
    let empty_handle = str_handle(empty);
    assert_eq!(arena.get_str(empty_handle), Some(""));
    assert_eq!(arena.str_byte_len(empty_handle), Some(0));
    assert_eq!(arena.str_is_ascii(empty_handle), Some(true));

    let ascii = arena.alloc_str("hello painless").expect("allocate ascii");
    let ascii_handle = str_handle(ascii);
    assert_eq!(arena.get_str(ascii_handle), Some("hello painless"));
    assert_eq!(arena.str_is_ascii(ascii_handle), Some(true));
    assert_eq!(arena.str_byte_len(ascii_handle), Some(14));

    let turkish = "İstanbul ğüş CJK 漢字";
    let non_ascii = arena.alloc_str(turkish).expect("allocate utf8");
    let non_ascii_handle = str_handle(non_ascii);
    assert_eq!(arena.get_str(non_ascii_handle), Some(turkish));
    assert_eq!(arena.str_is_ascii(non_ascii_handle), Some(false));
    assert_eq!(arena.str_byte_len(non_ascii_handle), Some(turkish.len()));
    assert!(turkish.len() > turkish.chars().count());

    // Exact one-chunk string fits; one byte more is rejected with StringTooLong.
    let max_string = "a".repeat(SCRIPT_ARENA_MAX_STRING_BYTES);
    let max_value = arena.alloc_str(&max_string).expect("max chunk string");
    let max_handle = str_handle(max_value);
    let expected_used = 5 + (5 + 14) + (5 + turkish.len()) + (5 + SCRIPT_ARENA_MAX_STRING_BYTES);
    assert_eq!(arena.used_bytes(), expected_used);
    assert_eq!(arena.get_str(max_handle), Some(max_string.as_str()));
    let too_long = "a".repeat(SCRIPT_ARENA_MAX_STRING_BYTES + 1);
    assert_eq!(arena.alloc_str(&too_long), Err(ScriptError::StringTooLong));
    // The max string is exactly one chunk, so it spilled to a second chunk.
    assert_eq!(arena.allocated_chunks(), 2);

    // Next string spills into chunk 3 while earlier strings stay addressable.
    let spilled = arena.alloc_str("second chunk").expect("spill chunk");
    let spilled_handle = str_handle(spilled);
    assert_eq!(arena.get_str(spilled_handle), Some("second chunk"));
    assert_eq!(arena.get_str(max_handle), Some(max_string.as_str()));
    assert_eq!(arena.allocated_chunks(), 3);
    assert!(arena.used_bytes() <= arena.limit_bytes());

    // Invalid handles are rejected cleanly.
    let bad = ChunkHandle::new(250, 0);
    assert_eq!(arena.get_str(bad), None);
    assert_eq!(arena.str_is_ascii(bad), None);
    assert_eq!(arena.str_byte_len(bad), None);
}

#[test]
fn arena_list_lifecycle_grows_across_chunks() {
    let mut arena = ScriptArena::new(8).expect("arena");
    let list_value = arena.alloc_list().expect("allocate list");
    let list = list_handle(list_value);
    assert_eq!(arena.list_len(list), Some(0));
    assert_eq!(arena.list_get(list, 0), None);
    assert_eq!(
        arena.list_set(list, 0, DefValue::from_i32(1)),
        Err(ScriptError::IndexOutOfBounds)
    );

    // Consume the rest of chunk 0 after the list header so growth must activate
    // further chunks and segment chains.
    let filler_len = SCRIPT_ARENA_CHUNK_BYTES - 12 - 5;
    let filler = "f".repeat(filler_len);
    let filler_value = arena.alloc_str(&filler).expect("filler");
    let filler_handle = str_handle(filler_value);
    assert_eq!(arena.used_bytes(), SCRIPT_ARENA_CHUNK_BYTES);
    assert_eq!(arena.allocated_chunks(), 1);

    const COUNT: u32 = 160;
    for index in 0..COUNT {
        let value = DefValue::from_i64(i64::from(index) * 1_000_000_007);
        arena.list_push(list, value).expect("push list");
        assert_eq!(arena.list_len(list), Some(index + 1));
    }
    assert_eq!(arena.list_get(list, COUNT), None);
    assert_eq!(arena.list_len(list), Some(COUNT));
    assert!(arena.allocated_chunks() >= 2);

    for index in 0..COUNT {
        let expected = DefValue::from_i64(i64::from(index) * 1_000_000_007);
        assert_eq!(arena.list_get(list, index), Some(expected));
    }

    // Overwrite in the middle and at both ends.
    let updated = DefValue::from_f64(-0.0);
    arena.list_set(list, 42, updated).expect("set middle");
    assert_eq!(arena.list_get(list, 42), Some(updated));
    arena
        .list_set(list, 0, DefValue::from_bool(true))
        .expect("set first");
    assert_eq!(arena.list_get(list, 0), Some(DefValue::from_bool(true)));
    arena
        .list_set(list, COUNT - 1, DefValue::from_f64(f64::INFINITY))
        .expect("set last");
    assert_eq!(
        arena.list_get(list, COUNT - 1),
        Some(DefValue::from_f64(f64::INFINITY))
    );
    assert_eq!(
        arena.list_set(list, COUNT, DefValue::null()),
        Err(ScriptError::IndexOutOfBounds)
    );

    // Earlier chunk data stays readable after growth.
    assert_eq!(arena.get_str(filler_handle), Some(filler.as_str()));

    // Structural equality compares list contents across distinct allocations.
    let other_value = arena.alloc_list().expect("second list");
    let other = list_handle(other_value);
    for index in 0..COUNT {
        let item = arena.list_get(list, index).expect("source item");
        arena.list_push(other, item).expect("copy item");
    }
    assert!(!list_value.reference_eq(&other_value));
    assert!(list_value.structural_eq(&other_value, &arena));
    arena
        .list_set(other, 77, DefValue::from_i64(-1))
        .expect("mutate other");
    assert!(!list_value.structural_eq(&other_value, &arena));
}

#[test]
fn arena_map_lifecycle_insert_lookup_remove_and_equality() {
    let mut arena = ScriptArena::new(8).expect("arena");
    let map_value = arena.alloc_map().expect("allocate map");
    let map = map_handle(map_value);
    assert_eq!(arena.map_len(map), Some(0));
    assert_eq!(arena.map_entries(map), Some(Vec::new()));
    assert!(!arena.map_contains_key(map, &DefValue::from_i64(1)));
    assert_eq!(arena.map_get(map, &DefValue::from_i64(1)), None);
    assert_eq!(arena.map_remove(map, &DefValue::from_i64(1)), None);

    // Consume rest of chunk 0 after map header to force cross-chunk growth.
    let filler_len = SCRIPT_ARENA_CHUNK_BYTES - 12 - 5;
    let filler = "m".repeat(filler_len);
    let filler_value = arena.alloc_str(&filler).expect("filler");
    let filler_handle = str_handle(filler_value);
    assert_eq!(arena.used_bytes(), SCRIPT_ARENA_CHUNK_BYTES);

    let key_alpha = str_handle(arena.alloc_str("alpha").expect("key alpha"));
    let key_beta = str_handle(arena.alloc_str("beta").expect("key beta"));
    let value_one = arena.alloc_str("one").expect("value one");
    let value_two = arena.alloc_str("two").expect("value two");
    let alpha = DefValue::from_chunk_ref(ValueTag::Str, key_alpha);
    let beta = DefValue::from_chunk_ref(ValueTag::Str, key_beta);

    assert_eq!(arena.map_insert(map, alpha, value_one), Ok(true));
    assert_eq!(arena.map_insert(map, beta, value_two), Ok(true));
    assert_eq!(arena.map_len(map), Some(2));
    assert!(arena.map_contains_key(map, &alpha));
    assert_eq!(arena.map_get(map, &alpha), Some(value_one));
    assert_eq!(arena.map_get(map, &beta), Some(value_two));

    // Updating with a separately allocated but structurally equal string key.
    let alpha_twin = arena.alloc_str("alpha").expect("twin key");
    let alpha_twin_handle = str_handle(alpha_twin);
    assert_ne!(alpha_twin_handle, key_alpha);
    assert_eq!(arena.map_insert(map, alpha_twin, value_two), Ok(false));
    assert_eq!(arena.map_len(map), Some(2));
    assert_eq!(arena.map_get(map, &alpha), Some(value_two));
    assert_eq!(arena.map_get(map, &alpha_twin), Some(value_two));

    // Remove by structural twin key.
    assert_eq!(arena.map_remove(map, &alpha_twin), Some(value_two));
    assert_eq!(arena.map_len(map), Some(1));
    assert!(!arena.map_contains_key(map, &alpha));
    assert_eq!(arena.map_get(map, &alpha), None);
    assert_eq!(arena.map_get(map, &beta), Some(value_two));
    assert_eq!(arena.map_remove(map, &alpha), None);
    assert_eq!(arena.map_entries(map).map(|entries| entries.len()), Some(1));

    // Push 160 integer-keyed entries across chunks and verify structural lookup.
    for index in 0..160_u64 {
        let key = DefValue::from_i64(1_000 + index as i64);
        let value = DefValue::from_i64(-(index as i64) - 1);
        assert_eq!(arena.map_insert(map, key, value), Ok(true));
    }
    assert_eq!(arena.map_len(map), Some(161));
    assert!(arena.allocated_chunks() >= 2);
    for index in 0..160_u64 {
        let key = DefValue::from_i64(1_000 + index as i64);
        let value = DefValue::from_i64(-(index as i64) - 1);
        assert_eq!(arena.map_get(map, &key), Some(value));
        assert!(arena.map_contains_key(map, &key));
    }
    let entries = arena.map_entries(map).expect("entries");
    assert_eq!(entries.len(), 161);

    // Remove every numeric key, including from the tail segment.
    for index in 0..160_u64 {
        let key = DefValue::from_i64(1_000 + index as i64);
        let value = DefValue::from_i64(-(index as i64) - 1);
        assert_eq!(arena.map_remove(map, &key), Some(value));
    }
    assert_eq!(arena.map_len(map), Some(1));
    assert_eq!(arena.map_get(map, &beta), Some(value_two));
    assert_eq!(arena.get_str(filler_handle), Some(filler.as_str()));

    // Structural equality ignores insertion order and distinct key handles.
    let left_value = arena.alloc_map().expect("left map");
    let right_value = arena.alloc_map().expect("right map");
    let left = map_handle(left_value);
    let right = map_handle(right_value);
    let key_one = DefValue::from_i64(1);
    let key_two = DefValue::from_i64(2);
    let val_one = arena.alloc_str("v1").expect("v1");
    let val_two = arena.alloc_str("v2").expect("v2");
    assert_eq!(arena.map_insert(left, key_one, val_one), Ok(true));
    assert_eq!(arena.map_insert(left, key_two, val_two), Ok(true));
    assert_eq!(arena.map_insert(right, key_two, val_two), Ok(true));
    assert_eq!(arena.map_insert(right, key_one, val_one), Ok(true));
    assert!(left_value.structural_eq(&right_value, &arena));
    assert!(!left_value.reference_eq(&right_value));
    assert_eq!(arena.map_insert(left, key_one, val_two), Ok(false));
    assert!(!left_value.structural_eq(&right_value, &arena));
}

#[test]
fn arena_reset_is_o1_and_reuses_slabs_across_documents() {
    let mut arena = ScriptArena::new(4).expect("arena");
    let mut high_water = 0;
    for doc in 0..6_i64 {
        let a_text = format!("doc-{doc}-payload-{}", "x".repeat(100));
        let b_text = format!("doc-{doc}-second-{}", "y".repeat(100));
        let a = arena.alloc_str(&a_text).expect("alloc a");
        let b = arena.alloc_str(&b_text).expect("alloc b");
        let list_value = arena.alloc_list().expect("list");
        let list = list_handle(list_value);
        for index in 0..32_i64 {
            arena
                .list_push(list, DefValue::from_i64(doc * 100 + index))
                .expect("push");
        }
        assert_eq!(arena.list_len(list), Some(32));
        let map_value = arena.alloc_map().expect("map");
        let map = map_handle(map_value);
        for index in 0..16_i64 {
            let key = DefValue::from_i64(index);
            let value = arena
                .alloc_str(&format!("value-{doc}-{index}"))
                .expect("map value");
            assert_eq!(arena.map_insert(map, key, value), Ok(true));
        }
        assert_eq!(arena.map_len(map), Some(16));
        assert_eq!(arena.get_str(str_handle(a)), Some(a_text.as_str()));
        assert_eq!(arena.get_str(str_handle(b)), Some(b_text.as_str()));
        assert_eq!(
            arena.get_str(str_handle(b)).map(str::len),
            Some(b_text.len())
        );

        let allocated_before = arena.allocated_chunks();
        let allocated_bytes = arena.allocated_bytes();
        let used_before = arena.used_bytes();
        assert!(used_before > 0);
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.allocated_chunks(), allocated_before);
        assert_eq!(arena.allocated_bytes(), allocated_bytes);
        assert!(allocated_bytes <= arena.limit_bytes());
        if doc == 0 {
            high_water = allocated_before;
        } else {
            assert!(allocated_before <= high_water);
        }
        high_water = high_water.max(allocated_before);
    }
    assert!(arena.allocated_chunks() >= 1);
    let retained = arena.allocated_chunks();
    arena.release_chunks();
    assert_eq!(arena.allocated_chunks(), 0);
    assert_eq!(arena.allocated_bytes(), 0);
    assert_eq!(arena.used_bytes(), 0);
    assert!(retained <= 4);

    // Arena is reusable after release.
    let value = arena.alloc_str("fresh").expect("fresh alloc");
    assert_eq!(arena.get_str(str_handle(value)), Some("fresh"));
    assert_eq!(arena.allocated_chunks(), 1);
}

#[test]
fn arena_single_chunk_reset_frees_logical_capacity() {
    let mut arena = ScriptArena::new(1).expect("arena");
    let max = "z".repeat(SCRIPT_ARENA_MAX_STRING_BYTES);
    let first = arena.alloc_str(&max).expect("fills chunk exactly");
    assert_eq!(arena.get_str(str_handle(first)), Some(max.as_str()));
    assert_eq!(arena.used_bytes(), SCRIPT_ARENA_CHUNK_BYTES);
    assert!(matches!(
        arena.alloc_str("overflow"),
        Err(ScriptError::MemoryLimitExceeded { .. })
    ));
    arena.reset();
    assert_eq!(arena.used_bytes(), 0);
    assert_eq!(arena.allocated_chunks(), 1);
    let second = arena.alloc_str(&max).expect("reuse after reset");
    assert_eq!(arena.get_str(str_handle(second)), Some(max.as_str()));
}

#[test]
fn arena_memory_limit_exhaustion_is_clean_and_isolated() {
    // Single-chunk cap (64 KiB) kept identical under Miri so the suite is fast.
    let mut arena = ScriptArena::new(1).expect("arena");
    assert_eq!(arena.limit_bytes(), SCRIPT_ARENA_CHUNK_BYTES);

    // 1. String allocation beyond the 64 KiB chunk cap.
    let max_string = "s".repeat(SCRIPT_ARENA_MAX_STRING_BYTES);
    let full = arena.alloc_str(&max_string).expect("fill chunk");
    assert_eq!(arena.used_bytes(), SCRIPT_ARENA_CHUNK_BYTES);
    let err = arena.alloc_str("x").expect_err("cap exhausted");
    assert_eq!(
        err,
        ScriptError::MemoryLimitExceeded {
            requested: 6,
            limit: SCRIPT_ARENA_CHUNK_BYTES,
            used: SCRIPT_ARENA_CHUNK_BYTES,
        }
    );
    let envelope = err.to_envelope();
    assert_eq!(envelope.status, 400);
    assert_eq!(envelope.error.error_type, "script_exception");
    let json = envelope.to_json_string().expect("envelope json");
    assert!(json.contains("\"type\":\"script_exception\""));
    assert!(json.contains("memory limit exceeded"));
    // Existing chunk data stays intact after failed allocation.
    assert_eq!(arena.get_str(str_handle(full)), Some(max_string.as_str()));
    assert_eq!(arena.allocated_chunks(), 1);

    // 2. List header allocation and list_push grow beyond the cap.
    let mut arena = ScriptArena::new(1).expect("arena");
    let list_value = arena.alloc_list().expect("list");
    let list = list_handle(list_value);
    let filler_len = SCRIPT_ARENA_CHUNK_BYTES - 12 - 5;
    let filler = "f".repeat(filler_len);
    let filler_value = arena.alloc_str(&filler).expect("filler");
    assert_eq!(arena.used_bytes(), SCRIPT_ARENA_CHUNK_BYTES);
    let err = arena
        .list_push(list, DefValue::from_i32(1))
        .expect_err("list segment cannot grow");
    assert!(matches!(
        err,
        ScriptError::MemoryLimitExceeded { requested: 136, .. }
    ));
    assert_eq!(list_value.as_chunk_ref(), Some(list));
    assert_eq!(arena.list_len(list), Some(0));
    assert_eq!(arena.list_get(list, 0), None);
    assert_eq!(arena.allocated_chunks(), 1);
    assert_eq!(arena.used_bytes(), SCRIPT_ARENA_CHUNK_BYTES);
    assert_eq!(
        arena.get_str(str_handle(filler_value)),
        Some(filler.as_str())
    );

    // 2b. List grows partially then fails mid-chain without corrupting entries.
    let mut arena = ScriptArena::new(1).expect("arena");
    let list_value = arena.alloc_list().expect("list");
    let list = list_handle(list_value);
    // Header (12) + filler leaves 500 bytes: segments cap 8 (136) + cap 16 (264)
    // fit (total 24 entries), cap 32 (520) exceeds the remaining budget.
    let filler_len = SCRIPT_ARENA_CHUNK_BYTES - 12 - 5 - 500;
    let filler = "g".repeat(filler_len);
    let filler_value = arena.alloc_str(&filler).expect("filler");
    assert_eq!(arena.used_bytes(), SCRIPT_ARENA_CHUNK_BYTES - 500);
    for index in 0..24_i64 {
        arena
            .list_push(list, DefValue::from_i64(index))
            .expect("entries before cap");
    }
    assert_eq!(arena.list_len(list), Some(24));
    let used_before = arena.used_bytes();
    let err = arena
        .list_push(list, DefValue::from_i64(24))
        .expect_err("grow exceeds cap");
    assert!(matches!(
        err,
        ScriptError::MemoryLimitExceeded {
            requested: 520,
            limit,
            ..
        } if limit == SCRIPT_ARENA_CHUNK_BYTES
    ));
    assert_eq!(arena.list_len(list), Some(24));
    assert_eq!(arena.list_get(list, 24), None);
    assert_eq!(arena.list_get(list, 23), Some(DefValue::from_i64(23)));
    assert_eq!(arena.used_bytes(), used_before);
    assert_eq!(arena.allocated_chunks(), 1);
    assert_eq!(
        arena.get_str(str_handle(filler_value)),
        Some(filler.as_str())
    );

    // 3. Map insert cannot allocate its first segment past the cap.
    let mut arena = ScriptArena::new(1).expect("arena");
    let map_value = arena.alloc_map().expect("map");
    let map = map_handle(map_value);
    let map_filler_len = SCRIPT_ARENA_CHUNK_BYTES - 12 - 5;
    let map_filler = "h".repeat(map_filler_len);
    let filler_value = arena.alloc_str(&map_filler).expect("map filler");
    assert_eq!(arena.used_bytes(), SCRIPT_ARENA_CHUNK_BYTES);
    let err = arena
        .map_insert(map, DefValue::from_i64(1), DefValue::from_i64(2))
        .expect_err("map segment cannot grow");
    assert_eq!(
        err,
        ScriptError::MemoryLimitExceeded {
            requested: 8 + 8 * 32,
            limit: SCRIPT_ARENA_CHUNK_BYTES,
            used: SCRIPT_ARENA_CHUNK_BYTES,
        }
    );
    assert_eq!(arena.map_len(map), Some(0));
    assert_eq!(arena.map_get(map, &DefValue::from_i64(1)), None);
    assert_eq!(arena.map_entries(map), Some(Vec::new()));
    assert_eq!(
        arena.get_str(str_handle(filler_value)),
        Some(map_filler.as_str())
    );

    // 4. Sibling threads with independent arenas are unaffected.
    let sibling = std::thread::spawn(|| {
        let mut arena = ScriptArena::new(2).expect("sibling arena");
        let list_value = arena.alloc_list().expect("sibling list");
        let list = list_handle(list_value);
        for index in 0..128_i64 {
            arena
                .list_push(list, DefValue::from_i64(index))
                .expect("sibling push");
        }
        let map_value = arena.alloc_map().expect("sibling map");
        let map = map_handle(map_value);
        let key = arena.alloc_str("sibling-key").expect("sibling key");
        assert_eq!(arena.map_insert(map, key, list_value), Ok(true));
        assert_eq!(arena.list_len(list), Some(128));
        assert_eq!(arena.map_get(map, &key), Some(list_value));
        arena.used_bytes()
    });
    assert!(sibling.join().expect("sibling thread panicked") > 0);

    // 5. Invalid arena chunk caps are rejected cleanly (no panic).
    assert_eq!(
        ScriptArena::new(0).expect_err("zero cap"),
        ScriptError::IllegalArgument
    );
    assert_eq!(
        ScriptArena::new(SCRIPT_ARENA_MAX_CHUNKS + 1).expect_err("over max chunks"),
        ScriptError::IllegalArgument
    );
}

#[cfg(not(miri))]
#[test]
fn arena_full_sixteen_mib_cap_exhaustion() {
    let mut arena = ScriptArena::with_default_limits();
    assert_eq!(arena.max_chunks(), 256);
    assert_eq!(arena.limit_bytes(), 16 * 1024 * 1024);
    assert_eq!(arena.allocated_chunks(), 0);

    let max_string = "q".repeat(SCRIPT_ARENA_MAX_STRING_BYTES);
    let mut last = DefValue::null();
    for _ in 0..SCRIPT_ARENA_MAX_CHUNKS {
        last = arena.alloc_str(&max_string).expect("fill 64 KiB chunk");
    }
    assert_eq!(arena.used_bytes(), 16 * 1024 * 1024);
    assert_eq!(arena.allocated_chunks(), SCRIPT_ARENA_MAX_CHUNKS);
    assert_eq!(arena.allocated_bytes(), 16 * 1024 * 1024);
    assert_eq!(arena.get_str(str_handle(last)), Some(max_string.as_str()));

    let err = arena.alloc_str("overflow").expect_err("16 MiB cap");
    assert_eq!(
        err,
        ScriptError::MemoryLimitExceeded {
            requested: 5 + "overflow".len(),
            limit: 16 * 1024 * 1024,
            used: 16 * 1024 * 1024,
        }
    );
    let envelope = err.to_envelope();
    assert_eq!(envelope.status, 400);
    assert_eq!(envelope.error.error_type, "script_exception");
    let json = envelope.to_json_string().expect("json");
    assert!(json.contains("script_exception"));
    assert!(json.contains("16777216"));

    // Also prove list segment growth enforces the same 16 MiB ceiling.
    let mut arena = ScriptArena::with_default_limits();
    for _ in 0..(SCRIPT_ARENA_MAX_CHUNKS - 1) {
        arena.alloc_str(&max_string).expect("fill chunks 0..254");
    }
    assert_eq!(arena.allocated_chunks(), 255);
    let list_value = arena.alloc_list().expect("list in chunk 255");
    let list = list_handle(list_value);
    // Growth sequence 8+16+...+2048 = 4088 slots fits in chunk 255; the next
    // 4095-slot segment (65528 bytes) would need a 257th chunk.
    let mut pushed = 0_u32;
    let err = loop {
        match arena.list_push(list, DefValue::from_i64(i64::from(pushed))) {
            Ok(()) => pushed += 1,
            Err(err) => break err,
        }
    };
    assert_eq!(pushed, 4088);
    assert_eq!(arena.list_len(list), Some(4088));
    assert!(matches!(
        err,
        ScriptError::MemoryLimitExceeded {
            requested: 65_528,
            limit,
            ..
        } if limit == 16 * 1024 * 1024
    ));
    assert_eq!(arena.allocated_chunks(), 256);
    assert!(arena.used_bytes() < arena.limit_bytes());
    assert_eq!(arena.list_get(list, 4087), Some(DefValue::from_i64(4087)));
    assert_eq!(arena.list_get(list, 4088), None);
}

#[test]
fn vm_ctx_helper_vtable_round_trip() {
    assert_eq!(SCRIPT_OK, 0);
    assert_eq!(DEFAULT_MAX_CALL_DEPTH, 128);

    let vtable = ScriptHelperVtable::default_vtable();
    let mut arena = ScriptArena::with_default_limits();
    let mut ctx = ScriptVmCtx::new(&mut arena, &vtable, 10_000);

    // Null context pointer is rejected without UB.
    assert_eq!(
        (vtable.alloc_list)(std::ptr::null_mut()),
        ScriptError::NullPointer.error_code()
    );
    assert_eq!(
        (vtable.check_fuel)(std::ptr::null_mut()),
        ScriptError::NullPointer.error_code()
    );

    // Allocate strings (ASCII, empty with null ptr, UTF-8) through extern "C".
    let hello = "hello painless";
    assert_eq!(
        (vtable.alloc_str)(&mut ctx, hello.as_ptr(), hello.len()),
        SCRIPT_OK
    );
    let hello_val = ctx.ret_val();
    let hello_handle = str_handle(hello_val);
    assert_eq!(hello_val.payload, hello_handle.encode());

    assert_eq!((vtable.alloc_str)(&mut ctx, std::ptr::null(), 0), SCRIPT_OK);
    let empty_val = ctx.ret_val();
    assert_eq!(empty_val.tag(), ValueTag::Str);
    assert_ne!(empty_val, hello_val);

    let turkish = "ğüşİ";
    assert_eq!(
        (vtable.alloc_str)(&mut ctx, turkish.as_ptr(), turkish.len()),
        SCRIPT_OK
    );
    let turkish_val = ctx.ret_val();

    // Null/invalid string inputs latch errors.
    assert_eq!(
        (vtable.alloc_str)(&mut ctx, std::ptr::null(), 4),
        ScriptError::NullPointer.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::NullPointer));
    let invalid_utf8 = [0xFF_u8, 0xFE];
    assert_eq!(
        (vtable.alloc_str)(&mut ctx, invalid_utf8.as_ptr(), invalid_utf8.len()),
        ScriptError::TypeError.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::TypeError));

    // Lists: alloc, push, len, get, bounds, and null/type checks.
    assert_eq!((vtable.alloc_list)(&mut ctx), SCRIPT_OK);
    let list_val = ctx.ret_val();
    let list = list_handle(list_val);
    assert_eq!(
        (vtable.list_len)(&mut ctx, list_val.tag, list_val.payload),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val().as_i32(), Some(0));

    let snowflake = DefValue::from_i64(0x0123_4567_89AB_CDEF);
    let (st, sp) = snowflake.parts();
    assert_eq!(
        (vtable.list_push)(&mut ctx, list_val.tag, list_val.payload, st, sp),
        SCRIPT_OK
    );
    assert_eq!(
        (vtable.list_push)(
            &mut ctx,
            list_val.tag,
            list_val.payload,
            hello_val.tag,
            hello_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(
        (vtable.list_push)(
            &mut ctx,
            list_val.tag,
            list_val.payload,
            turkish_val.tag,
            turkish_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(
        (vtable.list_push)(
            &mut ctx,
            list_val.tag,
            list_val.payload,
            empty_val.tag,
            empty_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(
        (vtable.list_len)(&mut ctx, list_val.tag, list_val.payload),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val().as_i32(), Some(4));
    assert_eq!(
        (vtable.list_get)(&mut ctx, list_val.tag, list_val.payload, 0),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val(), snowflake);
    assert_eq!(
        (vtable.list_get)(&mut ctx, list_val.tag, list_val.payload, 1),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val(), hello_val);
    assert_eq!(
        (vtable.list_get)(&mut ctx, list_val.tag, list_val.payload, 2),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val(), turkish_val);
    assert_eq!(
        (vtable.list_get)(&mut ctx, list_val.tag, list_val.payload, 3),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val(), empty_val);
    assert_eq!(
        (vtable.list_get)(&mut ctx, list_val.tag, list_val.payload, 99),
        ScriptError::IndexOutOfBounds.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::IndexOutOfBounds));
    assert_eq!(
        (vtable.list_push)(&mut ctx, ValueTag::Null as u64, 0, st, sp),
        ScriptError::NullPointer.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::NullPointer));
    assert_eq!(
        (vtable.list_push)(&mut ctx, ValueTag::I64 as u64, 9, st, sp),
        ScriptError::TypeError.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::TypeError));
    assert_eq!(
        (vtable.list_get)(&mut ctx, list_val.tag, list_val.payload ^ (1 << 24), 0),
        ScriptError::IllegalState.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::IllegalState));

    // Maps: structural string keys allocated separately, update vs insert.
    assert_eq!((vtable.alloc_map)(&mut ctx), SCRIPT_OK);
    let map_val = ctx.ret_val();
    let map = map_handle(map_val);
    assert_eq!(
        (vtable.list_get)(&mut ctx, map_val.tag, map_val.payload, 0),
        ScriptError::TypeError.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::TypeError));

    let key_one = DefValue::from_i64(7);
    let key_two = DefValue::from_i64(8);
    let (k1t, k1p) = key_one.parts();
    let (k2t, k2p) = key_two.parts();
    assert_eq!(
        (vtable.map_insert)(
            &mut ctx,
            map_val.tag,
            map_val.payload,
            k1t,
            k1p,
            hello_val.tag,
            hello_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val().as_bool(), Some(true));
    assert_eq!(
        (vtable.map_insert)(
            &mut ctx,
            map_val.tag,
            map_val.payload,
            k2t,
            k2p,
            turkish_val.tag,
            turkish_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val().as_bool(), Some(true));
    assert_eq!(
        (vtable.map_insert)(
            &mut ctx,
            map_val.tag,
            map_val.payload,
            k1t,
            k1p,
            empty_val.tag,
            empty_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val().as_bool(), Some(false));
    assert_eq!(
        (vtable.map_get)(&mut ctx, map_val.tag, map_val.payload, k1t, k1p),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val(), empty_val);
    assert_eq!(
        (vtable.map_get)(&mut ctx, map_val.tag, map_val.payload, k2t, k2p),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val(), turkish_val);
    assert_eq!(
        (vtable.map_get)(
            &mut ctx,
            map_val.tag,
            map_val.payload,
            ValueTag::I64 as u64,
            999
        ),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val(), DefValue::null());
    assert_eq!(
        (vtable.map_get)(&mut ctx, ValueTag::Null as u64, 0, k1t, k1p),
        ScriptError::NullPointer.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::NullPointer));

    // Structural equality helper across separately allocated lists.
    assert_eq!((vtable.alloc_list)(&mut ctx), SCRIPT_OK);
    let list_b_val = ctx.ret_val();
    assert_eq!(
        (vtable.list_push)(&mut ctx, list_b_val.tag, list_b_val.payload, st, sp),
        SCRIPT_OK
    );
    assert_eq!(
        (vtable.list_push)(
            &mut ctx,
            list_b_val.tag,
            list_b_val.payload,
            hello_val.tag,
            hello_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(
        (vtable.list_push)(
            &mut ctx,
            list_b_val.tag,
            list_b_val.payload,
            turkish_val.tag,
            turkish_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(
        (vtable.list_push)(
            &mut ctx,
            list_b_val.tag,
            list_b_val.payload,
            empty_val.tag,
            empty_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(
        (vtable.structural_eq)(
            &mut ctx,
            list_val.tag,
            list_val.payload,
            list_b_val.tag,
            list_b_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val().as_bool(), Some(true));
    let one = DefValue::from_i64(1);
    assert_eq!(
        (vtable.list_push)(
            &mut ctx,
            list_b_val.tag,
            list_b_val.payload,
            one.tag,
            one.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(
        (vtable.structural_eq)(
            &mut ctx,
            list_val.tag,
            list_val.payload,
            list_b_val.tag,
            list_b_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val().as_bool(), Some(false));

    // Fuel exhaustion through the trampoline.
    ctx.fuel = 0;
    assert_eq!(
        (vtable.check_fuel)(&mut ctx),
        ScriptError::FuelExhausted.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::FuelExhausted));
    ctx.fuel = 1;
    assert_eq!((vtable.check_fuel)(&mut ctx), SCRIPT_OK);
    assert_eq!(ctx.fuel, 0);
    assert_eq!(
        (vtable.check_fuel)(&mut ctx),
        ScriptError::FuelExhausted.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::FuelExhausted));

    // Call depth guard through enter_call/exit_call trampolines.
    ctx.max_call_depth = 2;
    ctx.call_depth = 0;
    assert_eq!((vtable.enter_call)(&mut ctx), SCRIPT_OK);
    assert_eq!((vtable.enter_call)(&mut ctx), SCRIPT_OK);
    assert_eq!(ctx.call_depth, 2);
    assert_eq!(
        (vtable.enter_call)(&mut ctx),
        ScriptError::CallDepthExceeded.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::CallDepthExceeded));
    assert_eq!((vtable.exit_call)(&mut ctx), SCRIPT_OK);
    assert_eq!(ctx.call_depth, 1);
    assert_eq!((vtable.exit_call)(&mut ctx), SCRIPT_OK);
    assert_eq!(ctx.call_depth, 0);
    assert_eq!((vtable.exit_call)(&mut ctx), SCRIPT_OK);
    assert_eq!(ctx.call_depth, 0);
    assert_eq!(ctx.ret_val(), DefValue::from_bool(false));

    // Error latch blocks further helpers until cleared via take_error.
    ctx.max_call_depth = 1;
    assert_eq!((vtable.enter_call)(&mut ctx), SCRIPT_OK);
    assert_eq!(
        (vtable.enter_call)(&mut ctx),
        ScriptError::CallDepthExceeded.error_code()
    );
    assert_eq!(
        (vtable.alloc_list)(&mut ctx),
        ScriptError::CallDepthExceeded.error_code()
    );
    assert_eq!(ctx.take_error(), Some(ScriptError::CallDepthExceeded));
    assert_eq!((vtable.alloc_list)(&mut ctx), SCRIPT_OK);

    drop(ctx);

    // Arena contents recorded through helpers remain valid and queryable.
    assert_eq!(arena.get_str(hello_handle), Some(hello));
    assert_eq!(arena.get_str(str_handle(empty_val)), Some(""));
    assert_eq!(arena.get_str(str_handle(turkish_val)), Some(turkish));
    assert_eq!(arena.list_len(list), Some(4));
    assert_eq!(arena.list_get(list, 0), Some(snowflake));
    assert_eq!(arena.map_len(map), Some(2));
    assert_eq!(arena.map_get(map, &key_one), Some(empty_val));
    assert_eq!(arena.map_get(map, &key_two), Some(turkish_val));
    assert!(arena.used_bytes() > 0);
}

#[test]
fn vm_ctx_helper_memory_limit_propagates_through_abi() {
    let vtable = ScriptHelperVtable::default_vtable();
    let mut arena = ScriptArena::new(1).expect("arena");
    let mut ctx = ScriptVmCtx::new(&mut arena, &vtable, 16);

    assert_eq!((vtable.alloc_list)(&mut ctx), SCRIPT_OK);
    let list_val = ctx.ret_val();
    let list = list_handle(list_val);

    // Fill the remaining single chunk with a string allocated through the ABI.
    let filler_len = SCRIPT_ARENA_CHUNK_BYTES - 12 - 5;
    let filler = "M".repeat(filler_len);
    assert_eq!(
        (vtable.alloc_str)(&mut ctx, filler.as_ptr(), filler.len()),
        SCRIPT_OK
    );
    let filler_val = ctx.ret_val();
    let filler_handle = str_handle(filler_val);

    let value = DefValue::from_i64(99);
    let status = (vtable.list_push)(
        &mut ctx,
        list_val.tag,
        list_val.payload,
        value.tag,
        value.payload,
    );
    let expected = ScriptError::MemoryLimitExceeded {
        requested: 136,
        limit: SCRIPT_ARENA_CHUNK_BYTES,
        used: SCRIPT_ARENA_CHUNK_BYTES,
    };
    assert_eq!(status, expected.error_code());
    assert_eq!(ctx.take_error(), Some(expected.clone()));
    let envelope = expected.to_envelope();
    assert_eq!(envelope.status, 400);
    assert_eq!(envelope.error.error_type, "script_exception");
    let json = envelope.to_json_string().expect("json");
    assert!(json.contains("script_exception"));
    assert!(json.contains("65536"));

    // State is intact after the failed helper call and helpers still run.
    assert_eq!(
        (vtable.list_len)(&mut ctx, list_val.tag, list_val.payload),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val().as_i32(), Some(0));
    assert_eq!(
        (vtable.structural_eq)(
            &mut ctx,
            filler_val.tag,
            filler_val.payload,
            filler_val.tag,
            filler_val.payload
        ),
        SCRIPT_OK
    );
    assert_eq!(ctx.ret_val().as_bool(), Some(true));

    drop(ctx);
    assert_eq!(arena.list_len(list), Some(0));
    assert_eq!(arena.get_str(filler_handle), Some(filler.as_str()));
    assert_eq!(arena.used_bytes(), SCRIPT_ARENA_CHUNK_BYTES);
}

#[test]
fn script_error_display_and_envelopes_cover_all_variants() {
    let variants = vec![
        ScriptError::MemoryLimitExceeded {
            requested: 16,
            limit: 64,
            used: 64,
        },
        ScriptError::FuelExhausted,
        ScriptError::CallDepthExceeded,
        ScriptError::NullPointer,
        ScriptError::DivisionByZero,
        ScriptError::IndexOutOfBounds,
        ScriptError::TypeError,
        ScriptError::IllegalArgument,
        ScriptError::IllegalState,
        ScriptError::StringTooLong,
        ScriptError::UserThrown,
        ScriptError::from(quorix_painless::CompileError::new(
            2,
            5,
            11,
            "bad token",
            "??",
        )),
    ];
    for err in &variants {
        assert!(!err.to_string().is_empty());
        assert!(err.error_code() != 0);
        let envelope = err.to_envelope();
        assert_eq!(envelope.status, 400);
        assert_eq!(envelope.error.error_type, "script_exception");
        let json = envelope.to_json_string().expect("serialize envelope");
        assert!(json.contains("script_exception"));
        assert!(!envelope.error.reason.is_empty());
    }
    let compile_only = &variants[11];
    assert!(std::error::Error::source(compile_only).is_some());
    assert!(std::error::Error::source(&ScriptError::FuelExhausted).is_none());
}
