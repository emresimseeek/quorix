//! Integration tests Dynamic Mapping:
//! - Zero-DOM streaming `sonic-rs` SAX inference (`text` + `.keyword`, `long`, `double`, `boolean`,
//!   ISO-8601 `date`, `object`, arrays, `null`, empty arrays, duplicate keys last-key-wins)
//! - `dynamic: "strict"` (top-level & nested object overrides) -> `400 strict_dynamic_mapping_exception`
//! - `dynamic: false` & `enabled: false` objects preserving `_source`
//! - Explicit `PUT /{index}` / `PUT /{index}/_mapping` validation & `render_mapping_json`
//! - `ignore_above: 256` UTF-8 byte boundary
//! - Type coercion, `ignore_malformed`, `numeric_detection`, `date_detection: false`
//! - `_bulk` batch atomic partial-apply via `LocalWalMetadataStore`
//! - Full E2E: untyped JSON -> `MappingEngine` -> `LocalWalMetadataStore` -> `DwptPool` -> `.qseg`
//! - Nesting depth limit (`128` accepted, `129` rejected), invalid UTF-8, trailing bytes
//!
//! Strictly 100% safe Rust (`#![deny(unsafe_code)]`) and 100% Miri-safe (`SimClock`/`SimRng`/in-memory).

#![deny(unsafe_code)]

use std::borrow::Cow;
use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use quorix_common::{
    ClusterStateDelta, FieldType, IndexMapping, IndexSettings, IndexUuid, LocalWalMetadataStore,
    MappingRejectionReason, MetadataStore, OpenSearchErrorEnvelope, PrimaryTerm, QuorixClock,
    QuorixError, ShardId, SimClock, SimRng,
};
use quorix_index::{
    BulkDocOutcome, ConcurrencyCheck, DEFAULT_KEYWORD_IGNORE_ABOVE, DocOpType, DocumentId,
    DwptDocument, DwptFlushSink, DwptPool, DwptPoolConfig, FieldIdRegistry, MAX_JSON_DEPTH,
    MappedValue, MappingEngine, QsegFlushSink, QsegReader, StoredFieldsSectionReader,
    commit_dynamic_mapping, is_default_dynamic_date, parse_create_index_mapping,
    parse_mapping_body, parse_put_mapping_delta, prepare_and_commit_bulk_batch,
    render_index_mapping_response, render_mapping_json,
};
use quorix_storage::SOURCE_CODEC_RAW_UTF8;

struct ThreadWaker {
    thread: thread::Thread,
}

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.thread.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.thread.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker {
        thread: thread::current(),
    }));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = Box::pin(future);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

fn create_store_with_index(
    index_uuid: IndexUuid,
    name: &str,
    mapping: IndexMapping,
) -> LocalWalMetadataStore {
    let store = LocalWalMetadataStore::in_memory(IndexUuid::from_bytes([1u8; 16]), "test-cluster");
    block_on(store.apply_delta(ClusterStateDelta::CreateIndex {
        uuid: index_uuid,
        name: name.to_owned(),
        settings: IndexSettings::new(1, 0),
        mapping,
        shards: Vec::new(),
        primary_terms: Vec::new(),
    }))
    .expect("create index");
    store
}

fn mapping_of(store: &LocalWalMetadataStore, index_uuid: IndexUuid) -> IndexMapping {
    store
        .current_state()
        .index_by_uuid(&index_uuid)
        .expect("index exists")
        .mapping
        .clone()
}

#[test]
fn mapping_dynamic_inference_commits_canonical_types_and_steady_state_skips_delta() {
    let idx = IndexUuid::from_bytes([0x10; 16]);
    let store = create_store_with_index(idx, "events", IndexMapping::default());
    let engine = MappingEngine::new();

    let raw = br#"{
        "title": "Hello Quorix",
        "title": "Final Title",
        "count": 42,
        "big_u64": 18446744073709551615,
        "ratio": 3.5,
        "active": true,
        "created_at": "2024-02-29T12:30:45.125Z",
        "legacy_date": "1970/01/01 00:00:05",
        "empty_field": null,
        "empty_arr": [],
        "null_arr": [null, null],
        "tags": ["rust", "search"],
        "nested_arr": [[1, 2], [3]],
        "user": {
            "name": "Alice",
            "age": 31
        },
        "items": [
            {"sku": "A1", "qty": 2},
            {"sku": "B2", "qty": 5}
        ]
    }"#;

    let initial = mapping_of(&store, idx);
    let prep = engine
        .prepare_document("events", &initial, 0, raw)
        .expect("prepare untyped doc");

    let delta = prep
        .discovered_delta
        .clone()
        .expect("first doc must discover dynamic mapping");
    let outcome =
        block_on(commit_dynamic_mapping(&store, idx, vec![delta])).expect("commit dynamic mapping");
    assert!(outcome.rejected_groups.is_empty());
    assert_eq!(outcome.mapping_version, Some(2));

    let committed = mapping_of(&store, idx);
    assert_eq!(
        committed.get_field("title").map(|f| f.field_type),
        Some(FieldType::Text)
    );
    assert_eq!(
        committed
            .get_field_path("title.keyword")
            .map(|f| (f.field_type, f.ignore_above)),
        Some((FieldType::Keyword, Some(DEFAULT_KEYWORD_IGNORE_ABOVE)))
    );
    assert_eq!(
        committed.get_field("count").map(|f| f.field_type),
        Some(FieldType::Long)
    );
    assert_eq!(
        committed.get_field("big_u64").map(|f| f.field_type),
        Some(FieldType::Float)
    );
    assert_eq!(
        committed.get_field("ratio").map(|f| f.field_type),
        Some(FieldType::Float)
    );
    assert_eq!(
        committed.get_field("active").map(|f| f.field_type),
        Some(FieldType::Boolean)
    );
    assert_eq!(
        committed.get_field("created_at").map(|f| f.field_type),
        Some(FieldType::Date)
    );
    assert_eq!(
        committed.get_field("legacy_date").map(|f| f.field_type),
        Some(FieldType::Date)
    );
    assert!(committed.get_field("empty_field").is_none());
    assert!(committed.get_field("empty_arr").is_none());
    assert!(committed.get_field("null_arr").is_none());
    assert!(committed.get_field("tags").expect("tags").multi_valued);
    assert!(
        committed
            .get_field_path("tags.keyword")
            .expect("tags.keyword")
            .multi_valued
    );
    assert!(
        committed
            .get_field("nested_arr")
            .expect("nested_arr")
            .multi_valued
    );
    assert_eq!(
        committed.get_field("user").map(|f| f.field_type),
        Some(FieldType::Object)
    );
    assert_eq!(
        committed.get_field_path("user.name").map(|f| f.field_type),
        Some(FieldType::Text)
    );
    assert_eq!(
        committed
            .get_field_path("user.name.keyword")
            .and_then(|f| f.ignore_above),
        Some(256)
    );
    assert_eq!(
        committed.get_field_path("user.age").map(|f| f.field_type),
        Some(FieldType::Long)
    );
    assert!(
        committed
            .get_field_path("items.sku")
            .expect("items.sku")
            .multi_valued
    );
    assert!(
        committed
            .get_field_path("items.qty")
            .expect("items.qty")
            .multi_valued
    );

    // Last-key-wins on duplicate `"title"`.
    let title_vals: Vec<_> = prep
        .fields
        .iter()
        .filter(|f| f.field_name == "title")
        .collect();
    assert_eq!(title_vals.len(), 1);
    assert_eq!(
        title_vals[0].value,
        MappedValue::Text(Cow::Borrowed("Final Title"))
    );

    let created_val = prep
        .fields
        .iter()
        .find(|f| f.field_name == "created_at")
        .expect("created_at");
    assert_eq!(
        created_val.value,
        MappedValue::DateEpochMillis(
            is_default_dynamic_date("2024-02-29T12:30:45.125Z").expect("valid date")
        )
    );

    // Second matching document emits zero new mapping deltas.
    let second = engine
        .prepare_document("events", &committed, 1, raw)
        .expect("steady state doc");
    assert!(second.discovered_delta.is_none());
}

#[test]
fn mapping_strict_dynamic_top_level_and_nested_overrides() {
    let engine = MappingEngine::new();

    // 1) Top-level strict with nested dynamic:true child override.
    let strict_root = parse_mapping_body(
        "orders",
        br#"{
            "dynamic": "strict",
            "properties": {
                "id": {"type": "long"},
                "meta": {
                    "type": "object",
                    "dynamic": true,
                    "properties": {
                        "source": {"type": "keyword"}
                    }
                }
            }
        }"#,
    )
    .expect("strict mapping");

    let err = engine
        .prepare_document(
            "orders",
            &strict_root,
            0,
            br#"{"id":1,"unexpected":"boom"}"#,
        )
        .expect_err("strict root must reject unknown field");
    assert_eq!(err.status_code(), 400);
    assert_eq!(err.error_type(), "strict_dynamic_mapping_exception");
    let env_json = err
        .to_envelope()
        .to_json_string()
        .expect("serialize envelope");
    assert_eq!(
        env_json,
        r#"{"error":{"root_cause":[{"type":"strict_dynamic_mapping_exception","reason":"mapping set to strict, dynamic introduction of [unexpected] within [_doc] is not allowed","index":"orders"}],"type":"strict_dynamic_mapping_exception","reason":"mapping set to strict, dynamic introduction of [unexpected] within [_doc] is not allowed","index":"orders"},"status":400}"#
    );
    let rt: OpenSearchErrorEnvelope = serde_json::from_str(&env_json).expect("round-trip");
    assert_eq!(rt.status, 400);

    // Nested `dynamic: true` allows new keys under `meta` while root stays strict.
    let ok_nested = engine
        .prepare_document(
            "orders",
            &strict_root,
            0,
            br#"{"id":1,"meta":{"source":"web","extra":99}}"#,
        )
        .expect("dynamic:true child overrides strict root");
    assert!(ok_nested.discovered_delta.is_some());

    // Null and empty array do not trigger strict dynamic mapping.
    let ok_null = engine
        .prepare_document(
            "orders",
            &strict_root,
            0,
            br#"{"id":1,"ghost":null,"empty":[]}"#,
        )
        .expect("null and empty array skipped under strict");
    assert!(ok_null.discovered_delta.is_none());

    // 2) Root dynamic:true with nested `dynamic: "strict"` child object.
    let nested_strict = parse_mapping_body(
        "orders",
        br#"{
            "dynamic": true,
            "properties": {
                "profile": {
                    "type": "object",
                    "dynamic": "strict",
                    "properties": {
                        "name": {"type": "keyword"}
                    }
                }
            }
        }"#,
    )
    .expect("nested strict");

    let err = engine
        .prepare_document(
            "orders",
            &nested_strict,
            0,
            br#"{"ok_top":true,"profile":{"name":"Ada","secret":123}}"#,
        )
        .expect_err("nested strict rejects unknown child");
    assert_eq!(err.status_code(), 400);
    assert_eq!(err.error_type(), "strict_dynamic_mapping_exception");
    assert!(
        err.to_string()
            .contains("dynamic introduction of [secret] within [profile] is not allowed")
    );
}

#[test]
fn mapping_dynamic_false_and_enabled_false_skip_indexing() {
    let engine = MappingEngine::new();
    let mapping = parse_mapping_body(
        "logs",
        br#"{
            "dynamic": false,
            "properties": {
                "service": {"type": "keyword"},
                "raw_payload": {"type": "object", "enabled": false}
            }
        }"#,
    )
    .expect("dynamic:false mapping");

    let raw = br#"{
        "service": "api",
        "ignored_field": "drop me",
        "ignored_obj": {"a": 1},
        "raw_payload": {"deep": {"x": [1, 2, 3]}, "bad_mixed": true}
    }"#;
    let prep = engine
        .prepare_document("logs", &mapping, 0, raw)
        .expect("dynamic:false succeeds");
    assert!(prep.discovered_delta.is_none());
    assert_eq!(prep.fields.len(), 1);
    assert_eq!(prep.fields[0].field_name, "service");
    assert_eq!(
        prep.fields[0].value,
        MappedValue::Keyword(Cow::Borrowed("api"))
    );

    // Ensure `_source` bytes remain untouched when persisted via DWPT.
    let sink = Arc::new(QsegFlushSink::in_memory());
    let pool = DwptPool::with_clock_and_rng(
        DwptPoolConfig::new("logs", ShardId::new(0), 128 * 1024),
        Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
        Arc::new(SimClock::new(1_700_000_000_000)) as Arc<dyn QuorixClock>,
        Box::new(SimRng::from_seed(1)),
        Box::new(SimRng::from_seed(2)),
    )
    .expect("pool");
    let mut reg = FieldIdRegistry::from_mapping(&mapping);
    let dwpt_fields = prep.to_dwpt_fields(&mut reg);
    pool.index_document(&DwptDocument {
        id: DocumentId::user_provided("d1").expect("id"),
        op_type: DocOpType::Index,
        concurrency: ConcurrencyCheck::None,
        primary_term: PrimaryTerm::INITIAL,
        fields: &dwpt_fields,
        raw_source: raw,
    })
    .expect("index");
    let flushed = pool.refresh().expect("refresh");
    assert_eq!(flushed.len(), 1);
    let slice = sink.flushed_slice(flushed[0].segment_ulid).expect("slice");
    let reader = QsegReader::open_slice(slice).expect("open qseg");
    let stored = StoredFieldsSectionReader::from_qseg(&reader).expect("stored");
    assert_eq!(
        stored.source_record(0),
        Some((SOURCE_CODEC_RAW_UTF8, raw.as_slice()))
    );
}

#[test]
fn mapping_explicit_schema_validation_and_rendering_round_trip() {
    let create_body = br#"{
        "settings": {"number_of_shards": 1},
        "mappings": {
            "properties": {
                "title": {
                    "type": "text",
                    "analyzer": "english",
                    "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}
                },
                "count": {"type": "long"},
                "code": {"type": "keyword"},
                "flag": {"type": "boolean"},
                "meta": {"type": "object", "enabled": true}
            }
        }
    }"#;
    let existing = parse_create_index_mapping("catalog", create_body).expect("create mapping");
    let rendered = render_mapping_json(&existing).expect("render");
    assert_eq!(
        parse_mapping_body("catalog", rendered.as_bytes()).expect("reparse"),
        existing
    );
    let full = render_index_mapping_response("catalog", &existing).expect("full render");
    assert!(full.contains(r#""catalog":{"mappings":"#));

    let uuid = IndexUuid::from_bytes([0x22; 16]);
    let additive = parse_put_mapping_delta(
        "catalog",
        uuid,
        &existing,
        br#"{"properties":{"title":{"type":"text","fields":{"sort":{"type":"keyword"}}},"price":{"type":"double"}}}"#,
    )
    .expect("additive update");
    assert_eq!(additive.groups.len(), 1);

    for bad in [
        r#"{"properties":{"meta":{"type":"object","enabled":false}}}"#,
        r#"{"properties":{"x":{"type":"nonexistent"}}}"#,
        r#"{"properties":{"x":{"type":"text","unknown_param":1}}}"#,
    ] {
        let err = parse_put_mapping_delta("catalog", uuid, &existing, bad.as_bytes())
            .expect_err(&format!("expected 400 mapper_parsing_exception for {bad}"));
        assert_eq!(err.status_code(), 400);
        assert_eq!(err.error_type(), "mapper_parsing_exception");
    }
    for conflict in [
        r#"{"properties":{"title":{"type":"text","analyzer":"whitespace"}}}"#,
        r#"{"properties":{"count":{"type":"long","doc_values":false}}}"#,
        r#"{"properties":{"count":{"type":"long","index":false}}}"#,
        r#"{"properties":{"count":{"type":"text"}}}"#,
        r#"{"properties":{"code":{"type":"long"}}}"#,
    ] {
        let err = parse_put_mapping_delta("catalog", uuid, &existing, conflict.as_bytes())
            .expect_err(&format!(
                "expected 400 illegal_argument_exception for {conflict}"
            ));
        assert_eq!(err.status_code(), 400);
        assert_eq!(err.error_type(), "illegal_argument_exception");
    }
}

#[test]
fn mapping_ignore_above_256_utf16_code_unit_boundary() {
    let engine = MappingEngine::new();
    let mapping = IndexMapping::default();

    let ascii_256 = "a".repeat(256);
    let ascii_257 = "a".repeat(257);
    let utf16_256_bmp = "é".repeat(256); // 256 UTF-16 code units, 512 UTF-8 bytes
    let utf16_257_bmp = "é".repeat(257); // 257 UTF-16 code units, 514 UTF-8 bytes
    let utf16_256_surrogate = "😀".repeat(128); // 128 surrogate pairs = 256 UTF-16 code units
    let utf16_258_surrogate = "😀".repeat(129); // 129 surrogate pairs = 258 UTF-16 code units

    for (val, expect_keyword) in [
        (ascii_256.as_str(), true),
        (ascii_257.as_str(), false),
        (utf16_256_bmp.as_str(), true),
        (utf16_257_bmp.as_str(), false),
        (utf16_256_surrogate.as_str(), true),
        (utf16_258_surrogate.as_str(), false),
    ] {
        let json = format!(r#"{{"title":"{val}"}}"#);
        let prep = engine
            .prepare_document("docs", &mapping, 0, json.as_bytes())
            .expect("prepare ignore_above doc");
        // `.keyword` sub-field mapping is always discovered even when value exceeds ignore_above.
        let delta = prep.discovered_delta.expect("delta");
        assert_eq!(
            delta.fields[0]
                .sub_fields
                .get("keyword")
                .and_then(|f| f.ignore_above),
            Some(256)
        );
        assert!(prep.fields.iter().any(|f| f.field_name == "title"));
        assert_eq!(
            prep.fields.iter().any(|f| f.field_name == "title.keyword"),
            expect_keyword,
            "utf16_len={}",
            val.encode_utf16().count()
        );
    }
}

#[test]
fn mapping_coercion_ignore_malformed_and_detection_flags() {
    let engine = MappingEngine::new();
    let mapping = parse_mapping_body(
        "metrics",
        br#"{
            "date_detection": false,
            "numeric_detection": true,
            "properties": {
                "count": {"type": "long"},
                "strict_count": {"type": "long", "coerce": false},
                "lenient_count": {"type": "long", "ignore_malformed": true},
                "small_int": {"type": "integer"},
                "ratio": {"type": "double"},
                "flag": {"type": "boolean"},
                "ts": {"type": "date"},
                "obj": {"type": "object", "properties": {"k": {"type": "keyword"}}}
            }
        }"#,
    )
    .expect("mapping");

    let ok = engine
        .prepare_document(
            "metrics",
            &mapping,
            0,
            br#"{
                "count": "42",
                "strict_count": 7,
                "lenient_count": "not-a-number",
                "small_int": 12,
                "ratio": "1.25",
                "flag": "true",
                "ts": 1700000000000,
                "date_as_text": "2024-01-01",
                "num_as_long": "99",
                "num_as_double": "3.25"
            }"#,
        )
        .expect("coerced valid doc");

    let find = |name: &str| {
        ok.fields
            .iter()
            .find(|f| f.field_name == name)
            .map(|f| &f.value)
    };
    assert_eq!(find("count"), Some(&MappedValue::Long(42)));
    assert_eq!(find("strict_count"), Some(&MappedValue::Long(7)));
    assert_eq!(find("lenient_count"), None);
    assert_eq!(find("ratio"), Some(&MappedValue::Double(1.25)));
    assert_eq!(find("flag"), Some(&MappedValue::Boolean(true)));
    assert_eq!(
        find("ts"),
        Some(&MappedValue::DateEpochMillis(1_700_000_000_000))
    );
    assert_eq!(
        find("date_as_text"),
        Some(&MappedValue::Text(Cow::Borrowed("2024-01-01")))
    );
    assert_eq!(find("num_as_long"), Some(&MappedValue::Long(99)));
    assert_eq!(find("num_as_double"), Some(&MappedValue::Double(3.25)));

    for bad in [
        r#"{"strict_count":"42"}"#,
        r#"{"count":"not-a-number"}"#,
        r#"{"small_int":9999999999}"#,
        r#"{"ratio":"NaN"}"#,
        r#"{"ratio":"Infinity"}"#,
        r#"{"count":{"nested":1}}"#,
        r#"{"obj":"leaf_instead_of_object"}"#,
        r#"{"lenient_count":{"nested":1}}"#,
    ] {
        let err = engine
            .prepare_document("metrics", &mapping, 0, bad.as_bytes())
            .expect_err(&format!("expected mapper_parsing_exception for {bad}"));
        assert_eq!(err.status_code(), 400);
        assert_eq!(err.error_type(), "mapper_parsing_exception");
    }
}

#[test]
fn mapping_bulk_batch_atomic_partial_apply_blocks_ghost_fields() {
    let idx = IndexUuid::from_bytes([0x33; 16]);
    let existing = parse_mapping_body(
        "telemetry",
        br#"{"properties":{"host":{"type":"keyword"}}}"#,
    )
    .expect("existing");
    let store = create_store_with_index(idx, "telemetry", existing);
    let engine = MappingEngine::new();

    let raw_docs: [&[u8]; 3] = [
        br#"{"host":"a","metric":10,"service":"edge"}"#,
        br#"{"host":"b","metric":"oops","ghost_field":true}"#,
        br#"{"host":"c","ok":true}"#,
    ];

    let batch = block_on(prepare_and_commit_bulk_batch(
        &engine, &store, idx, &raw_docs,
    ))
    .expect("bulk batch");

    let commit = batch.commit_outcome.expect("one PutMappingDelta committed");
    assert_eq!(commit.state_version, 2);
    assert_eq!(commit.mapping_version, Some(2));
    assert_eq!(commit.rejected_groups.len(), 1);
    assert_eq!(commit.rejected_groups[0].doc_group_id, 1);
    assert!(matches!(
        &commit.rejected_groups[0].reason,
        MappingRejectionReason::FieldTypeConflict { field, existing: FieldType::Long, incoming: FieldType::Text }
            if field == "metric"
    ));

    assert!(matches!(batch.docs[0], BulkDocOutcome::Ready(_)));
    assert!(matches!(
        &batch.docs[1],
        BulkDocOutcome::Rejected(QuorixError::MapperParsing { index: Some(name), .. }) if name == "telemetry"
    ));
    assert!(matches!(batch.docs[2], BulkDocOutcome::Ready(_)));

    assert_eq!(
        batch
            .updated_mapping
            .get_field("metric")
            .map(|f| f.field_type),
        Some(FieldType::Long)
    );
    assert!(batch.updated_mapping.get_field("service").is_some());
    assert!(batch.updated_mapping.get_field("ok").is_some());
    assert!(batch.updated_mapping.get_field("ghost_field").is_none());
}

#[test]
fn mapping_end_to_end_dwpt_flush_qseg_field_infos() {
    let idx = IndexUuid::from_bytes([0x44; 16]);
    let store = create_store_with_index(idx, "products", IndexMapping::default());
    let engine = MappingEngine::new();

    let raw_doc = br#"{
        "title": "Rust Search Engine",
        "count": 100,
        "price": 19.99,
        "active": true,
        "created_at": "2024-06-15T08:00:00Z",
        "tags": ["rust", "search"],
        "user": {"name": "Bob", "age": 29}
    }"#;

    let prep = engine
        .prepare_document("products", &mapping_of(&store, idx), 0, raw_doc)
        .expect("prepare");
    let group = prep.discovered_delta.clone().expect("delta");
    let out = block_on(commit_dynamic_mapping(&store, idx, vec![group])).expect("commit");
    assert!(out.rejected_groups.is_empty());

    let committed = mapping_of(&store, idx);
    let mut reg = FieldIdRegistry::from_mapping(&committed);
    let dwpt_fields = prep.to_dwpt_fields(&mut reg);

    let sink = Arc::new(QsegFlushSink::in_memory());
    let pool = DwptPool::with_clock_and_rng(
        DwptPoolConfig::new("products", ShardId::new(0), 256 * 1024)
            .with_schema_version(committed.version as u32),
        Arc::clone(&sink) as Arc<dyn DwptFlushSink>,
        Arc::new(SimClock::new(1_700_000_000_000)) as Arc<dyn QuorixClock>,
        Box::new(SimRng::from_seed(7)),
        Box::new(SimRng::from_seed(8)),
    )
    .expect("pool");

    pool.index_document(&DwptDocument {
        id: DocumentId::user_provided("prod-1").expect("id"),
        op_type: DocOpType::Index,
        concurrency: ConcurrencyCheck::None,
        primary_term: PrimaryTerm::INITIAL,
        fields: &dwpt_fields,
        raw_source: raw_doc,
    })
    .expect("index into dwpt");

    let flushed = pool.refresh().expect("refresh");
    assert_eq!(flushed.len(), 1);
    let slice = sink.flushed_slice(flushed[0].segment_ulid).expect("slice");
    let reader = QsegReader::open_slice(slice).expect("open qseg");
    reader.verify_full_file_xxh3_128().expect("xxh3_128");

    let infos = reader
        .read_field_infos()
        .expect("read field infos")
        .expect("FIELD_INFOS section");
    assert_eq!(infos.schema_version, 2);

    for (name, expected_type) in [
        ("title", "text"),
        ("title.keyword", "keyword"),
        ("count", "long"),
        ("price", "double"),
        ("active", "boolean"),
        ("created_at", "date"),
        ("tags", "text"),
        ("tags.keyword", "keyword"),
        ("user.name", "text"),
        ("user.name.keyword", "keyword"),
        ("user.age", "long"),
    ] {
        let info = infos
            .field_by_name(name)
            .unwrap_or_else(|| panic!("missing FIELD_INFOS entry for {name}"));
        assert_eq!(info.field_type, expected_type, "field={name}");
    }
    assert!(infos.field_by_name("tags").expect("tags").multi_valued);
    assert!(
        infos
            .field_by_name("tags.keyword")
            .expect("tags.keyword")
            .multi_valued
    );

    let stored = StoredFieldsSectionReader::from_qseg(&reader).expect("stored");
    assert_eq!(
        stored.source_record(0),
        Some((SOURCE_CODEC_RAW_UTF8, raw_doc.as_slice()))
    );
}

#[test]
fn mapping_sax_enforces_depth_limit_utf8_and_trailing_bytes() {
    let engine = MappingEngine::new();
    let mapping = IndexMapping::default();

    let make_nested = |depth: usize| {
        let mut s = String::new();
        for _ in 0..depth {
            s.push_str(r#"{"a":"#);
        }
        s.push('1');
        for _ in 0..depth {
            s.push('}');
        }
        s
    };

    let exact = make_nested(MAX_JSON_DEPTH);
    assert!(
        engine
            .prepare_document("deep", &mapping, 0, exact.as_bytes())
            .is_ok()
    );

    let too_deep = make_nested(MAX_JSON_DEPTH + 1);
    let err = engine
        .prepare_document("deep", &mapping, 0, too_deep.as_bytes())
        .expect_err("depth 129 rejected");
    assert_eq!(err.status_code(), 400);
    assert_eq!(err.error_type(), "parsing_exception");

    for bad in [
        b"{\"a\":\"\xff\"}".as_slice(),
        br#"{"a":1} trailing"#.as_slice(),
        br#"[1,2,3]"#.as_slice(),
        b"   ".as_slice(),
    ] {
        let err = engine
            .prepare_document("deep", &mapping, 0, bad)
            .expect_err("invalid JSON rejected");
        assert_eq!(err.status_code(), 400);
        assert_eq!(err.error_type(), "parsing_exception");
    }
}
