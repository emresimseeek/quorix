//! Integration tests for custom DataFusion PPL `ExecutionPlan` operators
//! (`grok`, `rex`, `eval`, `fillnull`, `spath`, `mvexpand`, `top`, `dedup`,
//! `eventstats`, `streamstats`, `join`, `append`, `lookup`) and
//! `CircuitBreakerRegistry` `429` OOM protection over real `.qseg` segments.

use std::collections::BTreeSet;
use std::sync::Arc;

use datafusion::arrow::array::{Array, DictionaryArray, Float64Array, Int64Array, StringArray};
use datafusion::arrow::datatypes::{DataType, UInt32Type};
use datafusion::arrow::record_batch::RecordBatch;
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, FieldId, FlsPolicy, QuorixError, SecurityContext,
    SegmentUlid,
};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};
use quorix_sql_ppl::PplExecutor;

fn ulid_from_seed(seed: u128) -> SegmentUlid {
    SegmentUlid::from_bytes(seed.to_be_bytes())
}

fn generous_breaker() -> Arc<CircuitBreakerRegistry> {
    Arc::new(CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: 64 * 1024 * 1024,
            request: 32 * 1024 * 1024,
            in_flight_requests: 32 * 1024 * 1024,
            fielddata: 32 * 1024 * 1024,
            knn: 32 * 1024 * 1024,
            script: 32 * 1024 * 1024,
        },
        0,
    ))
}

fn tight_breaker(limit_bytes: u64) -> Arc<CircuitBreakerRegistry> {
    Arc::new(CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: limit_bytes,
            request: limit_bytes,
            in_flight_requests: limit_bytes,
            fielddata: limit_bytes,
            knn: limit_bytes,
            script: limit_bytes,
        },
        0,
    ))
}

fn field_entry(field_id: u32, name: &str, field_type: &str, multi_valued: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued,
        indexed: false,
        doc_values: true,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

fn finish_dv_segment(
    seed: u128,
    doc_count: u32,
    field_infos: FieldInfosProto,
    dv_writer: DocValuesSectionWriter,
) -> Arc<dyn SegmentReader> {
    let mut qseg = QsegWriter::new(ulid_from_seed(seed), doc_count).expect("QsegWriter::new");
    qseg.add_field_infos(&field_infos).expect("add_field_infos");
    let (dv_bytes, _) = dv_writer.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn get_str_col(batch: &RecordBatch, name: &str) -> Vec<Option<String>> {
    let col = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column '{name}' in {:?}", batch.schema()));
    match col.data_type() {
        DataType::Utf8 => {
            let arr = col.as_any().downcast_ref::<StringArray>().expect("utf8");
            (0..arr.len())
                .map(|i| (!arr.is_null(i)).then(|| arr.value(i).to_owned()))
                .collect()
        }
        DataType::Dictionary(_, _) => {
            let dict = col
                .as_any()
                .downcast_ref::<DictionaryArray<UInt32Type>>()
                .expect("dict");
            let vals = dict
                .values()
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("dict values");
            (0..dict.len())
                .map(|i| {
                    (!dict.is_null(i)).then(|| vals.value(dict.keys().value(i) as usize).to_owned())
                })
                .collect()
        }
        other => panic!("unexpected type {other:?} for column '{name}'"),
    }
}

fn get_i64_col(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
    let col = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column '{name}'"));
    let arr = col.as_any().downcast_ref::<Int64Array>().expect("i64");
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
        .collect()
}

fn get_f64_col(batch: &RecordBatch, name: &str) -> Vec<Option<f64>> {
    let col = batch
        .column_by_name(name)
        .unwrap_or_else(|| panic!("missing column '{name}'"));
    let arr = col.as_any().downcast_ref::<Float64Array>().expect("f64");
    (0..arr.len())
        .map(|i| (!arr.is_null(i)).then(|| arr.value(i)))
        .collect()
}

fn build_observability_logs() -> Arc<dyn SegmentReader> {
    let messages = vec![
        Some("10.0.1.10 ERROR 503 upstream failed secret-1234"),
        Some("10.0.1.11 ERROR 500 panic secret-5678"),
        Some("10.0.1.12 WARN 429 rate limited secret-99"),
        Some("10.0.1.13 INFO 200 ok"),
    ];
    let envs = vec![Some("prod"), None, Some("staging"), None];
    let payloads = vec![
        Some(r#"{"user":{"role":"admin"},"code":1}"#),
        Some(r#"{"user":{"role":"viewer"},"code":2}"#),
        Some(r#"{"user":{"role":"editor"},"code":3}"#),
        Some(r#"{"user":{"role":"guest"},"code":4}"#),
    ];
    let tags = vec![
        vec!["prod", "edge", "critical"],
        vec!["api"],
        vec!["retry", "slow"],
        vec!["ok", "cached", "fast"],
    ];
    let hosts = vec![Some("web-1"), Some("web-1"), Some("web-2"), Some("web-1")];
    let statuses = vec![Some(503_i64), Some(503_i64), Some(429_i64), Some(200_i64)];
    let services = vec![Some("auth"), Some("auth"), Some("pay"), Some("pay")];
    let latencies = vec![
        Some(10.0_f64),
        Some(30.0_f64),
        Some(100.0_f64),
        Some(200.0_f64),
    ];
    let bytes = vec![Some(100_i64), Some(250_i64), Some(400_i64), Some(600_i64)];

    let infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "message", "keyword", false),
            field_entry(2, "env", "keyword", false),
            field_entry(3, "payload", "keyword", false),
            field_entry(4, "tags", "keyword", true),
            field_entry(5, "host", "keyword", false),
            field_entry(6, "status", "long", false),
            field_entry(7, "service", "keyword", false),
            field_entry(8, "latency", "double", false),
            field_entry(9, "bytes", "long", false),
        ],
    };

    let mut dv = DocValuesSectionWriter::new(4).expect("dv");
    dv.add_sorted_keyword_column(FieldId::new(1), &messages)
        .unwrap();
    dv.add_sorted_keyword_column(FieldId::new(2), &envs)
        .unwrap();
    dv.add_sorted_keyword_column(FieldId::new(3), &payloads)
        .unwrap();
    dv.add_sorted_keyword_multi_column(FieldId::new(4), &tags)
        .unwrap();
    dv.add_sorted_keyword_column(FieldId::new(5), &hosts)
        .unwrap();
    dv.add_i64_column(FieldId::new(6), &statuses).unwrap();
    dv.add_sorted_keyword_column(FieldId::new(7), &services)
        .unwrap();
    dv.add_f64_column(FieldId::new(8), &latencies).unwrap();
    dv.add_i64_column(FieldId::new(9), &bytes).unwrap();
    let mut sf = quorix_index::StoredFieldsWriter::new(quorix_index::StoredFieldsConfig::default())
        .expect("sf writer");
    for doc_tags in &tags {
        let src = serde_json::json!({ "tags": doc_tags }).to_string();
        sf.append_raw_utf8(src.as_bytes()).expect("append source");
    }
    let mut qseg = QsegWriter::new(ulid_from_seed(140_001), 4).expect("QsegWriter::new");
    qseg.add_field_infos(&infos).expect("add_field_infos");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    qseg.add_section(SectionKind::StoredFields, sf.finish().expect("sf finish"))
        .expect("add sf");
    let (qbytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(qbytes).expect("open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn build_services_lookup() -> Arc<dyn SegmentReader> {
    let services = vec![Some("auth"), Some("pay"), Some("search")];
    let owners = vec![Some("team-sec"), Some("team-fin"), Some("team-core")];
    let tiers = vec![Some(1_i64), Some(1_i64), Some(2_i64)];

    let infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "service", "keyword", false),
            field_entry(2, "owner", "keyword", false),
            field_entry(3, "tier", "long", false),
        ],
    };
    let mut dv = DocValuesSectionWriter::new(3).expect("dv");
    dv.add_sorted_keyword_column(FieldId::new(1), &services)
        .unwrap();
    dv.add_sorted_keyword_column(FieldId::new(2), &owners)
        .unwrap();
    dv.add_i64_column(FieldId::new(3), &tiers).unwrap();
    finish_dv_segment(140_002, 3, infos, dv)
}

fn build_extra_logs() -> Arc<dyn SegmentReader> {
    let services = vec![Some("search")];
    let hosts = vec![Some("srch-1")];
    let statuses = vec![Some(200_i64)];
    let infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "service", "keyword", false),
            field_entry(2, "host", "keyword", false),
            field_entry(3, "status", "long", false),
        ],
    };
    let mut dv = DocValuesSectionWriter::new(1).expect("dv");
    dv.add_sorted_keyword_column(FieldId::new(1), &services)
        .unwrap();
    dv.add_sorted_keyword_column(FieldId::new(2), &hosts)
        .unwrap();
    dv.add_i64_column(FieldId::new(3), &statuses).unwrap();
    finish_dv_segment(140_003, 1, infos, dv)
}

fn build_large_cardinality_segment(doc_count: usize) -> Arc<dyn SegmentReader> {
    let owned_keys: Vec<String> = (0..doc_count)
        .map(|i| format!("host-{i:05}-region-us-east-1-pod-abcdefghijklmnopqrstuvwxyz"))
        .collect();
    let keys: Vec<Option<&str>> = owned_keys.iter().map(|s| Some(s.as_str())).collect();
    let bytes: Vec<Option<i64>> = (0..doc_count).map(|i| Some(i as i64 * 10)).collect();

    let infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "host", "keyword", false),
            field_entry(2, "bytes", "long", false),
        ],
    };
    let mut dv = DocValuesSectionWriter::new(doc_count as u32).expect("dv");
    dv.add_sorted_keyword_column(FieldId::new(1), &keys)
        .unwrap();
    dv.add_i64_column(FieldId::new(2), &bytes).unwrap();
    finish_dv_segment(140_099, doc_count as u32, infos, dv)
}

#[tokio::test]
async fn multi_stage_observability_pipeline() {
    let sec = SecurityContext::unrestricted();
    let mut exec = PplExecutor::new(generous_breaker());
    exec.register_index(
        "logs",
        vec![build_observability_logs()],
        sec.clone(),
        BTreeSet::new(),
    );

    // First verify extracted columns, redacted detail, filled env, and computed is_err.
    let detail_ppl = "source=logs | grok message '%{IP:client_ip} %{LOGLEVEL:level} %{INT:status} %{GREEDYDATA:detail}' | rex field=detail mode=sed 's/secret-[0-9]+/REDACTED/g' | fillnull with 'unknown' in env | eval is_err = if(status >= 500, 1, 0)";
    let detail_batches = exec.execute(detail_ppl, &sec).await.expect("detail pipe");
    assert_eq!(detail_batches.len(), 1);
    let b = &detail_batches[0];
    assert_eq!(b.num_rows(), 4);
    assert_eq!(
        get_str_col(b, "client_ip"),
        vec![
            Some("10.0.1.10".to_owned()),
            Some("10.0.1.11".to_owned()),
            Some("10.0.1.12".to_owned()),
            Some("10.0.1.13".to_owned()),
        ]
    );
    assert_eq!(
        get_str_col(b, "level"),
        vec![
            Some("ERROR".to_owned()),
            Some("ERROR".to_owned()),
            Some("WARN".to_owned()),
            Some("INFO".to_owned()),
        ]
    );
    assert_eq!(
        get_str_col(b, "detail"),
        vec![
            Some("upstream failed REDACTED".to_owned()),
            Some("panic REDACTED".to_owned()),
            Some("rate limited REDACTED".to_owned()),
            Some("ok".to_owned()),
        ]
    );
    assert_eq!(
        get_str_col(b, "env"),
        vec![
            Some("prod".to_owned()),
            Some("unknown".to_owned()),
            Some("staging".to_owned()),
            Some("unknown".to_owned()),
        ]
    );
    assert_eq!(
        get_i64_col(b, "is_err"),
        vec![Some(1), Some(1), Some(0), Some(0)]
    );

    // Now execute the full pipe ending with `top 2 level`.
    let full_ppl = format!("{detail_ppl} | top 2 level");
    let top_batches = exec.execute(&full_ppl, &sec).await.expect("full pipe");
    assert_eq!(top_batches.len(), 1);
    let tb = &top_batches[0];
    assert_eq!(tb.num_rows(), 2);
    assert_eq!(get_str_col(tb, "level")[0], Some("ERROR".to_owned()));
    assert_eq!(get_i64_col(tb, "count")[0], Some(2));
    assert_eq!(get_i64_col(tb, "count")[1], Some(1));
    assert!(tb.column_by_name("percent").is_none());
}

#[tokio::test]
async fn spath_and_mvexpand_limit() {
    let sec = SecurityContext::unrestricted();
    let mut exec = PplExecutor::new(generous_breaker());
    let mut mv = BTreeSet::new();
    mv.insert("tags".to_owned());
    exec.register_index("logs", vec![build_observability_logs()], sec.clone(), mv);

    let ppl =
        "source=logs | spath input=payload path=user.role output=role | mvexpand tags limit=2";
    let batches = exec.execute(ppl, &sec).await.expect("spath + mvexpand");
    assert_eq!(batches.len(), 1);
    let b = &batches[0];
    // Doc0: 3 tags -> limit 2; Doc1: 1 tag -> 1; Doc2: 2 tags -> 2; Doc3: 3 tags -> limit 2 => 7 rows.
    assert_eq!(b.num_rows(), 7);
    assert_eq!(
        get_str_col(b, "role"),
        vec![
            Some("admin".to_owned()),
            Some("admin".to_owned()),
            Some("viewer".to_owned()),
            Some("editor".to_owned()),
            Some("editor".to_owned()),
            Some("guest".to_owned()),
            Some("guest".to_owned()),
        ]
    );
    assert_eq!(
        get_str_col(b, "tags"),
        vec![
            Some("prod".to_owned()),
            Some("edge".to_owned()),
            Some("api".to_owned()),
            Some("retry".to_owned()),
            Some("slow".to_owned()),
            Some("ok".to_owned()),
            Some("cached".to_owned()),
        ]
    );
}

#[tokio::test]
async fn stateful_dedup_eventstats_and_streamstats() {
    let sec = SecurityContext::unrestricted();
    let mut exec = PplExecutor::new(generous_breaker());
    exec.register_index(
        "logs",
        vec![build_observability_logs()],
        sec.clone(),
        BTreeSet::new(),
    );

    // 1. dedup 1 host -> web-1 (first) and web-2 (2 rows).
    let d1 = exec
        .execute("source=logs | dedup 1 host", &sec)
        .await
        .expect("dedup 1 host");
    assert_eq!(d1[0].num_rows(), 2);
    assert_eq!(
        get_str_col(&d1[0], "host"),
        vec![Some("web-1".to_owned()), Some("web-2".to_owned())]
    );

    // 2. dedup consecutive=true status -> [503, 503, 429, 200] becomes [503, 429, 200].
    let d2 = exec
        .execute("source=logs | dedup consecutive=true status", &sec)
        .await
        .expect("dedup consecutive");
    assert_eq!(d2[0].num_rows(), 3);
    assert_eq!(
        get_i64_col(&d2[0], "status"),
        vec![Some(503), Some(429), Some(200)]
    );

    // 3. eventstats avg(latency) as grp_avg by service -> preserves all 4 rows!
    let es = exec
        .execute(
            "source=logs | eventstats avg(latency) as grp_avg by service",
            &sec,
        )
        .await
        .expect("eventstats");
    assert_eq!(es[0].num_rows(), 4);
    assert_eq!(
        get_f64_col(&es[0], "grp_avg"),
        vec![Some(20.0), Some(20.0), Some(150.0), Some(150.0)]
    );

    // 4. streamstats window=2 sum(bytes) as win_bytes by service
    let ss = exec
        .execute(
            "source=logs | streamstats window=2 sum(bytes) as win_bytes by service",
            &sec,
        )
        .await
        .expect("streamstats");
    assert_eq!(ss[0].num_rows(), 4);
    assert_eq!(
        get_i64_col(&ss[0], "win_bytes"),
        vec![Some(100), Some(350), Some(400), Some(1000)]
    );
}

#[tokio::test]
async fn join_append_and_lookup() {
    let sec = SecurityContext::unrestricted();
    let mut exec = PplExecutor::new(generous_breaker());
    exec.register_index(
        "logs",
        vec![build_observability_logs()],
        sec.clone(),
        BTreeSet::new(),
    );
    exec.register_index(
        "services",
        vec![build_services_lookup()],
        sec.clone(),
        BTreeSet::new(),
    );
    exec.register_index(
        "extra_logs",
        vec![build_extra_logs()],
        sec.clone(),
        BTreeSet::new(),
    );

    // 1. lookup enrichment
    let lk = exec
        .execute(
            "source=logs | lookup services service replace owner, tier",
            &sec,
        )
        .await
        .expect("lookup");
    assert_eq!(lk[0].num_rows(), 4);
    assert_eq!(
        get_str_col(&lk[0], "owner"),
        vec![
            Some("team-sec".to_owned()),
            Some("team-sec".to_owned()),
            Some("team-fin".to_owned()),
            Some("team-fin".to_owned()),
        ]
    );
    assert_eq!(
        get_i64_col(&lk[0], "tier"),
        vec![Some(1), Some(1), Some(1), Some(1)]
    );

    // 2. join type=left
    let j = exec
        .execute("source=logs | join type=left services", &sec)
        .await
        .expect("join left");
    assert_eq!(j[0].num_rows(), 4);
    assert!(j[0].column_by_name("owner").is_some());
    assert!(j[0].column_by_name("tier").is_some());

    // 3. append [ source=extra_logs ]
    let ap = exec
        .execute("source=logs | append [ source=extra_logs ]", &sec)
        .await
        .expect("append");
    assert_eq!(ap[0].num_rows(), 5);
    assert_eq!(
        get_str_col(&ap[0], "service"),
        vec![
            Some("auth".to_owned()),
            Some("auth".to_owned()),
            Some("pay".to_owned()),
            Some("pay".to_owned()),
            Some("search".to_owned()),
        ]
    );
}

#[tokio::test]
async fn circuit_breaker_trips_429_for_dedup_join_and_streamstats() {
    let sec = SecurityContext::unrestricted();
    let mut exec = PplExecutor::new(tight_breaker(4096));
    exec.register_index(
        "big_a",
        vec![build_large_cardinality_segment(200)],
        sec.clone(),
        BTreeSet::new(),
    );
    exec.register_index(
        "big_b",
        vec![build_large_cardinality_segment(200)],
        sec.clone(),
        BTreeSet::new(),
    );

    let dedup_err = exec
        .execute("source=big_a | dedup 1 host", &sec)
        .await
        .expect_err("dedup must trip 429");
    assert!(
        matches!(dedup_err, QuorixError::CircuitBreaking { .. }),
        "expected CircuitBreaking, got {dedup_err:?}"
    );
    assert_eq!(dedup_err.status_code(), 429);

    let join_err = exec
        .execute("source=big_a | join type=inner big_b", &sec)
        .await
        .expect_err("join must trip 429");
    assert!(
        matches!(join_err, QuorixError::CircuitBreaking { .. }),
        "expected CircuitBreaking, got {join_err:?}"
    );
    assert_eq!(join_err.status_code(), 429);

    let stream_err = exec
        .execute(
            "source=big_a | streamstats window=10 sum(bytes) as win_bytes by host",
            &sec,
        )
        .await
        .expect_err("streamstats must trip 429");
    assert!(
        matches!(stream_err, QuorixError::CircuitBreaking { .. }),
        "expected CircuitBreaking, got {stream_err:?}"
    );
    assert_eq!(stream_err.status_code(), 429);
}

#[tokio::test]
async fn unmapped_fields_rejected_by_ppl_operators() {
    let sec = SecurityContext::unrestricted();
    let mut exec = PplExecutor::new(generous_breaker());
    exec.register_index(
        "logs",
        vec![build_observability_logs()],
        sec.clone(),
        BTreeSet::new(),
    );

    for query in [
        "source=logs | dedup ssn | fields host",
        "source=logs | stats count() by ssn",
        "source=logs | fields ssn",
        "source=logs | fields host, ssn",
        "source=logs | top 2 ssn",
        "source=logs | rare 2 ssn",
        "source=logs | top 2 host by ssn",
        "source=logs | rare 2 host by ssn",
    ] {
        let err = exec
            .execute(query, &sec)
            .await
            .expect_err(&format!("expected field-not-found error for `{query}`"));
        assert_eq!(err.status_code(), 400, "query `{query}`: {err:?}");
        assert!(
            err.to_string().contains("Field [ssn] not found."),
            "query `{query}`: {err:?}"
        );
    }

    let col_names = |batches: &[RecordBatch]| -> Vec<String> {
        batches[0]
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    };

    // Wildcard projection expands against the visible schema fields in OpenSearch's column order
    // (the `java.util.HashMap` bucket order of the mapping, not alphabetical).
    let all = exec
        .execute("source=logs | fields *", &sec)
        .await
        .expect("fields * should be accepted");
    assert_eq!(all.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);
    assert_eq!(
        col_names(&all),
        vec![
            "payload", "bytes", "service", "latency", "host", "env", "message", "status", "tags",
        ]
    );

    let prefix = exec
        .execute("source=logs | fields s*", &sec)
        .await
        .expect("fields s* should expand prefix wildcard");
    assert_eq!(col_names(&prefix), vec!["service", "status"]);

    let suffix = exec
        .execute("source=logs | fields *e", &sec)
        .await
        .expect("fields *e should expand suffix wildcard");
    assert_eq!(col_names(&suffix), vec!["service", "message"]);

    let contains = exec
        .execute("source=logs | fields *t*", &sec)
        .await
        .expect("fields *t* should expand infix wildcard");
    assert_eq!(
        col_names(&contains),
        vec!["bytes", "latency", "host", "status", "tags"]
    );

    let mixed = exec
        .execute("source=logs | fields s*, host", &sec)
        .await
        .expect("fields s*, host should combine wildcard and explicit field");
    assert_eq!(col_names(&mixed), vec!["service", "status", "host"]);

    let deduped = exec
        .execute("source=logs | fields s*, status", &sec)
        .await
        .expect("fields s*, status should deduplicate overlapping selections");
    assert_eq!(col_names(&deduped), vec!["service", "status"]);

    let deduped_star = exec
        .execute("source=logs | fields *, host", &sec)
        .await
        .expect("fields *, host should deduplicate overlapping selections");
    assert_eq!(
        col_names(&deduped_star),
        vec![
            "payload", "bytes", "service", "latency", "host", "env", "message", "status", "tags",
        ]
    );

    let excluded = exec
        .execute("source=logs | fields - s*", &sec)
        .await
        .expect("fields - s* should exclude matching fields");
    assert_eq!(
        col_names(&excluded),
        vec![
            "payload", "bytes", "latency", "host", "env", "message", "tags"
        ]
    );

    for query in ["source=logs | fields zzz*", "source=logs | fields - zzz*"] {
        let err = exec
            .execute(query, &sec)
            .await
            .expect_err(&format!("expected unmatched wildcard error for `{query}`"));
        assert_eq!(err.status_code(), 400, "query `{query}`: {err:?}");
        assert!(
            err.to_string()
                .contains("wildcard pattern [zzz*] matches no fields"),
            "query `{query}`: {err:?}"
        );
    }

    let exclude_all_err = exec
        .execute("source=logs | fields - *", &sec)
        .await
        .expect_err("fields - * must reject excluding all fields");
    assert_eq!(exclude_all_err.status_code(), 400, "{exclude_all_err:?}");
    assert!(
        exclude_all_err.to_string().contains(
            "Invalid field exclusion: operation would exclude all fields from the result set"
        ),
        "{exclude_all_err:?}"
    );

    let mixed_missing_err = exec
        .execute("source=logs | fields s*, ssn", &sec)
        .await
        .expect_err("fields s*, ssn must reject unmapped non-wildcard field");
    assert_eq!(
        mixed_missing_err.status_code(),
        400,
        "{mixed_missing_err:?}"
    );
    assert!(
        mixed_missing_err
            .to_string()
            .contains("Field [ssn] not found."),
        "{mixed_missing_err:?}"
    );

    // Wildcard expansion only sees FLS-visible fields.
    let fls_sec = SecurityContext::unrestricted().with_fls(FlsPolicy::Include(vec![
        "host".to_owned(),
        "bytes".to_owned(),
    ]));
    let fls_all = exec
        .execute("source=logs | fields *", &fls_sec)
        .await
        .expect("FLS-filtered fields * should succeed");
    assert_eq!(col_names(&fls_all), vec!["bytes", "host"]);

    let fls_hidden_err = exec
        .execute("source=logs | fields s*", &fls_sec)
        .await
        .expect_err("wildcard matching only FLS-hidden fields must fail");
    assert_eq!(fls_hidden_err.status_code(), 400, "{fls_hidden_err:?}");
    assert!(
        fls_hidden_err
            .to_string()
            .contains("wildcard pattern [s*] matches no fields"),
        "{fls_hidden_err:?}"
    );
}
