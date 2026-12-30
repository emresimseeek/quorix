//! End-to-end DataFusion `QuorixScanExec` integration tests over real `.qseg` segments.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, DictionaryArray, Float32Array, Float64Array, Int64Array, ListArray, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema, UInt32Type};
use datafusion::catalog::TableProvider;
use datafusion::common::stats::Precision;
use datafusion::logical_expr::{TableProviderFilterPushDown, col, lit};
use datafusion::physical_plan::ExecutionPlan;
use quorix_common::{DlsFilter, FieldId, FixedBitset, FlsPolicy, SecurityContext, SegmentUlid};
use quorix_index::{
    DlsBitsetProvider, DocValuesSectionWriter, FieldBm25Stats, FieldInfoEntry, FieldInfosProto,
    NormsWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader, QsegWriter,
    SectionKind, SegmentReader, TermDictSectionWriter, TermMeta,
};
use quorix_query::{MatchQuery, Query};
use quorix_sql_ppl::{
    QuorixSqlExecutor, QuorixTableProvider, SCORE_COLUMN_NAME, keyword_dictionary_type,
    translate_expr_to_query,
};

struct StaticDlsProvider(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDlsProvider {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        if sec.has_dls() {
            Some(Arc::clone(&self.0))
        } else {
            None
        }
    }
}

struct HttpLogDoc {
    status: i64,
    bytes: i64,
    host: &'static str,
    method: &'static str,
    message: &'static str,
    tags: Vec<&'static str>,
    secret_note: &'static str,
    is_public: bool,
}

fn sample_logs() -> Vec<HttpLogDoc> {
    vec![
        HttpLogDoc {
            status: 200,
            bytes: 100,
            host: "web-01",
            method: "GET",
            message: "ok request completed fast",
            tags: vec!["prod", "edge"],
            secret_note: "public-0",
            is_public: true,
        },
        HttpLogDoc {
            status: 200,
            bytes: 300,
            host: "web-02",
            method: "POST",
            message: "gateway timeout error retried",
            tags: vec!["prod", "api", "retry"],
            secret_note: "public-1",
            is_public: true,
        },
        HttpLogDoc {
            status: 500,
            bytes: 500,
            host: "web-01",
            method: "GET",
            message: "critical timeout error upstream",
            tags: vec!["prod", "alert"],
            secret_note: "public-2",
            is_public: true,
        },
        HttpLogDoc {
            status: 200,
            bytes: 9999,
            host: "admin-01",
            method: "DELETE",
            message: "secret admin audit timeout error",
            tags: vec!["internal", "secret"],
            secret_note: "classified-token",
            is_public: false,
        },
    ]
}

fn ulid_from_seed(seed: u128) -> SegmentUlid {
    SegmentUlid::from_bytes(seed.to_be_bytes())
}

fn build_http_logs_segment(docs: &[HttpLogDoc]) -> Arc<dyn SegmentReader> {
    let doc_count = docs.len() as u32;
    let mut qseg = QsegWriter::new(ulid_from_seed(129_001), doc_count).expect("QsegWriter::new");

    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "status".to_owned(),
                field_type: "long".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 2,
                name: "bytes".to_owned(),
                field_type: "long".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 3,
                name: "host".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 4,
                name: "method".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 5,
                name: "message".to_owned(),
                field_type: "text".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: false,
                stored: false,
                norms: true,
                has_positions: false,
                has_offsets: false,
                analyzer: Some("standard".to_owned()),
                similarity: Some("BM25".to_owned()),
            },
            FieldInfoEntry {
                field_id: 6,
                name: "tags".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: true,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
            FieldInfoEntry {
                field_id: 7,
                name: "secret_note".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: false,
                indexed: true,
                doc_values: true,
                stored: false,
                norms: false,
                has_positions: false,
                has_offsets: false,
                analyzer: None,
                similarity: None,
            },
        ],
    };
    qseg.add_field_infos(&field_infos).expect("add_field_infos");

    let mut postings_writer = PostingsSectionWriter::new();
    let mut td_writer = TermDictSectionWriter::new();
    let mut dv_writer = DocValuesSectionWriter::new(doc_count).expect("dv_writer");
    let mut norms_writer = NormsWriter::new(doc_count).expect("norms_writer");

    // Numeric DocValues
    let statuses: Vec<Option<i64>> = docs.iter().map(|d| Some(d.status)).collect();
    let bytes_col: Vec<Option<i64>> = docs.iter().map(|d| Some(d.bytes)).collect();
    dv_writer
        .add_i64_column(FieldId::new(1), &statuses)
        .expect("dv status");
    dv_writer
        .add_i64_column(FieldId::new(2), &bytes_col)
        .expect("dv bytes");

    // Keyword DocValues
    let hosts: Vec<Option<&str>> = docs.iter().map(|d| Some(d.host)).collect();
    let methods: Vec<Option<&str>> = docs.iter().map(|d| Some(d.method)).collect();
    let tags: Vec<Vec<&str>> = docs.iter().map(|d| d.tags.clone()).collect();
    let notes: Vec<Option<&str>> = docs.iter().map(|d| Some(d.secret_note)).collect();
    dv_writer
        .add_sorted_keyword_column(FieldId::new(3), &hosts)
        .expect("dv host");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(4), &methods)
        .expect("dv method");
    dv_writer
        .add_sorted_keyword_multi_column(FieldId::new(6), &tags)
        .expect("dv tags");
    dv_writer
        .add_sorted_keyword_column(FieldId::new(7), &notes)
        .expect("dv secret_note");

    // Inverted index for `message` (field 5) for full-text MATCH pushdown tests.
    let mut msg_terms: BTreeMap<&str, Vec<(u32, u32)>> = BTreeMap::new();
    let mut sum_term_freq = 0_u64;
    let mut field_norms = Vec::with_capacity(docs.len());
    for (doc_id, doc) in docs.iter().enumerate() {
        let mut counts: BTreeMap<&str, u32> = BTreeMap::new();
        let tokens: Vec<&str> = doc.message.split_whitespace().collect();
        field_norms.push(tokens.len() as u32);
        sum_term_freq += tokens.len() as u64;
        for tok in tokens {
            *counts.entry(tok).or_insert(0) += 1;
        }
        for (term, freq) in counts {
            msg_terms
                .entry(term)
                .or_default()
                .push((doc_id as u32, freq));
        }
    }
    let mut msg_entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(msg_terms.len());
    for (term, postings) in &msg_terms {
        let inputs: Vec<PostingInput> = postings
            .iter()
            .map(|&(d, tf)| PostingInput::new(d, tf, 0))
            .collect();
        let p_meta = postings_writer
            .write_term(&inputs, false)
            .expect("write_term message");
        msg_entries.push((term.as_bytes().to_vec(), TermMeta::from(&p_meta)));
    }
    td_writer
        .write_field(
            5,
            u64::from(doc_count),
            msg_entries.iter().map(|(k, m)| (k.as_slice(), *m)),
        )
        .expect("write_field message");
    norms_writer
        .add_field_from_lengths(FieldId::new(5), &field_norms)
        .expect("norms message");

    let msg_stats = FieldBm25Stats {
        field_id: 5,
        doc_count: u64::from(doc_count),
        sum_doc_freq: msg_entries.len() as u64,
        sum_total_term_freq: sum_term_freq,
    };

    let (td_bytes, _) = td_writer.finish().expect("td");
    let postings_bytes = postings_writer.finish();
    let (dv_bytes, _) = dv_writer.finish().expect("doc_values");

    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("add td");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("add postings");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");
    let mut sf = quorix_index::StoredFieldsWriter::new(quorix_index::StoredFieldsConfig::default())
        .expect("sf writer");
    for doc in docs {
        let src = serde_json::json!({ "tags": doc.tags }).to_string();
        sf.append_raw_utf8(src.as_bytes()).expect("append source");
    }
    qseg.add_section(SectionKind::StoredFields, sf.finish().expect("sf finish"))
        .expect("add sf");
    norms_writer.finish_into_qseg(&mut qseg).expect("add norms");
    qseg.set_field_stats(vec![msg_stats]);

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));

    let mut dls_bitset = FixedBitset::new_empty(doc_count);
    for (doc_id, doc) in docs.iter().enumerate() {
        if doc.is_public {
            dls_bitset.set(doc_id as u32);
        }
    }
    let dls_provider =
        Arc::new(StaticDlsProvider(Arc::new(dls_bitset))) as Arc<dyn DlsBitsetProvider>;

    Arc::new(QsegSegmentReader::from_qseg(reader, None, Some(dls_provider)).expect("from_qseg"))
}

fn dict_strings(array: &dyn Array) -> Vec<Option<String>> {
    let dict = array
        .as_any()
        .downcast_ref::<DictionaryArray<UInt32Type>>()
        .expect("expected DictionaryArray<UInt32Type>");
    let values = dict
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("expected Utf8 dictionary values");
    dict.keys()
        .iter()
        .map(|k| k.map(|idx| values.value(idx as usize).to_owned()))
        .collect()
}

#[tokio::test]
async fn sql_group_by_count_avg_with_dict_keywords_and_predicate_pushdown() {
    let seg = build_http_logs_segment(&sample_logs());
    let exec = QuorixSqlExecutor::new();
    let provider = exec
        .register_index(
            "http_logs",
            vec![Arc::clone(&seg)],
            SecurityContext::unrestricted(),
            BTreeSet::new(),
        )
        .expect("register_index");

    // Verify keyword columns use Dictionary<UInt32, Utf8> and default scalar schema.
    let schema = provider.schema();
    assert_eq!(
        schema.field_with_name("host").expect("host").data_type(),
        &keyword_dictionary_type()
    );
    assert_eq!(
        schema
            .field_with_name("method")
            .expect("method")
            .data_type(),
        &keyword_dictionary_type()
    );
    assert_eq!(
        schema
            .field_with_name("status")
            .expect("status")
            .data_type(),
        &DataType::Int64
    );
    assert_eq!(
        schema.field_with_name("tags").expect("tags").data_type(),
        &keyword_dictionary_type()
    );

    // Verify predicate pushdown accepts `status = 200`.
    let filter_expr = col("status").eq(lit(200_i64));
    assert!(translate_expr_to_query(&filter_expr).is_some());
    assert_eq!(
        provider
            .supports_filters_pushdown(&[&filter_expr])
            .expect("pushdown"),
        vec![TableProviderFilterPushDown::Inexact]
    );

    let batches = exec
        .execute_sql(
            "SELECT status, COUNT(*) AS cnt, AVG(bytes) AS avg_bytes \
             FROM http_logs WHERE status = 200 GROUP BY status",
        )
        .await
        .expect("execute_sql");

    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    assert_eq!(batch.num_rows(), 1);
    let statuses = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("status Int64Array");
    let counts = batch
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("count Int64Array");
    let avgs = batch
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("avg Float64Array");

    assert_eq!(statuses.value(0), 200);
    assert_eq!(counts.value(0), 3);
    let expected_avg = (100.0 + 300.0 + 9999.0) / 3.0;
    assert!((avgs.value(0) - expected_avg).abs() < 1e-6);
}

#[tokio::test]
async fn projection_driven_list_emitted_only_for_demanded_multi_value_fields() {
    let seg = build_http_logs_segment(&sample_logs());

    // Normal scalar scan -> `tags` is scalar Dictionary<UInt32, Utf8> (no List wrapper).
    let scalar_provider = QuorixTableProvider::new(
        vec![Arc::clone(&seg)],
        SecurityContext::unrestricted(),
        BTreeSet::new(),
    );
    assert_eq!(
        scalar_provider
            .schema()
            .field_with_name("tags")
            .expect("tags")
            .data_type(),
        &keyword_dictionary_type()
    );
    let scalar_batches = scalar_provider
        .build_scan_exec(None, &[], None)
        .expect("build_scan_exec")
        .collect_batches()
        .expect("collect_batches");
    let scalar_tags_idx = scalar_batches[0]
        .schema()
        .index_of("tags")
        .expect("tags index");
    let scalar_vals = dict_strings(scalar_batches[0].column(scalar_tags_idx).as_ref());
    assert_eq!(scalar_vals[0].as_deref(), Some("prod"));

    // Multi-value demanded scan -> `tags` is List<Dictionary<UInt32, Utf8>> with all values.
    let mut mv = BTreeSet::new();
    mv.insert("tags".to_owned());
    let mv_provider =
        QuorixTableProvider::new(vec![Arc::clone(&seg)], SecurityContext::unrestricted(), mv);
    assert_eq!(
        mv_provider
            .schema()
            .field_with_name("tags")
            .expect("tags")
            .data_type(),
        &DataType::List(Arc::new(Field::new(
            "item",
            keyword_dictionary_type(),
            true
        )))
    );
    let mv_batches = mv_provider
        .build_scan_exec(None, &[], None)
        .expect("build_scan_exec")
        .collect_batches()
        .expect("collect_batches");
    let mv_tags_idx = mv_batches[0].schema().index_of("tags").expect("tags index");
    let list_col = mv_batches[0]
        .column(mv_tags_idx)
        .as_any()
        .downcast_ref::<ListArray>()
        .expect("expected ListArray");
    assert_eq!(list_col.len(), 4);
    let row0 = dict_strings(list_col.value(0).as_ref());
    assert_eq!(row0, vec![Some("prod".to_owned()), Some("edge".to_owned())]);
    let row1 = dict_strings(list_col.value(1).as_ref());
    assert_eq!(
        row1,
        vec![
            Some("prod".to_owned()),
            Some("api".to_owned()),
            Some("retry".to_owned()),
        ]
    );
}

#[tokio::test]
async fn dls_fls_fail_closed_and_disables_statistics_pushdown() {
    let seg = build_http_logs_segment(&sample_logs());
    let dls_fls_sec = SecurityContext::unrestricted()
        .with_dls(DlsFilter::Predicate {
            raw_query_json: r#"{"term":{"is_public":true}}"#.to_owned(),
            expr_hash: 0xDEAD_BEEF,
            has_user_substitution: false,
        })
        .with_fls(FlsPolicy::Exclude(vec!["secret_note".to_owned()]));

    let exec = QuorixSqlExecutor::new();
    let provider = exec
        .register_index(
            "http_logs",
            vec![Arc::clone(&seg)],
            dls_fls_sec.clone(),
            BTreeSet::new(),
        )
        .expect("register_index");

    // FLS-excluded column MUST be omitted from discovered schema.
    assert!(provider.schema().column_with_name("secret_note").is_none());

    // Statistics pushdown MUST be completely disabled (`Precision::Absent`).
    let scan_exec = provider
        .build_scan_exec(None, &[], None)
        .expect("build_scan_exec");
    assert!(scan_exec.statistics_disabled());
    #[allow(deprecated)]
    let stats = scan_exec
        .partition_statistics(None)
        .expect("partition_statistics");
    assert_eq!(stats.num_rows, Precision::Absent);
    assert_eq!(stats.total_byte_size, Precision::Absent);
    for col_stat in &stats.column_statistics {
        assert_eq!(col_stat.min_value, Precision::Absent);
        assert_eq!(col_stat.max_value, Precision::Absent);
        assert_eq!(col_stat.null_count, Precision::Absent);
    }

    // COUNT(*) and MAX(bytes) MUST reflect ONLY the 3 public rows (max bytes = 500, NOT 9999).
    let batches = exec
        .execute_sql("SELECT COUNT(*) AS cnt, MAX(bytes) AS max_bytes FROM http_logs")
        .await
        .expect("execute_sql");
    assert_eq!(batches.len(), 1);
    let cnt = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("cnt")
        .value(0);
    let max_bytes = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("max_bytes")
        .value(0);
    assert_eq!(cnt, 3);
    assert_eq!(max_bytes, 500);

    // Explicitly requesting an FLS-excluded column in schema returns all-nulls cleanly.
    let explicit_schema = Arc::new(Schema::new(vec![
        Field::new("host", keyword_dictionary_type(), true),
        Field::new("secret_note", keyword_dictionary_type(), true),
    ]));
    let exec_explicit = QuorixSqlExecutor::new();
    exec_explicit
        .register_index_with_schema(
            "http_logs_explicit",
            vec![Arc::clone(&seg)],
            dls_fls_sec,
            BTreeSet::new(),
            explicit_schema,
        )
        .expect("register_index_with_schema");
    let fls_batches = exec_explicit
        .execute_sql("SELECT host, secret_note FROM http_logs_explicit")
        .await
        .expect("execute_sql fls");
    let secret_col = fls_batches[0].column(1);
    assert_eq!(secret_col.len(), 3);
    assert_eq!(secret_col.null_count(), 3);
}

#[tokio::test]
async fn full_text_match_pushdown_populates_score_column() {
    let seg = build_http_logs_segment(&sample_logs());
    let match_query = Query::Match(MatchQuery {
        fuzzy: None,
        lenient: false,
        field: "message".to_owned(),
        query: "timeout error".to_owned(),
        operator: quorix_query::MatchOperator::Or,
        minimum_should_match: None,
        zero_terms_query: quorix_query::ZeroTermsQuery::None,
        analyzer: None,
        boost: 1.0,
        auto_generate_synonyms_phrase_query: true,
    });

    let exec = QuorixSqlExecutor::new();
    let provider = exec
        .register_index_with_query(
            "http_logs",
            vec![Arc::clone(&seg)],
            SecurityContext::unrestricted(),
            BTreeSet::new(),
            match_query,
        )
        .expect("register_index_with_query");

    assert_eq!(
        provider
            .schema()
            .field_with_name(SCORE_COLUMN_NAME)
            .expect("_score")
            .data_type(),
        &DataType::Float32
    );

    let batches = exec
        .execute_sql("SELECT host, _score FROM http_logs ORDER BY _score DESC")
        .await
        .expect("execute_sql");
    assert_eq!(batches.len(), 1);
    let batch = &batches[0];
    // 3 of 4 docs contain "timeout error"; doc 0 ("ok request completed fast") must be excluded.
    assert_eq!(batch.num_rows(), 3);

    let hosts = dict_strings(batch.column(0).as_ref());
    assert!(
        !hosts.contains(&Some("web-01".to_owned()))
            || hosts
                .iter()
                .filter(|h| h.as_deref() == Some("web-01"))
                .count()
                == 1
    );
    let scores = batch
        .column(1)
        .as_any()
        .downcast_ref::<Float32Array>()
        .expect("_score Float32Array");
    for i in 0..scores.len() {
        assert!(scores.value(i) > 0.0, "expected positive BM25 _score");
    }
}

#[test]
fn sql_executes_conditions_with_500_terms() {
    // The planner goes down one level of the stack per term, so this needs the threads of the server.
    std::thread::Builder::new()
        .stack_size(quorix_common::WORKER_THREAD_STACK_SIZE)
        .spawn(|| {
            let exec = QuorixSqlExecutor::new();
            exec.register_index(
                "http_logs",
                vec![build_http_logs_segment(&sample_logs())],
                SecurityContext::unrestricted(),
                BTreeSet::new(),
            )
            .expect("register_index");
            let terms: Vec<String> = (0..500)
                .map(|i| format!("status <> {}", 1000 + i))
                .collect();
            let sql = format!("SELECT status FROM http_logs WHERE {}", terms.join(" AND "));
            let batches = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime")
                .block_on(exec.execute_sql(&sql))
                .expect("execute_sql");
            assert!(batches.iter().map(|b| b.num_rows()).sum::<usize>() > 0);
        })
        .expect("spawn")
        .join()
        .expect("500 terms");
}

#[tokio::test]
async fn select_star_and_ppl_source_omit_score_unless_named() {
    let exec = QuorixSqlExecutor::new();
    let seg = build_http_logs_segment(&sample_logs());
    exec.register_index(
        "http_logs",
        vec![Arc::clone(&seg)],
        SecurityContext::unrestricted(),
        BTreeSet::new(),
    )
    .expect("register http_logs");
    exec.register_index(
        "http_logs_b",
        vec![Arc::clone(&seg)],
        SecurityContext::unrestricted(),
        BTreeSet::new(),
    )
    .expect("register http_logs_b");

    let col_names = |batches: &[datafusion::arrow::record_batch::RecordBatch]| -> Vec<String> {
        batches[0]
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect()
    };

    for sql in [
        "SELECT * FROM http_logs",
        "SELECT * FROM http_logs ORDER BY _score DESC",
        "SELECT * FROM (SELECT * FROM http_logs) sub",
        "SELECT * FROM http_logs a JOIN http_logs_b b ON a.host = b.host",
        "SELECT a.* FROM http_logs a",
    ] {
        let batches = exec.execute_sql(sql).await.expect(sql);
        let cols = col_names(&batches);
        assert!(
            !cols.iter().any(|c| c == SCORE_COLUMN_NAME),
            "unexpected _score in `{sql}`: {cols:?}"
        );
    }

    for sql in [
        "SELECT *, _score FROM http_logs",
        "SELECT host, _score FROM http_logs",
        "SELECT * FROM (SELECT host, _score FROM http_logs) sub",
    ] {
        let batches = exec.execute_sql(sql).await.expect(sql);
        let cols = col_names(&batches);
        assert!(
            cols.iter().any(|c| c == SCORE_COLUMN_NAME),
            "expected _score in `{sql}`: {cols:?}"
        );
    }

    let mut ppl_exec = quorix_sql_ppl::PplExecutor::new(Arc::new(
        quorix_common::CircuitBreakerRegistry::with_batch_size(
            quorix_common::BreakerLimits {
                parent: 64 * 1024 * 1024,
                request: 32 * 1024 * 1024,
                in_flight_requests: 32 * 1024 * 1024,
                fielddata: 32 * 1024 * 1024,
                knn: 32 * 1024 * 1024,
                script: 32 * 1024 * 1024,
            },
            0,
        ),
    ));
    ppl_exec.register_index(
        "http_logs",
        vec![seg],
        SecurityContext::unrestricted(),
        BTreeSet::new(),
    );
    let ppl_batches = ppl_exec
        .execute("source=http_logs", &SecurityContext::unrestricted())
        .await
        .expect("ppl source");
    assert!(
        !col_names(&ppl_batches)
            .iter()
            .any(|c| c == SCORE_COLUMN_NAME),
        "unexpected _score in PPL source=http_logs"
    );
}
