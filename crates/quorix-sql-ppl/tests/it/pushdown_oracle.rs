//! OpenSearch 3.10.1 parity and differential oracle tests for `QuorixTableProvider` pushdown
//! and statistics.
//!
//! Reference measurements live in `tmp/agents/sql-semantics.md`.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use datafusion::arrow::array::Int64Array;
use datafusion::arrow::datatypes::{DataType, SchemaRef};
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::stats::{Precision, Statistics};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::datasource::TableType;
use datafusion::error::Result as DfResult;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::{Cast, Expr, TableProviderFilterPushDown};
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::{ExecutionPlan, collect};
use datafusion::prelude::{col, lit};
use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, PostingInput, PostingsSectionWriter,
    QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader, StoredFieldsConfig,
    StoredFieldsWriter, TermDictSectionWriter, TermMeta,
};
use quorix_sql_ppl::{QuorixSqlExecutor, QuorixTableProvider};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
    fn chance(&mut self, pct: u64) -> bool {
        (self.next_u64() % 100) < pct
    }
}

/// Oracle provider that never pushes filters, limits, or exact row-count statistics.
#[derive(Debug)]
struct UnpushedOracle {
    inner: Arc<QuorixTableProvider>,
}

impl TableProvider for UnpushedOracle {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        Ok(vec![
            TableProviderFilterPushDown::Unsupported;
            filters.len()
        ])
    }

    fn scan<'life0, 'life1, 'life2, 'life3, 'async_trait>(
        &'life0 self,
        _state: &'life1 dyn Session,
        projection: Option<&'life2 [usize]>,
        _filters: &'life3 [Expr],
        _limit: Option<usize>,
    ) -> Pin<Box<dyn Future<Output = DfResult<Arc<dyn ExecutionPlan>>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        'life2: 'async_trait,
        'life3: 'async_trait,
        Self: 'async_trait,
    {
        let inner = Arc::clone(&self.inner);
        let proj = projection.map(<[usize]>::to_vec);
        Box::pin(async move {
            let exec = inner.build_scan_exec(proj.as_deref(), &[], None)?;
            Ok(Arc::new(NoStatsExec {
                inner: Arc::new(exec),
            }) as Arc<dyn ExecutionPlan>)
        })
    }
}

#[derive(Debug)]
struct NoStatsExec {
    inner: Arc<dyn ExecutionPlan>,
}

impl datafusion::physical_plan::DisplayAs for NoStatsExec {
    fn fmt_as(
        &self,
        t: datafusion::physical_plan::DisplayFormatType,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        self.inner.fmt_as(t, f)
    }
}

impl ExecutionPlan for NoStatsExec {
    fn name(&self) -> &str {
        "NoStatsExec"
    }
    fn properties(&self) -> &Arc<datafusion::physical_plan::PlanProperties> {
        self.inner.properties()
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.inner]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(Self {
            inner: Arc::clone(&children[0]),
        }))
    }
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DfResult<TreeNodeRecursion>,
    ) -> DfResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<datafusion::execution::TaskContext>,
    ) -> DfResult<datafusion::execution::SendableRecordBatchStream> {
        self.inner.execute(partition, context)
    }
    fn partition_statistics(&self, _partition: Option<usize>) -> DfResult<Arc<Statistics>> {
        Ok(Arc::new(Statistics::new_unknown(&self.schema())))
    }
}

fn fi(id: u32, name: &str, ty: &str, mv: bool, indexed: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id: id,
        name: name.to_owned(),
        field_type: ty.to_owned(),
        multi_valued: mv,
        indexed,
        doc_values: ty != "text",
        stored: false,
        norms: false,
        has_positions: ty == "text",
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

#[derive(Clone)]
struct Row {
    id: i64,
    n: Option<i64>,
    i32_col: Option<i64>,
    d: Option<f64>,
    fl: Option<f64>,
    kw: Option<&'static str>,
    tags: Vec<&'static str>,
    nums: Vec<i64>,
    msg_plain: Option<&'static str>,
    msg_kw: Option<&'static str>,
    ts: Option<i64>,
    flag: Option<bool>,
}

fn tokenize_alnum_lower(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

fn build_mixed_segment(rows: &[Row]) -> Arc<dyn SegmentReader> {
    let n_docs = rows.len() as u32;
    let mut qseg = QsegWriter::new(SegmentUlid::from_bytes([0x51; 16]), n_docs).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            fi(1, "id", "long", false, true),
            fi(2, "n", "long", false, true),
            fi(3, "i32_col", "integer", false, true),
            fi(4, "d", "double", false, true),
            fi(5, "fl", "float", false, true),
            fi(6, "kw", "keyword", false, true),
            fi(7, "tags", "keyword", true, true),
            fi(8, "nums", "long", true, true),
            FieldInfoEntry {
                doc_values: true,
                ..fi(9, "msg_plain", "text", false, true)
            },
            FieldInfoEntry {
                doc_values: true,
                ..fi(10, "msg_kw", "text", false, true)
            },
            fi(11, "msg_kw.keyword", "keyword", false, true),
            fi(12, "ts", "date", false, true),
            fi(13, "flag", "boolean", false, true),
        ],
    })
    .expect("field infos");

    let mut dv = DocValuesSectionWriter::new(n_docs).expect("dv");
    dv.add_i64_column(
        FieldId::new(1),
        &rows.iter().map(|r| Some(r.id)).collect::<Vec<_>>(),
    )
    .expect("id");
    dv.add_i64_column(
        FieldId::new(2),
        &rows.iter().map(|r| r.n).collect::<Vec<_>>(),
    )
    .expect("n");
    dv.add_i64_column(
        FieldId::new(3),
        &rows.iter().map(|r| r.i32_col).collect::<Vec<_>>(),
    )
    .expect("i32");
    dv.add_f64_column(
        FieldId::new(4),
        &rows.iter().map(|r| r.d).collect::<Vec<_>>(),
    )
    .expect("d");
    dv.add_f64_column(
        FieldId::new(5),
        &rows.iter().map(|r| r.fl).collect::<Vec<_>>(),
    )
    .expect("fl");
    dv.add_sorted_keyword_column(
        FieldId::new(6),
        &rows
            .iter()
            .map(|r| r.kw.map(str::as_bytes))
            .collect::<Vec<_>>(),
    )
    .expect("kw");
    let tag_slices: Vec<Vec<&[u8]>> = rows
        .iter()
        .map(|r| r.tags.iter().map(|s| s.as_bytes()).collect())
        .collect();
    dv.add_sorted_keyword_multi_column(FieldId::new(7), &tag_slices)
        .expect("tags");
    let num_slices: Vec<&[i64]> = rows.iter().map(|r| r.nums.as_slice()).collect();
    dv.add_multi_i64_column(FieldId::new(8), &num_slices)
        .expect("nums");
    dv.add_sorted_keyword_column(
        FieldId::new(9),
        &rows
            .iter()
            .map(|r| r.msg_plain.map(str::as_bytes))
            .collect::<Vec<_>>(),
    )
    .expect("msg_plain dv");
    dv.add_sorted_keyword_column(
        FieldId::new(10),
        &rows
            .iter()
            .map(|r| r.msg_kw.map(str::as_bytes))
            .collect::<Vec<_>>(),
    )
    .expect("msg_kw dv");
    dv.add_sorted_keyword_column(
        FieldId::new(11),
        &rows
            .iter()
            .map(|r| r.msg_kw.map(str::as_bytes))
            .collect::<Vec<_>>(),
    )
    .expect("msg_kw.keyword dv");
    dv.add_date_millis_column(
        FieldId::new(12),
        &rows.iter().map(|r| r.ts).collect::<Vec<_>>(),
    )
    .expect("ts");
    dv.add_bool_column(
        FieldId::new(13),
        &rows.iter().map(|r| r.flag).collect::<Vec<_>>(),
    )
    .expect("flag");
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("dv sec");

    let mut stored = StoredFieldsWriter::new(StoredFieldsConfig::default()).expect("stored");
    for r in rows {
        let mut obj = serde_json::Map::new();
        obj.insert("id".to_owned(), serde_json::json!(r.id));
        if let Some(v) = r.n {
            obj.insert("n".to_owned(), serde_json::json!(v));
        }
        if let Some(v) = r.i32_col {
            obj.insert("i32_col".to_owned(), serde_json::json!(v));
        }
        if let Some(v) = r.d {
            obj.insert("d".to_owned(), serde_json::json!(v));
        }
        if let Some(v) = r.fl {
            obj.insert("fl".to_owned(), serde_json::json!(v));
        }
        if let Some(v) = r.kw {
            obj.insert("kw".to_owned(), serde_json::json!(v));
        }
        if !r.tags.is_empty() {
            obj.insert("tags".to_owned(), serde_json::json!(r.tags));
        }
        if !r.nums.is_empty() {
            obj.insert("nums".to_owned(), serde_json::json!(r.nums));
        }
        if let Some(v) = r.msg_plain {
            obj.insert("msg_plain".to_owned(), serde_json::json!(v));
        }
        if let Some(v) = r.msg_kw {
            obj.insert("msg_kw".to_owned(), serde_json::json!(v));
        }
        if let Some(v) = r.ts {
            obj.insert("ts".to_owned(), serde_json::json!(v));
        }
        if let Some(v) = r.flag {
            obj.insert("flag".to_owned(), serde_json::json!(v));
        }
        stored
            .append_raw_utf8(serde_json::to_vec(&obj).expect("json").as_slice())
            .expect("add doc");
    }
    let stored_bytes = stored.finish().expect("stored finish");
    qseg.add_section(SectionKind::StoredFields, stored_bytes)
        .expect("stored sec");

    let mut kw_map: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut tags_map: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut msg_plain_map: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut msg_kw_map: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    let mut msg_kw_sub_map: BTreeMap<String, Vec<u32>> = BTreeMap::new();
    for (doc_id, r) in rows.iter().enumerate() {
        let doc_id = doc_id as u32;
        if let Some(k) = r.kw {
            kw_map.entry(k.to_owned()).or_default().push(doc_id);
        }
        let mut uniq_tags = BTreeSet::new();
        for &t in &r.tags {
            if uniq_tags.insert(t) {
                tags_map.entry(t.to_owned()).or_default().push(doc_id);
            }
        }
        if let Some(m) = r.msg_plain {
            let mut uniq = BTreeSet::new();
            for tok in tokenize_alnum_lower(m) {
                if uniq.insert(tok.clone()) {
                    msg_plain_map.entry(tok).or_default().push(doc_id);
                }
            }
        }
        if let Some(m) = r.msg_kw {
            msg_kw_sub_map.entry(m.to_owned()).or_default().push(doc_id);
            let mut uniq = BTreeSet::new();
            for tok in tokenize_alnum_lower(m) {
                if uniq.insert(tok.clone()) {
                    msg_kw_map.entry(tok).or_default().push(doc_id);
                }
            }
        }
    }

    let mut postings = PostingsSectionWriter::new();
    let mut term_dict = TermDictSectionWriter::new();
    for (fid, map) in [
        (6, kw_map),
        (7, tags_map),
        (9, msg_plain_map),
        (10, msg_kw_map),
        (11, msg_kw_sub_map),
    ] {
        let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::new();
        for (term, docs) in map {
            let inputs: Vec<PostingInput> = docs
                .into_iter()
                .map(|doc_id| PostingInput::new(doc_id, 1, 0))
                .collect();
            let p_meta = postings.write_term(&inputs, false).expect("write_term");
            entries.push((term.into_bytes(), TermMeta::from(&p_meta)));
        }
        term_dict
            .write_field(
                fid,
                u64::from(n_docs),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("term dict");
    }
    let p_bytes = postings.finish();
    let (td_bytes, _) = term_dict.finish().expect("term dict");
    qseg.add_section(SectionKind::Postings, p_bytes)
        .expect("p sec");
    qseg.add_section(SectionKind::TermDictFst, td_bytes)
        .expect("td sec");

    let (bytes, _) = qseg.into_bytes().expect("qseg bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("seg"))
}

fn opensearch_reference_rows() -> Vec<Row> {
    vec![
        Row {
            id: 1,
            n: Some(2),
            i32_col: Some(2),
            d: Some(10.0),
            fl: Some(10.0),
            kw: Some("2"),
            tags: vec!["b", "a"],
            nums: vec![2, 10],
            msg_plain: Some("Hello World"),
            msg_kw: Some("Hello World"),
            ts: Some(1_767_225_600_000),
            flag: Some(true),
        },
        Row {
            id: 2,
            n: Some(100),
            i32_col: Some(10),
            d: Some(10.7),
            fl: Some(10.7),
            kw: Some("10"),
            tags: vec!["c"],
            nums: vec![5],
            msg_plain: Some("bar baz foo"),
            msg_kw: Some("bar baz foo"),
            ts: Some(1_767_312_000_000),
            flag: Some(false),
        },
        Row {
            id: 3,
            n: Some(5),
            i32_col: Some(5),
            d: Some(3.5),
            fl: Some(3.5),
            kw: Some("9"),
            tags: vec!["a"],
            nums: vec![10],
            msg_plain: Some("foo bar"),
            msg_kw: Some("foo bar"),
            ts: Some(1_767_398_400_000),
            flag: Some(true),
        },
        Row {
            id: 4,
            n: None,
            i32_col: None,
            d: None,
            fl: None,
            kw: None,
            tags: vec![],
            nums: vec![],
            msg_plain: Some("100% done"),
            msg_kw: Some("100% done"),
            ts: None,
            flag: None,
        },
        Row {
            id: 5,
            n: Some(10),
            i32_col: Some(1),
            d: Some(-1.2),
            fl: Some(-1.2),
            kw: Some("alpha"),
            tags: vec!["b", "c"],
            nums: vec![1, 2],
            msg_plain: Some("foobar"),
            msg_kw: Some("foobar"),
            ts: Some(1_767_484_800_000),
            flag: Some(false),
        },
        Row {
            id: 6,
            n: Some(-5),
            i32_col: Some(100),
            d: Some(10.4),
            fl: Some(10.4),
            kw: Some("100"),
            tags: vec![],
            nums: vec![],
            msg_plain: Some("100x done"),
            msg_kw: Some("100x done"),
            ts: Some(1_767_571_200_000),
            flag: Some(false),
        },
        Row {
            id: 7,
            n: Some(0),
            i32_col: Some(0),
            d: Some(0.0),
            fl: Some(0.0),
            kw: Some("beta"),
            tags: vec!["a", "c"],
            nums: vec![10, 100],
            msg_plain: Some("Apple"),
            msg_kw: Some("Apple"),
            ts: Some(1_767_657_600_000),
            flag: Some(true),
        },
        Row {
            id: 8,
            n: Some(10),
            i32_col: Some(10),
            d: Some(10.5),
            fl: Some(10.5),
            kw: Some("10"),
            tags: vec!["a", "b"],
            nums: vec![2, 5],
            msg_plain: Some("hello world"),
            msg_kw: Some("hello world"),
            ts: Some(1_767_744_000_000),
            flag: Some(true),
        },
        Row {
            id: 9,
            n: None,
            i32_col: None,
            d: None,
            fl: None,
            kw: None,
            tags: vec![],
            nums: vec![],
            msg_plain: None,
            msg_kw: None,
            ts: None,
            flag: None,
        },
    ]
}

async fn run_ids(ctx: &SessionContext, sql: &str) -> Vec<i64> {
    let df = ctx.sql(sql).await.expect("plan");
    let plan = df.create_physical_plan().await.expect("phys");
    let batches = collect(plan, ctx.task_ctx()).await.expect("collect");
    let mut ids = Vec::new();
    for b in batches {
        let col = b
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id col");
        for i in 0..col.len() {
            ids.push(col.value(i));
        }
    }
    ids
}

async fn run_sql_text(ctx: &SessionContext, sql: &str) -> Result<Vec<String>, String> {
    let df = ctx.sql(sql).await.map_err(|e| e.to_string())?;
    let plan = df.create_physical_plan().await.map_err(|e| e.to_string())?;
    let batches = collect(plan, ctx.task_ctx())
        .await
        .map_err(|e| e.to_string())?;
    let mut lines = Vec::new();
    for b in batches {
        let formatted = datafusion::arrow::util::pretty::pretty_format_batches(&[b])
            .expect("fmt")
            .to_string();
        lines.push(formatted);
    }
    Ok(lines)
}

#[tokio::test]
async fn opensearch_table_cases_match_3_10_1() {
    let rows = opensearch_reference_rows();
    let seg = build_mixed_segment(&rows);
    let provider = Arc::new(QuorixTableProvider::new(
        vec![seg],
        SecurityContext::unrestricted(),
        BTreeSet::new(),
    ));

    // Exact row-count statistics must be disabled whenever a LIMIT is pushed into the scan.
    let limited_scan = provider
        .build_scan_exec(None, &[], Some(2))
        .expect("limited scan");
    assert!(limited_scan.statistics_disabled());
    assert_eq!(
        limited_scan.compute_statistics().num_rows,
        Precision::Absent
    );

    // Pushdown modes match OpenSearch 3.10.1 contract.
    let exprs = [
        col("n").eq(lit(2_i64)),
        col("n").not_eq(lit(2_i64)),
        col("tags").eq(lit("a")),
        col("tags").not_eq(lit("a")),
        Expr::Not(Box::new(col("tags").eq(lit("a")))),
        col("msg_plain").eq(lit("Hello World")),
        col("msg_plain").lt(lit("a")),
        col("msg_kw").eq(lit("Hello World")),
        col("msg_kw").lt(lit("a")),
        col("fl").eq(lit(10.0_f64)),
        Expr::Cast(Cast::new(Box::new(col("d")), DataType::Int64)).eq(lit(10_i64)),
    ];
    let refs: Vec<&Expr> = exprs.iter().collect();
    assert_eq!(
        provider
            .supports_filters_pushdown(&refs)
            .expect("supports_filters_pushdown"),
        vec![
            TableProviderFilterPushDown::Inexact,
            TableProviderFilterPushDown::Inexact,
            TableProviderFilterPushDown::Exact,
            TableProviderFilterPushDown::Exact,
            TableProviderFilterPushDown::Exact,
            TableProviderFilterPushDown::Exact,
            TableProviderFilterPushDown::Exact,
            TableProviderFilterPushDown::Exact,
            TableProviderFilterPushDown::Exact,
            TableProviderFilterPushDown::Unsupported,
            TableProviderFilterPushDown::Unsupported,
        ]
    );

    let ctx = SessionContext::new();
    ctx.register_table("t", Arc::clone(&provider) as Arc<dyn TableProvider>)
        .expect("reg t");

    let mut mismatches = Vec::new();
    macro_rules! check_ids {
        ($sql:expr, $expected:expr) => {{
            let got = run_ids(&ctx, $sql).await;
            let exp: Vec<i64> = $expected;
            if got != exp {
                mismatches.push(format!("SQL: {}\n  got: {got:?}\n  exp: {exp:?}", $sql));
            }
        }};
    }

    // Single-valued long/keyword/bool
    check_ids!("SELECT id FROM t WHERE n = 2 ORDER BY id", vec![1]);
    check_ids!(
        "SELECT id FROM t WHERE n != 2 ORDER BY id",
        vec![2, 3, 5, 6, 7, 8]
    );
    check_ids!(
        "SELECT id FROM t WHERE n NOT IN (2, 100) ORDER BY id",
        vec![3, 4, 5, 6, 7, 8, 9]
    );
    check_ids!("SELECT id FROM t WHERE kw = '10' ORDER BY id", vec![2, 8]);
    check_ids!("SELECT id FROM t WHERE kw < '2' ORDER BY id", vec![2, 6, 8]);
    check_ids!(
        "SELECT id FROM t WHERE kw NOT IN ('2', '9', 'x', 'y') ORDER BY id",
        vec![2, 4, 5, 6, 7, 8, 9]
    );

    // Multi-valued keyword (`tags`) — OpenSearch 3.10.1 SQL semantics
    check_ids!(
        "SELECT id FROM t WHERE tags = 'a' ORDER BY id",
        vec![1, 3, 7, 8]
    );
    check_ids!("SELECT id FROM t WHERE tags != 'a' ORDER BY id", vec![2, 5]);
    check_ids!(
        "SELECT id FROM t WHERE tags < 'b' ORDER BY id",
        vec![1, 3, 7, 8]
    );
    check_ids!(
        "SELECT id FROM t WHERE tags > 'b' ORDER BY id",
        vec![2, 5, 7]
    );
    check_ids!(
        "SELECT id FROM t WHERE tags IN ('a', 'c') ORDER BY id",
        vec![1, 2, 3, 5, 7, 8]
    );
    check_ids!(
        "SELECT id FROM t WHERE tags NOT IN ('a', 'c', 'x', 'y') ORDER BY id",
        vec![4, 6, 9]
    );
    check_ids!(
        "SELECT id FROM t WHERE tags IS NULL ORDER BY id",
        vec![4, 6, 9]
    );

    // Multi-valued long (`nums`)
    check_ids!(
        "SELECT id FROM t WHERE nums = 10 ORDER BY id",
        vec![1, 3, 7]
    );
    check_ids!(
        "SELECT id FROM t WHERE nums != 10 ORDER BY id",
        vec![2, 5, 8]
    );
    check_ids!("SELECT id FROM t WHERE nums < 5 ORDER BY id", vec![1, 5, 8]);
    check_ids!(
        "SELECT id FROM t WHERE nums IS NULL ORDER BY id",
        vec![4, 6, 9]
    );

    // Text WITHOUT `.keyword` (`msg_plain`): term & range semantics on analyzed tokens
    check_ids!(
        "SELECT id FROM t WHERE msg_plain = 'Hello World' ORDER BY id",
        vec![]
    );
    check_ids!(
        "SELECT id FROM t WHERE msg_plain = 'hello' ORDER BY id",
        vec![1, 8]
    );
    check_ids!(
        "SELECT id FROM t WHERE msg_plain < 'a' ORDER BY id",
        vec![4, 6]
    );
    check_ids!(
        "SELECT id FROM t WHERE msg_plain IN ('hello', 'foobar') ORDER BY id",
        vec![1, 5, 8]
    );
    check_ids!(
        "SELECT id FROM t WHERE msg_plain IS NULL ORDER BY id",
        vec![9]
    );

    // Text WITH `.keyword` (`msg_kw`): `=`/`!=`/`IN`/`NOT IN` use `.keyword`, `<`/`>` use text
    check_ids!(
        "SELECT id FROM t WHERE msg_kw = 'Hello World' ORDER BY id",
        vec![1]
    );
    check_ids!(
        "SELECT id FROM t WHERE msg_kw = 'hello' ORDER BY id",
        vec![]
    );
    check_ids!(
        "SELECT id FROM t WHERE msg_kw != 'Hello World' ORDER BY id",
        vec![2, 3, 4, 5, 6, 7, 8]
    );
    check_ids!(
        "SELECT id FROM t WHERE msg_kw IN ('Hello World', 'foobar') ORDER BY id",
        vec![1, 5]
    );
    check_ids!(
        "SELECT id FROM t WHERE msg_kw < 'a' ORDER BY id",
        vec![4, 6]
    );

    // Direct `Expr::Not(Eq)` pushdown keeps NULL/empty/missing rows (OpenSearch 3.10.1 SQL).
    // Note: DataFusion's `SimplifyExpressions` rewrites SQL `NOT (col = lit)` into `col != lit`
    // before invoking `TableProvider::supports_filters_pushdown`.
    let not_cases = [
        (
            "NOT (n = 2)",
            Expr::Not(Box::new(col("n").eq(lit(2_i64)))),
            vec![2, 3, 4, 5, 6, 7, 8, 9],
        ),
        (
            "NOT (tags = 'a')",
            Expr::Not(Box::new(col("tags").eq(lit("a")))),
            vec![2, 4, 5, 6, 9],
        ),
        (
            "NOT (nums = 10)",
            Expr::Not(Box::new(col("nums").eq(lit(10_i64)))),
            vec![2, 4, 5, 6, 8, 9],
        ),
        (
            "NOT (msg_plain = 'hello')",
            Expr::Not(Box::new(col("msg_plain").eq(lit("hello")))),
            vec![2, 3, 4, 5, 6, 7, 9],
        ),
        (
            "kw NOT IN ('2', '9')",
            col("kw").in_list(vec![lit("2"), lit("9")], true),
            vec![2, 4, 5, 6, 7, 8, 9],
        ),
        (
            "tags NOT IN ('a', 'c')",
            col("tags").in_list(vec![lit("a"), lit("c")], true),
            vec![4, 6, 9],
        ),
    ];
    for (label, expr, exp) in not_cases {
        assert_eq!(
            provider
                .supports_filters_pushdown(&[&expr])
                .expect("not pushdown"),
            vec![TableProviderFilterPushDown::Exact],
            "{label}"
        );
        let id_idx = provider.schema().index_of("id").expect("id idx");
        let batches = provider
            .build_scan_exec(Some(&[id_idx]), &[expr], None)
            .expect("not scan")
            .collect_batches()
            .expect("not collect");
        let mut got: Vec<i64> = batches
            .iter()
            .flat_map(|b| {
                let c = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("id col");
                (0..c.len()).map(move |i| c.value(i))
            })
            .collect();
        got.sort_unstable();
        if got != exp {
            mismatches.push(format!("DIRECT {label}\n  got: {got:?}\n  exp: {exp:?}"));
        }
    }

    // CAST / TRY_CAST must never be stripped
    check_ids!(
        "SELECT id FROM t WHERE CAST(d AS BIGINT) = 10 ORDER BY id",
        vec![1, 2, 6, 8]
    );
    check_ids!(
        "SELECT id FROM t WHERE TRY_CAST(d AS BIGINT) = 10 ORDER BY id",
        vec![1, 2, 6, 8]
    );
    check_ids!(
        "SELECT id FROM t WHERE CAST(n AS VARCHAR) < '2' ORDER BY id",
        vec![2, 5, 6, 7, 8]
    );
    check_ids!(
        "SELECT id FROM t WHERE TRY_CAST(kw AS BIGINT) > 9 ORDER BY id",
        vec![2, 6, 8]
    );

    // COUNT(*) over LIMIT
    check_ids!(
        "SELECT COUNT(*) AS c FROM (SELECT id FROM t LIMIT 2) sub",
        vec![2]
    );
    check_ids!(
        "SELECT COUNT(*) AS c FROM (SELECT id FROM t LIMIT 0) sub",
        vec![0]
    );

    assert!(
        mismatches.is_empty(),
        "{} OpenSearch 3.10.1 table mismatch(es):\n{}",
        mismatches.len(),
        mismatches.join("\n---\n")
    );
}

#[tokio::test]
async fn differential_pushdown_matches_unpushed_oracle() {
    let mut rng = Rng(0x2027_0102_F361);
    let mut rows = opensearch_reference_rows();
    const KWS: [&str; 6] = ["10", "2", "9", "100", "alpha", "beta"];
    const TAGS: [&str; 4] = ["a", "b", "c", "d"];
    const MSGS: [&str; 6] = [
        "Hello World",
        "Apple",
        "foo bar",
        "bar baz foo",
        "foobar",
        "100% done",
    ];
    for id in 10..50_i64 {
        let nt = rng.pick(4);
        let nn = rng.pick(3);
        let d_val = [10.0, 10.7, 3.5, -1.2, 2.0, 100.0][rng.pick(6)];
        let m = (!rng.chance(15)).then(|| MSGS[rng.pick(MSGS.len())]);
        rows.push(Row {
            id,
            n: (!rng.chance(15)).then(|| [-5, 0, 2, 5, 9, 10, 100][rng.pick(7)]),
            i32_col: (!rng.chance(15)).then(|| [0, 1, 2, 10, 100][rng.pick(5)]),
            d: (!rng.chance(15)).then_some(d_val),
            fl: (!rng.chance(15)).then_some(d_val),
            kw: (!rng.chance(15)).then(|| KWS[rng.pick(KWS.len())]),
            tags: (0..nt).map(|_| TAGS[rng.pick(TAGS.len())]).collect(),
            nums: (0..nn).map(|_| [1, 2, 5, 10, 100][rng.pick(5)]).collect(),
            msg_plain: m,
            msg_kw: m,
            ts: (!rng.chance(15))
                .then(|| 1_767_225_600_000_i64 + (rng.pick(5) as i64) * 86_400_000),
            flag: (!rng.chance(15)).then(|| rng.chance(50)),
        });
    }

    let seg = build_mixed_segment(&rows);
    let provider = Arc::new(QuorixTableProvider::new(
        vec![seg],
        SecurityContext::unrestricted(),
        BTreeSet::new(),
    ));
    let oracle = Arc::new(UnpushedOracle {
        inner: Arc::clone(&provider),
    });

    let ctx_pushed = SessionContext::new();
    ctx_pushed.register_table("t", provider).expect("reg t");
    let ctx_oracle = SessionContext::new();
    ctx_oracle.register_table("t", oracle).expect("reg oracle");

    // Predicates where unpushed DataFusion matches OpenSearch 3.10.1 directly: single-valued
    // columns, casts, limits, and text with `.keyword` equality.
    let preds = [
        "n = 2",
        "n != 2",
        "n < 10",
        "n <= 10",
        "n > 5",
        "n >= 5",
        "n IN (2, 100)",
        "n IS NULL",
        "i32_col = 10",
        "i32_col != 2",
        "i32_col < 10",
        "d = 10.0",
        "d < 10.7",
        "CAST(d AS BIGINT) = 10",
        "TRY_CAST(d AS BIGINT) = 10",
        "CAST(n AS VARCHAR) < '2'",
        "TRY_CAST(kw AS BIGINT) > 9",
        "kw = '10'",
        "kw != '10'",
        "kw < '2'",
        "kw IN ('10', 'alpha')",
        "msg_kw = 'Hello World'",
        "msg_kw != 'Apple'",
        "msg_kw IN ('Hello World', 'foo bar')",
        "flag = true",
        "flag != true",
    ];

    let mut mismatches = Vec::new();
    for _ in 0..80 {
        let p1 = preds[rng.pick(preds.len())];
        let sql = match rng.pick(4) {
            0 => format!("SELECT id FROM t WHERE {p1} ORDER BY id"),
            1 => {
                let p2 = preds[rng.pick(preds.len())];
                let op = if rng.chance(50) { "AND" } else { "OR" };
                format!("SELECT id FROM t WHERE ({p1}) {op} ({p2}) ORDER BY id")
            }
            2 => {
                let k = [0, 1, 2, 5, 100][rng.pick(5)];
                format!("SELECT COUNT(*) AS c FROM (SELECT id FROM t WHERE {p1} LIMIT {k}) sub")
            }
            _ => format!("SELECT COUNT(*) AS c, SUM(n) AS s FROM t WHERE {p1}"),
        };
        let got = run_sql_text(&ctx_pushed, &sql).await;
        let exp = run_sql_text(&ctx_oracle, &sql).await;
        if got != exp {
            mismatches.push(format!("SQL: {sql}\n  pushed: {got:?}\n  oracle: {exp:?}"));
            if mismatches.len() >= 15 {
                break;
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} pushdown mismatch(es):\n{}",
        mismatches.len(),
        mismatches.join("\n---\n")
    );
}

#[tokio::test]
async fn sql_rewriter_preserves_window_sum_and_match_phrase() {
    let rows = vec![
        Row {
            id: 1,
            n: Some(2),
            i32_col: Some(1),
            d: Some(1.0),
            fl: Some(1.0),
            kw: Some("a"),
            tags: vec![],
            nums: vec![],
            msg_plain: Some("foo bar"),
            msg_kw: Some("foo bar"),
            ts: None,
            flag: Some(true),
        },
        Row {
            id: 2,
            n: Some(100),
            i32_col: Some(2),
            d: Some(2.0),
            fl: Some(2.0),
            kw: Some("b"),
            tags: vec![],
            nums: vec![],
            msg_plain: Some("bar baz foo"),
            msg_kw: Some("bar baz foo"),
            ts: None,
            flag: Some(false),
        },
        Row {
            id: 3,
            n: Some(3),
            i32_col: Some(3),
            d: Some(3.0),
            fl: Some(3.0),
            kw: Some("c"),
            tags: vec![],
            nums: vec![],
            msg_plain: Some("foobar"),
            msg_kw: Some("foobar"),
            ts: None,
            flag: Some(true),
        },
        Row {
            id: 4,
            n: None,
            i32_col: Some(4),
            d: Some(4.0),
            fl: Some(4.0),
            kw: Some("d"),
            tags: vec![],
            nums: vec![],
            msg_plain: Some("100% done"),
            msg_kw: Some("100% done"),
            ts: None,
            flag: Some(false),
        },
        Row {
            id: 5,
            n: Some(1),
            i32_col: Some(5),
            d: Some(5.0),
            fl: Some(5.0),
            kw: Some("e"),
            tags: vec![],
            nums: vec![],
            msg_plain: Some("100x done"),
            msg_kw: Some("100x done"),
            ts: None,
            flag: Some(false),
        },
    ];
    let seg = build_mixed_segment(&rows);
    let exec = QuorixSqlExecutor::new();
    exec.register_index(
        "t",
        vec![seg],
        SecurityContext::unrestricted(),
        BTreeSet::new(),
    )
    .expect("register");

    let collect_ids = |batches: Vec<datafusion::arrow::record_batch::RecordBatch>| -> Vec<i64> {
        let mut ids = Vec::new();
        for b in batches {
            let col = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id col");
            for i in 0..col.len() {
                ids.push(col.value(i));
            }
        }
        ids
    };

    assert_eq!(
        collect_ids(
            exec.execute_sql(
                "SELECT id FROM t WHERE match_phrase(msg_plain, 'foo bar') ORDER BY id"
            )
            .await
            .expect("match_phrase foo bar"),
        ),
        vec![1]
    );
    assert_eq!(
        collect_ids(
            exec.execute_sql("SELECT id FROM t WHERE match_phrase(msg_plain, '100%') ORDER BY id")
                .await
                .expect("match_phrase 100%"),
        ),
        vec![4]
    );
    assert!(
        collect_ids(
            exec.execute_sql(
                "SELECT id FROM t WHERE match_phrase(msg_plain, 'bar foo') ORDER BY id"
            )
            .await
            .expect("match_phrase bar foo"),
        )
        .is_empty()
    );
    assert_eq!(
        collect_ids(
            exec.execute_sql(
                "SELECT id FROM t WHERE match_phrase_prefix(msg_plain, 'foo ba') ORDER BY id"
            )
            .await
            .expect("match_phrase_prefix foo ba"),
        ),
        vec![1]
    );
    assert_eq!(
        collect_ids(
            exec.execute_sql("SELECT id FROM t WHERE match(msg_plain, 'foobar 100x') ORDER BY id")
                .await
                .expect("match foobar 100x"),
        ),
        vec![3, 5]
    );
}
