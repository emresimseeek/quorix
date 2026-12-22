//! Comprehensive tests for joining queries:
//! `nested` (multi-level + score_mode + inner_hits), `has_child`, `has_parent`, `parent_id`,
//! join relation/routing validation, and fail-closed DLS/tombstone enforcement.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_analysis::AnalyzerRegistry;
use quorix_common::{
    DlsFilter, FieldId, FixedBitset, FlsPolicy, QuorixError, SecurityContext, SegmentUlid,
};
use quorix_index::{
    BlockJoinBlock, BlockJoinWriter, DlsBitsetProvider, DocValuesSectionWriter, FieldInfoEntry,
    FieldInfosProto, LiveDocs, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    StoredCompressionCodec, StoredFieldsConfig, StoredFieldsWriter,
};
use quorix_query::JoinFieldValue;
use quorix_query::{
    InnerHitSort, InnerHitSortOrder, JoinRelationMap, NestedScoreMode, Query, QueryExecOptions,
    execute_query_on_segment, parse_join_field_value, parse_query_dsl, validate_join_document,
    validate_routing_co_location,
};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

struct StaticDlsProvider {
    allowed: Arc<FixedBitset>,
}

impl DlsBitsetProvider for StaticDlsProvider {
    fn dls_bitset(
        &self,
        _segment_ulid: SegmentUlid,
        _sec: &SecurityContext,
    ) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.allowed))
    }
}

#[derive(Clone)]
struct TestDoc {
    tag: Option<&'static str>,
    flag: Option<&'static str>,
    a_name: Option<&'static str>,
    a_b_x: Option<&'static str>,
    join: Option<&'static str>,
    price: Option<i64>,
    source: String,
}

impl TestDoc {
    fn new() -> Self {
        Self {
            tag: None,
            flag: None,
            a_name: None,
            a_b_x: None,
            join: None,
            price: None,
            source: "{}".to_owned(),
        }
    }
    fn with_tag(mut self, v: &'static str) -> Self {
        self.tag = Some(v);
        self
    }
    fn with_flag(mut self, v: &'static str) -> Self {
        self.flag = Some(v);
        self
    }
    fn with_join(mut self, v: &'static str) -> Self {
        self.join = Some(v);
        self
    }
    fn with_price(mut self, v: i64) -> Self {
        self.price = Some(v);
        self
    }
    fn with_source(mut self, s: impl Into<String>) -> Self {
        self.source = s.into();
        self
    }
}

fn build_segment(
    seed: u64,
    docs: &[TestDoc],
    blocks: Option<&[(u32, u32)]>,
    nested_levels: &[&[u32]],
    deleted: &[u32],
    dls: Option<Arc<dyn DlsBitsetProvider>>,
) -> QsegSegmentReader {
    let doc_count = docs.len() as u32;
    let ulid = ulid_from_seed(seed);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let field = |id: u32, name: &str, field_type: &str| FieldInfoEntry {
        field_id: id,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued: false,
        indexed: false,
        doc_values: true,
        stored: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    };
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field(1, "comments.tag", "keyword"),
            field(2, "comments.flag", "keyword"),
            field(3, "a.name", "keyword"),
            field(4, "a.b.x", "keyword"),
            field(5, "join_field", "join"),
            field(6, "price", "long"),
        ],
    };
    qseg.add_field_infos(&field_infos).expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let tags: Vec<Option<&[u8]>> = docs.iter().map(|d| d.tag.map(str::as_bytes)).collect();
    if !tags.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(1), &tags)
            .expect("tag dv");
    }
    let flags: Vec<Option<&[u8]>> = docs.iter().map(|d| d.flag.map(str::as_bytes)).collect();
    if !flags.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(2), &flags)
            .expect("flag dv");
    }
    let a_names: Vec<Option<&[u8]>> = docs.iter().map(|d| d.a_name.map(str::as_bytes)).collect();
    if !a_names.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(3), &a_names)
            .expect("a.name dv");
    }
    let a_b_xs: Vec<Option<&[u8]>> = docs.iter().map(|d| d.a_b_x.map(str::as_bytes)).collect();
    if !a_b_xs.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(4), &a_b_xs)
            .expect("a.b.x dv");
    }
    let joins: Vec<Option<&[u8]>> = docs.iter().map(|d| d.join.map(str::as_bytes)).collect();
    if !joins.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(5), &joins)
            .expect("join dv");
    }
    let prices: Vec<Option<i64>> = docs.iter().map(|d| d.price).collect();
    if !prices.iter().all(Option::is_none) {
        dv.add_i64_column(FieldId::new(6), &prices)
            .expect("price dv");
    }
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    if let Some(blocks) = blocks {
        let block_list: Vec<BlockJoinBlock> = blocks
            .iter()
            .map(|&(first, parent)| BlockJoinBlock::new(first, parent).expect("valid block"))
            .collect();
        let mut bj = BlockJoinWriter::from_blocks(doc_count, &block_list).expect("block join");
        for level in nested_levels {
            bj.add_nested_level(level).expect("add nested level");
        }
        bj.write_to_qseg(&mut qseg).expect("write block join");
    }

    let mut sf = StoredFieldsWriter::new(
        StoredFieldsConfig::default().with_compression(StoredCompressionCodec::None),
    )
    .expect("stored writer");
    for d in docs {
        sf.append_raw_utf8(d.source.as_bytes())
            .expect("append source");
    }
    sf.finish_into_qseg(&mut qseg)
        .expect("finish stored fields");

    let (raw, _) = qseg.into_bytes().expect("qseg bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    let live = if deleted.is_empty() {
        None
    } else {
        let mut live = LiveDocs::new_all_live(ulid, doc_count).expect("livedocs");
        for &d in deleted {
            live.delete(d).expect("delete");
        }
        Some(Arc::new(live))
    };
    QsegSegmentReader::from_qseg(reader, live, dls).expect("segment reader")
}

fn execute(seg: &QsegSegmentReader, q: &Query) -> quorix_query::QueryExecutionResult {
    execute_query_on_segment(
        q,
        seg,
        &SecurityContext::unrestricted(),
        &AnalyzerRegistry::with_builtins(),
        QueryExecOptions::default(),
    )
    .expect("query execution")
}

fn doc_ids(res: &quorix_query::QueryExecutionResult) -> Vec<u32> {
    res.hits.iter().map(|h| h.doc_id).collect()
}

#[test]
fn parser_supports_all_joining_queries_and_inner_hits() {
    let nested = parse_query_dsl(
        r#"{
            "nested": {
                "path": "comments",
                "score_mode": "sum",
                "ignore_unmapped": true,
                "boost": 2.5,
                "query": { "term": { "comments.tag": "red" } },
                "inner_hits": {
                    "name": "matched_comments",
                    "from": 1,
                    "size": 4,
                    "sort": [ { "price": "desc" }, "_score" ],
                    "_source": { "includes": ["tag", "price.*"], "excludes": ["secret"] }
                }
            }
        }"#,
    )
    .expect("parse nested");
    let Query::Nested(q) = nested else {
        panic!("expected nested query");
    };
    assert_eq!(q.path, "comments");
    assert_eq!(q.score_mode, NestedScoreMode::Sum);
    assert!(q.ignore_unmapped);
    assert_eq!(q.boost, 2.5);
    let ih = q.inner_hits.expect("inner hits");
    assert_eq!(ih.name.as_deref(), Some("matched_comments"));
    assert_eq!(ih.from, 1);
    assert_eq!(ih.size, 4);
    assert_eq!(
        ih.sort,
        vec![
            InnerHitSort {
                field: "price".to_owned(),
                order: InnerHitSortOrder::Desc
            },
            InnerHitSort {
                field: "_score".to_owned(),
                order: InnerHitSortOrder::Desc
            },
        ]
    );
    assert!(ih.source.enabled);
    assert_eq!(ih.source.includes, vec!["tag", "price.*"]);
    assert_eq!(ih.source.excludes, vec!["secret"]);

    for (name, expected) in [
        ("avg", NestedScoreMode::Avg),
        ("min", NestedScoreMode::Min),
        ("max", NestedScoreMode::Max),
        ("none", NestedScoreMode::None),
    ] {
        let parsed = parse_query_dsl(&format!(
            r#"{{"nested":{{"path":"c","score_mode":"{name}","query":{{"match_all":{{}}}}}}}}"#
        ))
        .expect("parse score mode");
        let Query::Nested(nq) = parsed else { panic!() };
        assert_eq!(nq.score_mode, expected);
    }

    let has_child = parse_query_dsl(
        r#"{
            "has_child": {
                "type": "answer",
                "score_mode": "max",
                "min_children": 1,
                "max_children": 3,
                "ignore_unmapped": true,
                "query": { "term": { "comments.flag": "yes" } },
                "inner_hits": { "_source": false }
            }
        }"#,
    )
    .expect("parse has_child");
    let Query::HasChild(hc) = has_child else {
        panic!("expected has_child");
    };
    assert_eq!(hc.type_name, "answer");
    assert_eq!(hc.score_mode, NestedScoreMode::Max);
    assert_eq!(hc.min_children, 1);
    assert_eq!(hc.max_children, Some(3));
    assert!(hc.ignore_unmapped);
    assert!(!hc.inner_hits.expect("ih").source.enabled);

    let has_parent = parse_query_dsl(
        r#"{
            "has_parent": {
                "parent_type": "question",
                "score": true,
                "query": { "term": { "price": 10 } },
                "inner_hits": { "name": "p", "size": 2 }
            }
        }"#,
    )
    .expect("parse has_parent");
    let Query::HasParent(hp) = has_parent else {
        panic!("expected has_parent");
    };
    assert_eq!(hp.parent_type, "question");
    assert!(hp.score);
    assert_eq!(hp.inner_hits.expect("ih").name.as_deref(), Some("p"));

    let parent_id =
        parse_query_dsl(r#"{"parent_id":{"type":"answer","id":"q1","ignore_unmapped":true}}"#)
            .expect("parse parent_id");
    let Query::ParentId(pid) = parent_id else {
        panic!("expected parent_id");
    };
    assert_eq!(pid.type_name, "answer");
    assert_eq!(pid.id, "q1");
    assert!(pid.ignore_unmapped);

    // Validation errors
    assert!(parse_query_dsl(r#"{"nested":{"query":{"match_all":{}}}}"#).is_err());
    assert!(
        parse_query_dsl(r#"{"nested":{"path":"c","score_mode":"bogus","query":{"match_all":{}}}}"#)
            .is_err()
    );
    assert!(parse_query_dsl(r#"{"has_child":{"query":{"match_all":{}}}}"#).is_err());
    assert!(
        parse_query_dsl(
            r#"{"has_child":{"type":"a","min_children":3,"max_children":2,"query":{"match_all":{}}}}"#
        )
        .is_err()
    );
    assert!(parse_query_dsl(r#"{"has_parent":{"query":{"match_all":{}}}}"#).is_err());
    assert!(parse_query_dsl(r#"{"parent_id":{"type":"answer"}}"#).is_err());
    assert!(parse_query_dsl(r#"{"parent_id":{"id":"1"}}"#).is_err());
}

#[test]
fn join_relation_mapping_and_routing_validation() {
    let map = JoinRelationMap::from_json(r#"{"question":["answer","comment"],"vote":"ballot"}"#)
        .expect("valid relations");
    assert!(map.is_parent("question"));
    assert!(map.is_child("answer"));
    assert_eq!(map.parent_of("ballot"), Some("vote"));
    assert_eq!(map.children_of("question"), &["answer", "comment"]);
    assert!(JoinRelationMap::from_json(r#"{"a":"a"}"#).is_err());
    assert!(JoinRelationMap::from_json(r#"{"a":"b","b":"c"}"#).is_err());
    assert!(JoinRelationMap::from_json(r#"{"a":["x"],"b":["x"]}"#).is_err());

    let parsed = parse_join_field_value("answer#q1").expect("parse child");
    assert_eq!(
        parsed,
        JoinFieldValue::Child {
            relation: "answer",
            parent_id: "q1"
        }
    );
    assert_eq!(
        parse_join_field_value("question"),
        Some(JoinFieldValue::Parent {
            relation: "question"
        })
    );

    // Child requires mandatory _routing equal to parent id.
    assert!(map.validate_document("c1", "answer#q1", None).is_err());
    assert!(
        map.validate_document("c1", "answer#q1", Some("q2"))
            .is_err()
    );
    assert_eq!(
        map.validate_document("c1", "answer#q1", Some("q1"))
            .expect("valid child routing")
            .parent_id(),
        Some("q1")
    );
    assert!(map.validate_document("p1", "question", Some("p1")).is_ok());
    assert!(
        map.validate_document("p1", "question", Some("other"))
            .is_err()
    );
    assert!(
        map.validate_document("x", "unknown#p1", Some("p1"))
            .is_err()
    );
    assert!(validate_join_document(&map, "p1", "question", None).is_ok());
    assert!(
        validate_routing_co_location(
            "p1",
            JoinFieldValue::Parent {
                relation: "question"
            },
            Some("p1")
        )
        .is_ok()
    );
    assert!(parse_join_field_value("").is_none());
    assert!(parse_join_field_value("answer#").is_none());
}

fn nested_docs() -> Vec<TestDoc> {
    vec![
        // Block 0: children 0,1 -> root parent 2
        TestDoc::new()
            .with_tag("red")
            .with_price(10)
            .with_source(r#"{"tag":"red","price":10,"secret":"no"}"#),
        TestDoc::new()
            .with_tag("red")
            .with_flag("yes")
            .with_price(30)
            .with_source(r#"{"tag":"red","price":30,"secret":"no"}"#),
        TestDoc::new()
            .with_price(100)
            .with_source(r#"{"title":"root-a"}"#),
        // Block 1: child 3 -> root parent 4
        TestDoc::new()
            .with_tag("blue")
            .with_price(5)
            .with_source(r#"{"tag":"blue","price":5}"#),
        TestDoc::new()
            .with_price(200)
            .with_source(r#"{"title":"root-b"}"#),
        // Block 2: childless root parent 5
        TestDoc::new()
            .with_price(300)
            .with_source(r#"{"title":"root-c"}"#),
    ]
}

#[test]
fn nested_query_score_modes_and_inner_hits() {
    let docs = nested_docs();
    let seg = build_segment(1001, &docs, Some(&[(0, 2), (3, 4), (5, 5)]), &[], &[], None);
    let inner = r#"{"bool":{"should":[
        {"term":{"comments.tag":"red"}},
        {"term":{"comments.flag":{"value":"yes","boost":2.0}}}
    ]}}"#;
    for (mode, expected_score) in [
        ("avg", 2.0_f32),
        ("sum", 4.0),
        ("min", 1.0),
        ("max", 3.0),
        ("none", 0.0),
    ] {
        let q = parse_query_dsl(&format!(
            r#"{{"nested":{{"path":"comments","score_mode":"{mode}","query":{inner}}}}}"#
        ))
        .expect("parse nested query");
        let res = execute(&seg, &q);
        assert_eq!(doc_ids(&res), vec![2], "mode {mode}");
        assert!(
            (res.hits[0].score - expected_score).abs() < 1e-5,
            "mode {mode}: got {}, want {expected_score}",
            res.hits[0].score
        );
    }

    let boosted = parse_query_dsl(&format!(
        r#"{{"nested":{{"path":"comments","score_mode":"sum","boost":2.0,"query":{inner}}}}}"#
    ))
    .expect("parse boosted nested");
    let res = execute(&seg, &boosted);
    assert_eq!(doc_ids(&res), vec![2]);
    assert!((res.hits[0].score - 8.0).abs() < 1e-5);

    let with_inner_hits = parse_query_dsl(&format!(
        r#"{{
            "nested": {{
                "path": "comments",
                "score_mode": "sum",
                "query": {inner},
                "inner_hits": {{
                    "name": "matched",
                    "from": 0,
                    "size": 5,
                    "sort": [ {{ "price": "desc" }} ],
                    "_source": ["tag"]
                }}
            }}
        }}"#
    ))
    .expect("parse nested inner_hits");
    let res = execute(&seg, &with_inner_hits);
    assert_eq!(res.inner_hits.len(), res.hits.len());
    let group = res.inner_hits[0].get("matched").expect("inner hits group");
    assert_eq!(group.total, 2);
    assert_eq!(group.hits.len(), 2);
    assert_eq!(group.hits[0].doc_id, 1);
    assert_eq!(group.hits[1].doc_id, 0);
    assert_eq!(
        String::from_utf8(group.hits[0].source.clone().expect("source")).unwrap(),
        r#"{"tag":"red"}"#
    );
    // Exclude secret + include price via projection object
    let projected = parse_query_dsl(&format!(
        r#"{{
            "nested": {{
                "path": "comments",
                "query": {inner},
                "inner_hits": {{
                    "sort": ["price"],
                    "size": 1,
                    "_source": {{ "includes": ["tag", "price"], "excludes": ["secret"] }}
                }}
            }}
        }}"#
    ))
    .expect("parse projection");
    let res_proj = execute(&seg, &projected);
    let group = res_proj.inner_hits[0]
        .get("comments")
        .expect("default name path");
    assert_eq!(group.hits.len(), 1);
    // sort price asc => doc0 first; source excludes secret
    assert_eq!(group.hits[0].doc_id, 0);
    assert_eq!(
        String::from_utf8(group.hits[0].source.clone().unwrap()).unwrap(),
        r#"{"tag":"red","price":10}"#
    );

    // `_source: false` disables source entirely.
    let no_source = parse_query_dsl(&format!(
        r#"{{"nested":{{"path":"comments","query":{inner},"inner_hits":{{"_source":false}}}}}}"#
    ))
    .expect("parse no source");
    let res_ns = execute(&seg, &no_source);
    assert!(res_ns.inner_hits[0]["comments"].hits[0].source.is_none());
}

#[test]
fn nested_query_multilevel_and_ignore_unmapped() {
    let mut docs = vec![TestDoc::new(); 4];
    docs[0].a_b_x = Some("deep");
    docs[0].source = r#"{"b":"deep"}"#.to_owned();
    docs[1].a_name = Some("alpha");
    docs[1].source = r#"{"a":"alpha"}"#.to_owned();
    docs[2].a_name = Some("beta");
    docs[2].source = r#"{"a":"beta"}"#.to_owned();
    docs[3].source = r#"{"title":"root"}"#.to_owned();

    let seg = build_segment(1002, &docs, Some(&[(0, 3)]), &[&[1, 3]], &[], None);

    // Standalone nested "a.b" climbs from level-1 parent (doc 1) to root doc 3.
    let deep = parse_query_dsl(r#"{"nested":{"path":"a.b","query":{"term":{"a.b.x":"deep"}}}}"#)
        .expect("parse deep");
    let res = execute(&seg, &deep);
    assert_eq!(doc_ids(&res), vec![3]);
    assert!((res.hits[0].score - 1.0).abs() < 1e-5);

    // Multi-level nested: outer path a -> inner path a.b.
    let multi = parse_query_dsl(
        r#"{
            "nested": {
                "path": "a",
                "score_mode": "max",
                "query": {
                    "nested": {
                        "path": "a.b",
                        "query": { "term": { "a.b.x": "deep" } }
                    }
                }
            }
        }"#,
    )
    .expect("parse multi-level");
    let res = execute(&seg, &multi);
    assert_eq!(doc_ids(&res), vec![3]);
    assert!((res.hits[0].score - 1.0).abs() < 1e-5);

    let alpha = parse_query_dsl(r#"{"nested":{"path":"a","query":{"term":{"a.name":"alpha"}}}}"#)
        .expect("parse alpha");
    let res = execute(&seg, &alpha);
    assert_eq!(doc_ids(&res), vec![3]);

    // Unmapped path: error by default, empty with ignore_unmapped.
    let plain_seg = build_segment(1003, &docs, None, &[], &[], None);
    let err = execute_query_on_segment(
        &deep,
        &plain_seg,
        &SecurityContext::unrestricted(),
        &AnalyzerRegistry::with_builtins(),
        QueryExecOptions::default(),
    );
    assert!(matches!(err, Err(QuorixError::IllegalArgument { .. })));

    let ignore = parse_query_dsl(
        r#"{"nested":{"path":"a.b","ignore_unmapped":true,"query":{"term":{"a.b.x":"deep"}}}}"#,
    )
    .expect("parse ignore");
    let res_ignore = execute(&plain_seg, &ignore);
    assert!(res_ignore.hits.is_empty());
}

fn join_docs() -> Vec<TestDoc> {
    vec![
        // parent 2 = question q1; children 0,1 = answer#q1
        TestDoc::new()
            .with_join("answer#q1")
            .with_tag("yes")
            .with_price(5)
            .with_source(r#"{"child":0}"#),
        TestDoc::new()
            .with_join("answer#q1")
            .with_tag("yes")
            .with_price(15)
            .with_source(r#"{"child":1}"#),
        TestDoc::new()
            .with_join("question")
            .with_price(100)
            .with_source(r#"{"parent":"q1"}"#),
        // parent 4 = question q2; child 3 = answer#q2
        TestDoc::new()
            .with_join("answer#q2")
            .with_tag("yes")
            .with_price(20)
            .with_source(r#"{"child":3}"#),
        TestDoc::new()
            .with_join("question")
            .with_price(200)
            .with_source(r#"{"parent":"q2"}"#),
        // childless parent 5
        TestDoc::new()
            .with_join("question")
            .with_price(300)
            .with_source(r#"{"parent":"q3"}"#),
    ]
}

#[test]
fn has_child_has_parent_and_parent_id_queries() {
    let docs = join_docs();
    let seg = build_segment(2001, &docs, Some(&[(0, 2), (3, 4), (5, 5)]), &[], &[], None);

    // has_child default (score_mode none) matches parent 2 and 4 (parent 2 has 2 children, 4 has 1).
    let hc = parse_query_dsl(
        r#"{"has_child":{"type":"answer","query":{"term":{"comments.tag":"yes"}}}}"#,
    )
    .expect("parse has_child");
    let res = execute(&seg, &hc);
    let mut ids = doc_ids(&res);
    ids.sort_unstable();
    assert_eq!(ids, vec![2, 4]);
    for h in &res.hits {
        assert_eq!(h.score, 0.0);
    }

    // min_children / max_children filters
    let min2 = parse_query_dsl(
        r#"{"has_child":{"type":"answer","min_children":2,"query":{"term":{"comments.tag":"yes"}}}}"#,
    )
    .expect("parse min2");
    assert_eq!(doc_ids(&execute(&seg, &min2)), vec![2]);

    let max1 = parse_query_dsl(
        r#"{"has_child":{"type":"answer","max_children":1,"query":{"term":{"comments.tag":"yes"}}}}"#,
    )
    .expect("parse max1");
    assert_eq!(doc_ids(&execute(&seg, &max1)), vec![4]);

    // score modes: inner bool should tag yes (1) + price 15 boost 4.
    let inner = r#"{"bool":{"should":[
        {"term":{"comments.tag":"yes"}},
        {"term":{"price":{"value":15,"boost":4.0}}}
    ]}}"#;
    for (mode, expected) in [
        ("sum", BTreeMap::from([(2u32, 6.0f32), (4, 1.0)])),
        ("avg", BTreeMap::from([(2u32, 3.0), (4, 1.0)])),
        ("min", BTreeMap::from([(2u32, 1.0), (4, 1.0)])),
        ("max", BTreeMap::from([(2u32, 5.0), (4, 1.0)])),
        ("none", BTreeMap::from([(2u32, 0.0), (4, 0.0)])),
    ] {
        let q = parse_query_dsl(&format!(
            r#"{{"has_child":{{"type":"answer","score_mode":"{mode}","query":{inner}}}}}"#
        ))
        .expect("parse mode");
        let res = execute(&seg, &q);
        assert_eq!(res.hits.len(), 2, "mode {mode}");
        for (doc, score) in expected {
            let got = res
                .hits
                .iter()
                .find(|h| h.doc_id == doc)
                .expect("hit")
                .score;
            assert!(
                (got - score).abs() < 1e-5,
                "mode {mode} doc {doc}: got {got}, want {score}"
            );
        }
    }

    // has_child inner_hits per parent.
    let hc_ih = parse_query_dsl(
        r#"{
            "has_child": {
                "type": "answer",
                "query": { "term": { "comments.tag": "yes" } },
                "inner_hits": { "name": "kids", "size": 10, "sort": ["price"] }
            }
        }"#,
    )
    .expect("parse has_child inner_hits");
    let res = execute(&seg, &hc_ih);
    for hit in &res.hits {
        let group = res.inner_hits.iter().find(|m| {
            let _ = hit;
            m.contains_key("kids")
        });
        assert!(group.is_some());
    }
    let parent2_pos = res
        .hits
        .iter()
        .position(|h| h.doc_id == 2)
        .expect("parent 2");
    let group = &res.inner_hits[parent2_pos]["kids"];
    assert_eq!(group.total, 2);
    assert_eq!(
        group.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(
        String::from_utf8(group.hits[0].source.clone().unwrap()).unwrap(),
        r#"{"child":0}"#
    );

    // has_parent score=false (constant 1) vs score=true (parent score) + inner_hits.
    let hp = parse_query_dsl(
        r#"{"has_parent":{"parent_type":"question","query":{"term":{"price":200}}}}"#,
    )
    .expect("parse has_parent");
    let res = execute(&seg, &hp);
    assert_eq!(doc_ids(&res), vec![3]);
    assert!((res.hits[0].score - 1.0).abs() < 1e-5);

    let hp_scored = parse_query_dsl(
        r#"{
            "has_parent": {
                "parent_type": "question",
                "score": true,
                "query": { "term": { "price": { "value": 200, "boost": 2.0 } } },
                "inner_hits": { "name": "parents", "size": 5 }
            }
        }"#,
    )
    .expect("parse has_parent scored");
    let res = execute(&seg, &hp_scored);
    assert_eq!(doc_ids(&res), vec![3]);
    assert!((res.hits[0].score - 2.0).abs() < 1e-5);
    let group = &res.inner_hits[0]["parents"];
    assert_eq!(group.total, 1);
    assert_eq!(group.hits[0].doc_id, 4);
    assert_eq!(
        String::from_utf8(group.hits[0].source.clone().unwrap()).unwrap(),
        r#"{"parent":"q2"}"#
    );

    // parent_id returns children of q1.
    let pid =
        parse_query_dsl(r#"{"parent_id":{"type":"answer","id":"q1"}}"#).expect("parse parent_id");
    let res = execute(&seg, &pid);
    assert_eq!(
        res.hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert!((res.hits[0].score - 1.0).abs() < 1e-5);

    // Segment without block-join metadata still resolves join field values (no matches for
    // childless/mapped-but-empty queries) and `ignore_unmapped` never errors.
    let plain = build_segment(2002, &docs, None, &[], &[], None);
    let ignore = parse_query_dsl(
        r#"{"has_child":{"type":"missing_type","ignore_unmapped":true,"query":{"match_all":{}}}}"#,
    )
    .expect("parse ignore");
    assert!(execute(&plain, &ignore).hits.is_empty());
}

#[test]
fn joining_queries_fail_closed_under_dls_and_tombstones() {
    let docs = join_docs();

    // DLS hides child doc 0 and 1 only; parent 2 visible but has 0 visible children.
    let mut allowed = FixedBitset::new_empty(docs.len() as u32);
    for d in [2u32, 3, 4, 5] {
        allowed.set(d);
    }
    let provider: Arc<dyn DlsBitsetProvider> = Arc::new(StaticDlsProvider {
        allowed: Arc::new(allowed.clone()),
    });
    let dls_sec = SecurityContext {
        dls: DlsFilter::Predicate {
            expr_hash: 0xAA,
            raw_query_json: "{\"term\":{\"tenant\":\"a\"}}".to_owned(),
            has_user_substitution: false,
        },
        ..SecurityContext::unrestricted()
    };
    let seg = build_segment(
        2003,
        &docs,
        Some(&[(0, 2), (3, 4), (5, 5)]),
        &[],
        &[],
        Some(provider),
    );
    let hc = parse_query_dsl(
        r#"{"has_child":{"type":"answer","min_children":1,"query":{"term":{"comments.tag":"yes"}}}}"#,
    )
    .expect("parse hc");
    let analyzers = AnalyzerRegistry::with_builtins();
    let res =
        execute_query_on_segment(&hc, &seg, &dls_sec, &analyzers, QueryExecOptions::default())
            .expect("hc dls");
    assert_eq!(doc_ids(&res), vec![4]);

    // DLS hides parent 4 while child 3 visible: child 3 must not match has_parent.
    let mut allowed2 = FixedBitset::new_empty(docs.len() as u32);
    for d in [0u32, 1, 2, 3, 5] {
        allowed2.set(d);
    }
    let provider2: Arc<dyn DlsBitsetProvider> = Arc::new(StaticDlsProvider {
        allowed: Arc::new(allowed2),
    });
    let seg2 = build_segment(
        2004,
        &docs,
        Some(&[(0, 2), (3, 4), (5, 5)]),
        &[],
        &[],
        Some(provider2),
    );
    let hp = parse_query_dsl(
        r#"{"has_parent":{"parent_type":"question","query":{"term":{"price":200}}}}"#,
    )
    .expect("parse hp");
    assert!(
        execute_query_on_segment(
            &hp,
            &seg2,
            &dls_sec,
            &analyzers,
            QueryExecOptions::default(),
        )
        .expect("hp dls")
        .hits
        .is_empty()
    );

    // FLS denies join field resolution fail-closed (no matches, no leak).
    let fls_sec = SecurityContext {
        fls: FlsPolicy::Exclude(vec!["join_field".to_owned()]),
        ..SecurityContext::unrestricted()
    };
    let res_fls = execute_query_on_segment(
        &parse_query_dsl(r#"{"parent_id":{"type":"answer","id":"q1"}}"#).unwrap(),
        &seg2,
        &fls_sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("pid fls");
    assert!(res_fls.hits.is_empty());

    // Tombstoned child 0 is excluded from nested query aggregation.
    let nested_seg = {
        let nested_docs = nested_docs();
        build_segment(
            2005,
            &nested_docs,
            Some(&[(0, 2), (3, 4), (5, 5)]),
            &[],
            &[0],
            None,
        )
    };
    let nested_q = parse_query_dsl(
        r#"{"nested":{"path":"comments","score_mode":"sum","query":{"bool":{"should":[
            {"term":{"comments.tag":"red"}},
            {"term":{"comments.flag":{"value":"yes","boost":2.0}}}
        ]}}}}"#,
    )
    .expect("parse nested tombstone");
    let res_t = execute(&nested_seg, &nested_q);
    assert_eq!(doc_ids(&res_t), vec![2]);
    // Only child 1 remains => score 3.0 (was 4.0 with child 0).
    assert!((res_t.hits[0].score - 3.0).abs() < 1e-5);

    // DLS-hidden parent root 2 prevents nested query result despite visible children.
    let mut allowed3 = FixedBitset::new_empty(6);
    allowed3.set(0);
    allowed3.set(1);
    let provider3: Arc<dyn DlsBitsetProvider> = Arc::new(StaticDlsProvider {
        allowed: Arc::new(allowed3),
    });
    let nested_docs = nested_docs();
    let seg3 = build_segment(
        2006,
        &nested_docs,
        Some(&[(0, 2), (3, 4), (5, 5)]),
        &[],
        &[],
        Some(provider3),
    );
    let res_dls_nested = execute_query_on_segment(
        &nested_q,
        &seg3,
        &dls_sec,
        &analyzers,
        QueryExecOptions::default(),
    )
    .expect("nested dls");
    assert!(res_dls_nested.hits.is_empty());
}
