//! Integration tests joining bucket aggregations:
//! `nested`, `reverse_nested`, `children`, and `parent` (recursive sub-aggs, DLS/tombstone
//! fail-closed enforcement, circuit breaker reservations, parser & JSON serialization).

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_agg::{
    AggResult, MetricResult, SingleBucketResult, TermsResult, execute_aggs,
    format_aggregations_json, parse_aggs,
};
use quorix_common::{
    BreakerLimits, CircuitBreakerRegistry, DlsFilter, FieldId, FixedBitset, QuorixError,
    SecurityContext, SegmentUlid,
};
use quorix_index::{
    BlockJoinBlock, BlockJoinWriter, DlsBitsetProvider, DocValuesSectionWriter, FieldInfoEntry,
    FieldInfosProto, LiveDocs, QsegReader, QsegSegmentReader, QsegWriter, SectionKind,
    SegmentReader,
};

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

#[derive(Clone, Default)]
struct Doc {
    tag: Option<&'static str>,
    a_name: Option<&'static str>,
    a_b_x: Option<&'static str>,
    join: Option<&'static str>,
    /// Value of `join_field#question`: the parent id of a child, the own id of a parent.
    link: Option<&'static str>,
    price: Option<i64>,
}

fn build_segment(
    seed: u64,
    docs: &[Doc],
    blocks: Option<&[(u32, u32)]>,
    nested_levels: &[&[u32]],
    deleted: &[u32],
    dls: Option<Arc<dyn DlsBitsetProvider>>,
) -> Arc<dyn SegmentReader> {
    let doc_count = docs.len() as u32;
    let mut ulid_bytes = [0u8; 16];
    ulid_bytes[..8].copy_from_slice(&seed.to_be_bytes());
    let ulid = SegmentUlid::from_bytes(ulid_bytes);
    let mut qseg = QsegWriter::new(ulid, doc_count).expect("qseg writer");
    let field = |id: u32, name: &str, ty: &str| FieldInfoEntry {
        field_id: id,
        name: name.to_owned(),
        field_type: ty.to_owned(),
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
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field(1, "comments.tag", "keyword"),
            field(2, "a.name", "keyword"),
            field(3, "a.b.x", "keyword"),
            field(4, "join_field", "join"),
            field(5, "price", "long"),
            field(6, "join_field#question", "keyword"),
        ],
    })
    .expect("field infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv");
    let tags: Vec<Option<&[u8]>> = docs.iter().map(|d| d.tag.map(str::as_bytes)).collect();
    if !tags.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(1), &tags)
            .expect("tag dv");
    }
    let a_names: Vec<Option<&[u8]>> = docs.iter().map(|d| d.a_name.map(str::as_bytes)).collect();
    if !a_names.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(2), &a_names)
            .expect("a.name dv");
    }
    let a_b_xs: Vec<Option<&[u8]>> = docs.iter().map(|d| d.a_b_x.map(str::as_bytes)).collect();
    if !a_b_xs.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(3), &a_b_xs)
            .expect("a.b.x dv");
    }
    let joins: Vec<Option<&[u8]>> = docs.iter().map(|d| d.join.map(str::as_bytes)).collect();
    if !joins.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(4), &joins)
            .expect("join dv");
    }
    let links: Vec<Option<&[u8]>> = docs.iter().map(|d| d.link.map(str::as_bytes)).collect();
    if !links.iter().all(Option::is_none) {
        dv.add_sorted_keyword_column(FieldId::new(6), &links)
            .expect("link dv");
    }
    let prices: Vec<Option<i64>> = docs.iter().map(|d| d.price).collect();
    if !prices.iter().all(Option::is_none) {
        dv.add_i64_column(FieldId::new(5), &prices)
            .expect("price dv");
    }
    let (dv_bytes, _) = dv.finish().expect("dv finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    if let Some(blocks) = blocks {
        let list: Vec<BlockJoinBlock> = blocks
            .iter()
            .map(|&(a, b)| BlockJoinBlock::new(a, b).expect("block"))
            .collect();
        let mut bj = BlockJoinWriter::from_blocks(doc_count, &list).expect("bj");
        for lvl in nested_levels {
            bj.add_nested_level(lvl).expect("level");
        }
        bj.write_to_qseg(&mut qseg).expect("write bj");
    }

    let (raw, _) = qseg.into_bytes().expect("qseg");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    let live = if deleted.is_empty() {
        None
    } else {
        let mut l = LiveDocs::new_all_live(ulid, doc_count).expect("live");
        for &d in deleted {
            l.delete(d).expect("delete");
        }
        Some(Arc::new(l))
    };
    Arc::new(QsegSegmentReader::from_qseg(reader, live, dls).expect("reader"))
}

fn single_metric_value(res: &AggResult) -> f64 {
    match res {
        AggResult::Metric(MetricResult::Single { value, .. }) => value.expect("value"),
        other => panic!("expected single metric, got {other:?}"),
    }
}

fn nested_single(res: &AggResult) -> &SingleBucketResult {
    match res {
        AggResult::Nested(b)
        | AggResult::ReverseNested(b)
        | AggResult::Children(b)
        | AggResult::Parent(b) => b,
        other => panic!("expected single bucket agg, got {other:?}"),
    }
}

fn nested_docs() -> Vec<Doc> {
    vec![
        // block 0: children 0,1 -> root 2
        Doc {
            tag: Some("red"),
            price: Some(10),
            ..Doc::default()
        },
        Doc {
            tag: Some("red"),
            price: Some(30),
            ..Doc::default()
        },
        Doc {
            price: Some(100),
            ..Doc::default()
        },
        // block 1: child 3 -> root 4
        Doc {
            tag: Some("blue"),
            price: Some(5),
            ..Doc::default()
        },
        Doc {
            price: Some(200),
            ..Doc::default()
        },
        Doc {
            price: Some(300),
            ..Doc::default()
        },
    ]
}

#[test]
fn parser_supports_joining_bucket_aggs_and_serializes_json() {
    let tree = parse_aggs(
        r#"{
            "comments": {
                "nested": { "path": "comments" },
                "aggs": {
                    "avg_price": { "avg": { "field": "price" } },
                    "back": {
                        "reverse_nested": {},
                        "aggs": { "max_root": { "max": { "field": "price" } } }
                    },
                    "back_to_a": {
                        "reverse_nested": { "path": "a" }
                    }
                }
            },
            "answers": {
                "children": { "type": "answer" },
                "aggs": {
                    "parents": {
                        "parent": { "type": "answer" },
                        "aggs": { "avg_parent_price": { "avg": { "field": "price" } } }
                    }
                }
            }
        }"#,
    )
    .expect("parse joining aggs");
    assert_eq!(tree.len(), 2);
    let comments = tree.get("comments").expect("comments");
    assert!(matches!(comments.kind, quorix_agg::AggKind::Nested(_)));
    assert!(comments.sub_aggs.get("back").is_some());
    assert!(matches!(
        comments.sub_aggs.get("back").expect("back").kind,
        quorix_agg::AggKind::ReverseNested(_)
    ));
    let answers = tree.get("answers").expect("answers");
    assert!(matches!(answers.kind, quorix_agg::AggKind::Children(_)));
    assert!(matches!(
        answers.sub_aggs.get("parents").expect("parents").kind,
        quorix_agg::AggKind::Parent(_)
    ));

    // Validation errors for missing required params.
    assert!(parse_aggs(r#"{"n":{"nested":{}}}"#).is_err());
    assert!(parse_aggs(r#"{"c":{"children":{}}}"#).is_err());
    assert!(parse_aggs(r#"{"p":{"parent":{}}}"#).is_err());
}

#[test]
fn nested_and_reverse_nested_aggs_with_sub_aggs() {
    let docs = nested_docs();
    let seg = build_segment(3001, &docs, Some(&[(0, 2), (3, 4), (5, 5)]), &[], &[], None);
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(
        r#"{
            "comments": {
                "nested": { "path": "comments" },
                "aggs": {
                    "avg_price": { "avg": { "field": "price" } },
                    "tags": { "terms": { "field": "comments.tag" } },
                    "back": {
                        "reverse_nested": {},
                        "aggs": { "max_total": { "max": { "field": "price" } } }
                    }
                }
            }
        }"#,
    )
    .expect("parse nested agg");
    let res = execute_aggs(&tree, std::slice::from_ref(&seg), &sec, None).expect("execute");
    let b = nested_single(res.get("comments").expect("comments"));
    assert_eq!(b.doc_count, 3);
    assert!((single_metric_value(b.sub_aggs.get("avg_price").unwrap()) - 15.0).abs() < 1e-9);
    let Some(AggResult::Terms(TermsResult { buckets, .. })) = b.sub_aggs.get("tags") else {
        panic!("expected terms subagg");
    };
    let red = buckets
        .iter()
        .find(|b| matches!(&b.key, quorix_agg::BucketKey::String(s) if s == "red"))
        .expect("red bucket");
    assert_eq!(red.doc_count, 2);
    let blue = buckets
        .iter()
        .find(|b| matches!(&b.key, quorix_agg::BucketKey::String(s) if s == "blue"))
        .expect("blue bucket");
    assert_eq!(blue.doc_count, 1);
    let back = nested_single(b.sub_aggs.get("back").expect("back"));
    // Parents of all 3 comments: root docs 2 and 4 => 2 unique parents.
    assert_eq!(back.doc_count, 2);
    assert!((single_metric_value(back.sub_aggs.get("max_total").unwrap()) - 200.0).abs() < 1e-9);

    let json = format_aggregations_json(&res).expect("json");
    assert!(json.contains("\"comments\":{\"doc_count\":3"));
    assert!(json.contains("\"back\":{\"doc_count\":2"));
}

#[test]
fn multilevel_nested_and_reverse_nested_path_aggs() {
    let docs = vec![
        Doc {
            a_b_x: Some("deep"),
            price: Some(1),
            ..Doc::default()
        },
        Doc {
            a_name: Some("alpha"),
            price: Some(10),
            ..Doc::default()
        },
        Doc {
            a_name: Some("beta"),
            price: Some(20),
            ..Doc::default()
        },
        Doc {
            price: Some(100),
            ..Doc::default()
        },
    ];
    let seg = build_segment(3002, &docs, Some(&[(0, 3)]), &[&[1, 2, 3]], &[], None);
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(
        r#"{
            "a": {
                "nested": { "path": "a" },
                "aggs": {
                    "a_b": {
                        "nested": { "path": "a.b" },
                        "aggs": {
                            "to_a": {
                                "reverse_nested": { "path": "a" },
                                "aggs": { "sum_a_price": { "sum": { "field": "price" } } }
                            },
                            "to_root": {
                                "reverse_nested": {},
                                "aggs": { "max_root": { "max": { "field": "price" } } }
                            },
                            "deep_x": { "terms": { "field": "a.b.x" } }
                        }
                    }
                }
            }
        }"#,
    )
    .expect("parse multi-level agg");
    let res = execute_aggs(&tree, &[seg], &sec, None).expect("execute");
    let a = nested_single(res.get("a").expect("a"));
    // Direct `a` docs are 1 and 2 (doc 0 is an a.b descendant).
    assert_eq!(a.doc_count, 2);
    let a_b = nested_single(a.sub_aggs.get("a_b").expect("a.b"));
    assert_eq!(a_b.doc_count, 1);
    let deep = match a_b.sub_aggs.get("deep_x").expect("deep_x") {
        AggResult::Terms(t) => t.clone(),
        other => panic!("got {other:?}"),
    };
    assert_eq!(deep.buckets.len(), 1);
    assert_eq!(deep.buckets[0].doc_count, 1);
    let to_a = nested_single(a_b.sub_aggs.get("to_a").expect("to_a"));
    assert_eq!(to_a.doc_count, 1);
    assert!((single_metric_value(to_a.sub_aggs.get("sum_a_price").unwrap()) - 10.0).abs() < 1e-9);
    let to_root = nested_single(a_b.sub_aggs.get("to_root").expect("to_root"));
    assert_eq!(to_root.doc_count, 1);
    assert!((single_metric_value(to_root.sub_aggs.get("max_root").unwrap()) - 100.0).abs() < 1e-9);
}

fn join_docs() -> Vec<Doc> {
    vec![
        Doc {
            join: Some("answer"),
            link: Some("q1"),
            tag: Some("yes"),
            price: Some(5),
            ..Doc::default()
        },
        Doc {
            join: Some("answer"),
            link: Some("q1"),
            tag: Some("yes"),
            price: Some(15),
            ..Doc::default()
        },
        Doc {
            join: Some("question"),
            link: Some("q1"),
            price: Some(100),
            ..Doc::default()
        },
        Doc {
            join: Some("answer"),
            link: Some("q2"),
            tag: Some("yes"),
            price: Some(20),
            ..Doc::default()
        },
        Doc {
            join: Some("question"),
            link: Some("q2"),
            price: Some(200),
            ..Doc::default()
        },
        Doc {
            join: Some("question"),
            link: Some("q3"),
            price: Some(300),
            ..Doc::default()
        },
    ]
}

#[test]
fn children_and_parent_aggs_with_recursive_sub_aggs() {
    let docs = join_docs();
    let seg = build_segment(3003, &docs, Some(&[(0, 2), (3, 4), (5, 5)]), &[], &[], None);
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(
        r#"{
            "kids": {
                "children": { "type": "answer" },
                "aggs": {
                    "avg_price": { "avg": { "field": "price" } },
                    "parents": {
                        "parent": { "type": "answer" },
                        "aggs": { "max_parent_price": { "max": { "field": "price" } } }
                    }
                }
            },
            "parents": {
                "parent": { "type": "answer" },
                "aggs": { "min_parent_price": { "min": { "field": "price" } } }
            }
        }"#,
    )
    .expect("parse join aggs");
    let res = execute_aggs(&tree, &[seg], &sec, None).expect("execute");
    let kids = nested_single(res.get("kids").expect("kids"));
    assert_eq!(kids.doc_count, 3);
    assert!(
        (single_metric_value(kids.sub_aggs.get("avg_price").unwrap()) - 40.0 / 3.0).abs() < 1e-9
    );
    let parents_from_kids = nested_single(kids.sub_aggs.get("parents").expect("parents"));
    assert_eq!(parents_from_kids.doc_count, 2);
    assert!(
        (single_metric_value(parents_from_kids.sub_aggs.get("max_parent_price").unwrap()) - 200.0)
            .abs()
            < 1e-9
    );
    let parents = nested_single(res.get("parents").expect("parents"));
    assert_eq!(parents.doc_count, 2);
    // Top-level selected docs include parents 2,4,5 but only children 0,1,3 contribute parents.
    assert_eq!(
        single_metric_value(parents.sub_aggs.get("min_parent_price").unwrap()),
        100.0
    );
}

#[test]
fn joining_aggs_fail_closed_under_dls_and_tombstones() {
    let docs = join_docs();
    let sec = SecurityContext::unrestricted();

    // Tombstone child 0: children doc_count drops from 3 to 2.
    let seg_del = build_segment(
        3004,
        &docs,
        Some(&[(0, 2), (3, 4), (5, 5)]),
        &[],
        &[0],
        None,
    );
    let tree = parse_aggs(r#"{"kids":{"children":{"type":"answer"}}}"#).expect("parse");
    let res = execute_aggs(&tree, &[seg_del], &sec, None).expect("exec");
    assert_eq!(nested_single(res.get("kids").unwrap()).doc_count, 2);

    // DLS hides parent 2 while children 0,1 remain live: fail-closed children agg excludes them.
    let mut allowed = FixedBitset::new_empty(docs.len() as u32);
    for d in [0u32, 1, 3, 4, 5] {
        allowed.set(d);
    }
    let provider: Arc<dyn DlsBitsetProvider> = Arc::new(StaticDlsProvider {
        allowed: Arc::new(allowed),
    });
    let seg_dls = build_segment(
        3005,
        &docs,
        Some(&[(0, 2), (3, 4), (5, 5)]),
        &[],
        &[],
        Some(provider),
    );
    let dls_sec = SecurityContext {
        dls: DlsFilter::Predicate {
            expr_hash: 0xBB,
            raw_query_json: "{\"term\":{\"tenant\":\"a\"}}".to_owned(),
            has_user_substitution: false,
        },
        ..SecurityContext::unrestricted()
    };
    let res_dls =
        execute_aggs(&tree, std::slice::from_ref(&seg_dls), &dls_sec, None).expect("dls children");
    assert_eq!(nested_single(res_dls.get("kids").unwrap()).doc_count, 1);

    let tree_parent = parse_aggs(r#"{"p":{"parent":{"type":"answer"}}}"#).expect("parse");
    let res_p = execute_aggs(&tree_parent, &[seg_dls], &dls_sec, None).expect("dls parent");
    // Only parent 4 remains visible with children.
    assert_eq!(nested_single(res_p.get("p").unwrap()).doc_count, 1);

    // Tiny circuit breaker rejects nested agg memory reservations with 429.
    let nested_docs = nested_docs();
    let seg_nested = build_segment(
        3006,
        &nested_docs,
        Some(&[(0, 2), (3, 4), (5, 5)]),
        &[],
        &[],
        None,
    );
    let nested_tree = parse_aggs(r#"{"c":{"nested":{"path":"comments"}}}"#).expect("parse nested");
    let tiny = CircuitBreakerRegistry::with_batch_size(
        BreakerLimits {
            parent: 64,
            request: 64,
            in_flight_requests: 64,
            fielddata: 64,
            knn: 64,
            script: 64,
        },
        0,
    );
    let err = execute_aggs(&nested_tree, &[seg_nested], &sec, Some(&tiny));
    assert!(matches!(err, Err(QuorixError::CircuitBreaking { .. })));
}

#[test]
fn joining_agg_result_shapes_and_empty_subaggs() {
    let docs = nested_docs();
    let seg = build_segment(3007, &docs, Some(&[(0, 2), (3, 4), (5, 5)]), &[], &[], None);
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(
        r#"{
            "c": { "nested": { "path": "comments" }, "aggs": { "r": { "reverse_nested": {} } } },
            "k": { "children": { "type": "answer" } },
            "p": { "parent": { "type": "answer" } }
        }"#,
    )
    .expect("parse");
    let res = execute_aggs(&tree, &[seg], &sec, None).expect("exec");
    assert_eq!(res.len(), 3);
    let json = format_aggregations_json(&res).expect("json");
    let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid json");
    assert_eq!(parsed["c"]["doc_count"], 3);
    assert_eq!(parsed["c"]["r"]["doc_count"], 2);
    // No join field values at all => children/parent buckets empty.
    assert_eq!(parsed["k"]["doc_count"], 0);
    assert_eq!(parsed["p"]["doc_count"], 0);
}

#[test]
fn joined_buckets_of_several_nodes_are_those_of_one_node() {
    let nested = |seed| {
        build_segment(
            seed,
            &nested_docs(),
            Some(&[(0, 2), (3, 4), (5, 5)]),
            &[],
            &[],
            None,
        )
    };
    crate::partial_aggs::assert_same_results_for(
        r#"{ "comments": { "nested": { "path": "comments" }, "aggs": {
            "avg": { "avg": { "field": "price" } },
            "tags": { "terms": { "field": "comments.tag" } },
            "back": { "reverse_nested": {}, "aggs": { "max": { "max": { "field": "price" } } } } } } }"#,
        &[nested(1), nested(2), nested(3)],
        &SecurityContext::unrestricted(),
    );
    let joined = |seed| {
        build_segment(
            seed,
            &join_docs(),
            Some(&[(0, 2), (3, 4), (5, 5)]),
            &[],
            &[],
            None,
        )
    };
    crate::partial_aggs::assert_same_results_for(
        r#"{ "kids": { "children": { "type": "answer" }, "aggs": {
                "avg": { "avg": { "field": "price" } },
                "parents": { "parent": { "type": "answer" }, "aggs": { "max": { "max": { "field": "price" } } } } } },
            "parents": { "parent": { "type": "answer" }, "aggs": { "min": { "min": { "field": "price" } } } } }"#,
        &[joined(1), joined(2), joined(3)],
        &SecurityContext::unrestricted(),
    );
}
