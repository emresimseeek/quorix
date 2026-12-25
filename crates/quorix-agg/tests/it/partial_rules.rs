//! Rules of a reduce that only show when shards differ: error bounds, equal keys, equal hits.

use quorix_agg::{
    AggResult, AggTree, BucketKey, HistogramResult, finalize, parse_aggs, reduce_in_order,
};
use quorix_common::SecurityContext;

use super::partial_aggs::{
    Doc, Fields, Segment, assert_same_results, categories, doc, names, one_node, part_for, segment,
    several_nodes,
};

fn open() -> SecurityContext {
    SecurityContext::unrestricted()
}

fn tree(json: &str) -> AggTree {
    parse_aggs(json).expect("parse")
}

/// The bound of the list and the bounds of its buckets.
fn bounds(result: Option<&AggResult>) -> (i64, Vec<Option<i64>>) {
    match result {
        Some(AggResult::Terms(terms)) => (
            terms.doc_count_error_upper_bound,
            terms
                .buckets
                .iter()
                .map(|b| b.doc_count_error_upper_bound)
                .collect(),
        ),
        Some(AggResult::MultiTerms(terms)) => (
            terms.doc_count_error_upper_bound,
            terms
                .buckets
                .iter()
                .map(|b| b.doc_count_error_upper_bound)
                .collect(),
        ),
        other => panic!("no terms: {other:?}"),
    }
}

/// An order that says nothing about the terms left out has no bound once a shard has sent as
/// many terms as it may, also when there is one shard only.
#[test]
fn a_cut_list_in_another_order_has_no_error_bound() {
    let segments = [
        segment(1, &categories(&[("a", 4), ("b", 3), ("c", 2)]), Fields::All),
        segment(2, &categories(&[("a", 1), ("c", 5), ("d", 1)]), Fields::All),
    ];
    let subs = r#""aggs": { "mean": { "avg": { "field": "price" } } }"#;
    for (order, shard_size, cut) in [
        (r#"{ "_count": "asc" }"#, 2, true),
        (r#"{ "mean": "desc" }"#, 2, true),
        (r#"{ "_count": "asc" }"#, 10, false),
        (r#"{ "mean": "desc" }"#, 10, false),
        (r#"{ "_key": "asc" }"#, 2, false),
    ] {
        let tree = tree(&format!(
            r#"{{ "t": {{ "terms": {{ "field": "category", "size": 2, "shard_size": {shard_size},
                "order": {order}, "show_term_doc_count_error": true }}, {subs} }} }}"#
        ));
        let expected = if cut { -1 } else { 0 };
        for found in [
            one_node(&tree, &segments[..1], &open()),
            several_nodes(&tree, &segments[..1], &[&[0]], &open()),
            one_node(&tree, &segments, &open()),
            several_nodes(&tree, &segments, &[&[0], &[1]], &open()),
        ] {
            let (list, buckets) = bounds(found.get("t"));
            assert_eq!(list, expected, "{order} with {shard_size}");
            assert!(
                buckets.iter().all(|bound| *bound == Some(expected)),
                "{order} with {shard_size}: {buckets:?}"
            );
        }
    }
}

#[test]
fn a_cut_list_of_multi_terms_in_another_order_has_no_error_bound() {
    let segments = [segment(
        1,
        &categories(&[("a", 4), ("b", 3), ("c", 2)]),
        Fields::All,
    )];
    let tree = tree(
        r#"{ "m": { "multi_terms": { "size": 2, "shard_size": 2, "order": { "_count": "asc" },
            "terms": [ { "field": "category" }, { "field": "qty" } ] } } }"#,
    );
    for found in [
        one_node(&tree, &segments, &open()),
        several_nodes(&tree, &segments, &[&[0]], &open()),
    ] {
        assert_eq!(bounds(found.get("m")).0, -1);
    }
}

fn priced(prices: &[f64]) -> Vec<Doc> {
    prices
        .iter()
        .map(|&price| Doc {
            price: Some(price),
            ..doc(1)
        })
        .collect()
}

/// `-0.0` is a term of its own, but falls into the bucket of zero in a histogram.
#[test]
fn both_zeros_of_several_parts_are_those_of_one_node() {
    let segments = [
        segment(1, &priced(&[-0.0, 0.25, 2.0]), Fields::All),
        segment(2, &priced(&[0.0, -0.0, 2.0]), Fields::All),
    ];
    let json = r#"{ "t": { "terms": { "field": "price" } },
        "h": { "histogram": { "field": "price", "interval": 1 } } }"#;
    assert_same_results_of_two(json, &segments);
    let found = several_nodes(&tree(json), &segments, &[&[0], &[1]], &open());
    let Some(AggResult::Terms(terms)) = found.get("t") else {
        panic!("no terms");
    };
    let count = |bits: u64| {
        let same = |key: &BucketKey| matches!(key, BucketKey::Float(v) if v.to_bits() == bits);
        terms
            .buckets
            .iter()
            .find(|b| same(&b.key))
            .map(|b| b.doc_count)
    };
    assert_eq!(count((-0.0_f64).to_bits()), Some(2));
    assert_eq!(count(0.0_f64.to_bits()), Some(1));
    let Some(AggResult::Histogram(HistogramResult::Unkeyed { buckets })) = found.get("h") else {
        panic!("no histogram");
    };
    let counts: Vec<u64> = buckets.iter().map(|b| b.doc_count).collect();
    assert_eq!(counts, [4, 0, 2]);
}

fn assert_same_results_of_two(json: &str, segments: &[Segment]) {
    let mut all = segments.to_vec();
    all.push(segment(9, &[], Fields::All));
    assert_same_results(json, &all);
}

/// An index without the field has no say in what is significant.
#[test]
fn significant_terms_leave_out_an_index_without_the_field() {
    let segments = [
        segment(1, &categories(&[("a", 6), ("b", 4)]), Fields::All),
        segment(2, &categories(&[("a", 50)]), Fields::None),
    ];
    let tree =
        tree(r#"{ "s": { "significant_terms": { "field": "category", "min_doc_count": 1 } } }"#);
    for found in [
        one_node(&tree, &segments, &open()),
        several_nodes(&tree, &segments, &[&[0], &[1]], &open()),
    ] {
        let Some(AggResult::SignificantTerms(terms)) = found.get("s") else {
            panic!("no significant terms");
        };
        assert_eq!((terms.doc_count, terms.bg_count), (Some(10), Some(10)));
    }
}

/// Equal hits come in the order of the indices in the request, not in that of the nodes.
#[test]
fn equal_hits_follow_the_order_of_the_indices() {
    let segments: Vec<Segment> = (1..=3)
        .map(|seed| segment(seed, &priced(&[1.0, 1.0]), Fields::All))
        .collect();
    let tree = tree(
        r#"{ "by": { "terms": { "field": "price" },
            "aggs": { "best": { "top_hits": { "size": 5 } } } } }"#,
    );
    let expected = one_node(&tree, &segments, &open());
    let parts = vec![
        part_for(&tree, &segments, &[1], &open()),
        part_for(&tree, &segments, &[0, 2], &open()),
    ];
    let merged = reduce_in_order(parts, &tree, None, &names(3)).expect("reduce");
    let mut seen = Vec::new();
    merged.visit_top_hits(&tree, &mut |path, hit| {
        seen.push((path.to_owned(), hit.index.clone().unwrap_or_default()));
    });
    let wanted = ["index-0", "index-0", "index-1", "index-1", "index-2"]
        .map(|index| ("by>best".to_owned(), index.to_owned()));
    assert_eq!(seen, wanted);
    let found = finalize(merged, &tree, None, None).expect("finalize");
    assert_eq!(format!("{found:#?}"), format!("{expected:#?}"));
}
