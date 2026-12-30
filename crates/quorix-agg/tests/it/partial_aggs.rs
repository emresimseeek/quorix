//! Results made of the partial results of several nodes: they are the results of one node that
//! has all documents, and damaged bytes are refused.

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_agg::{
    AggResult, AggTree, BucketKey, PartialAggs, execute_aggs_per_index, execute_partial, finalize,
    parse_aggs, reduce,
};
use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader, StoredFieldsWriter,
};

pub(crate) type Segment = Arc<dyn SegmentReader>;

pub(crate) struct Doc {
    pub(crate) price: Option<f64>,
    pub(crate) qty: Option<i64>,
    pub(crate) ts: Option<i64>,
    pub(crate) category: Option<String>,
    pub(crate) active: Option<bool>,
    pub(crate) ip: Option<String>,
    pub(crate) place: Option<String>,
}

/// 2025-01-30T00:00:00Z, so that the documents reach into three months.
const START: i64 = 1_738_195_200_000;
const HOUR: i64 = 3_600_000;

/// Values are multiples of a quarter, so that sums are exact in every order.
pub(crate) fn doc(n: u32) -> Doc {
    let i = i64::from(n);
    Doc {
        price: (!n.is_multiple_of(7)).then(|| f64::from(n * 37 % 101) * 0.25 - 3.0),
        qty: (!n.is_multiple_of(5)).then_some(i * 13 % 23),
        ts: (!n.is_multiple_of(11)).then_some(START + i * i % 1400 * HOUR),
        category: (!n.is_multiple_of(6)).then(|| format!("c{:02}", n * n % 17)),
        active: (!n.is_multiple_of(4)).then_some(n.is_multiple_of(3)),
        ip: (!n.is_multiple_of(9)).then(|| format!("10.0.{}.{}", n % 3, n * 7 % 50)),
        place: (!n.is_multiple_of(8)).then(|| {
            let quarters = |v: u32| f64::from(v) * 0.25;
            format!(
                "{},{}",
                quarters(n * 29 % 90) - 10.0,
                quarters(n * 31 % 120) + 20.0
            )
        }),
    }
}

/// What a segment knows of the fields.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Fields {
    All,
    /// The numbers are whole in this index.
    WholePrice,
    /// The quantities are keywords in this index.
    TextQty,
    None,
}

pub(crate) fn segment(seed: u128, docs: &[Doc], fields: Fields) -> Segment {
    let count = docs.len() as u32;
    let entry = |id: u32, name: &str, kind: &str| FieldInfoEntry {
        field_id: id,
        name: name.to_owned(),
        field_type: kind.to_owned(),
        indexed: false,
        stored: false,
        doc_values: true,
        multi_valued: false,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    };
    let mut infos = Vec::new();
    let mut values = DocValuesSectionWriter::new(count).expect("doc values");
    if fields != Fields::None {
        let whole = fields == Fields::WholePrice;
        let text_qty = fields == Fields::TextQty;
        infos = vec![
            entry(1, "price", if whole { "long" } else { "double" }),
            entry(2, "qty", if text_qty { "keyword" } else { "long" }),
            entry(3, "ts", "date"),
            entry(4, "category", "keyword"),
            entry(5, "active", "boolean"),
            entry(6, "ip", "ip"),
            entry(7, "place", "geo_point"),
        ];
        let prices: Vec<Option<f64>> = docs.iter().map(|d| d.price).collect();
        if whole {
            let prices: Vec<Option<i64>> =
                prices.iter().map(|p| p.map(|p| p.trunc() as i64)).collect();
            values
                .add_i64_column(FieldId::new(1), &prices)
                .expect("price");
        } else {
            values
                .add_f64_column(FieldId::new(1), &prices)
                .expect("price");
        }
        let qty: Vec<Option<i64>> = docs.iter().map(|d| d.qty).collect();
        if text_qty {
            let names: Vec<Option<String>> = qty.iter().map(|q| q.map(|q| q.to_string())).collect();
            let names: Vec<Option<&[u8]>> = names
                .iter()
                .map(|q| q.as_deref().map(str::as_bytes))
                .collect();
            values
                .add_sorted_keyword_column(FieldId::new(2), &names)
                .expect("qty");
        } else {
            values.add_i64_column(FieldId::new(2), &qty).expect("qty");
        }
        let ts: Vec<Option<i64>> = docs.iter().map(|d| d.ts).collect();
        values
            .add_date_millis_column(FieldId::new(3), &ts)
            .expect("ts");
        let text = |of: fn(&Doc) -> Option<&str>| -> Vec<Option<&[u8]>> {
            docs.iter().map(|d| of(d).map(str::as_bytes)).collect()
        };
        values
            .add_sorted_keyword_column(FieldId::new(4), &text(|d| d.category.as_deref()))
            .expect("category");
        let active: Vec<Option<bool>> = docs.iter().map(|d| d.active).collect();
        values
            .add_bool_column(FieldId::new(5), &active)
            .expect("active");
        values
            .add_sorted_keyword_column(FieldId::new(6), &text(|d| d.ip.as_deref()))
            .expect("ip");
        values
            .add_sorted_keyword_column(FieldId::new(7), &text(|d| d.place.as_deref()))
            .expect("place");
    }
    let ulid = SegmentUlid::from_bytes(seed.to_le_bytes());
    let mut writer = QsegWriter::new(ulid, count).expect("segment");
    writer
        .add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: infos,
        })
        .expect("fields");
    let (bytes, _) = values.finish().expect("doc values");
    writer
        .add_section(SectionKind::DocValues, bytes)
        .expect("doc values");
    if fields != Fields::None && !docs.is_empty() {
        let mut stored = StoredFieldsWriter::with_defaults();
        for doc in docs {
            let source = format!(
                r#"{{"category":"{}","qty":{}}}"#,
                doc.category.as_deref().unwrap_or("none"),
                doc.qty.unwrap_or(-1)
            );
            stored.append_raw_utf8(source.as_bytes()).expect("source");
        }
        writer
            .add_section(SectionKind::StoredFields, stored.finish().expect("sources"))
            .expect("sources");
    }
    let (raw, _) = writer.into_bytes().expect("segment");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("reader"))
}

/// Three indices with documents, one without the fields and one whose segment is empty.
fn indices() -> Vec<Segment> {
    let docs: Vec<Doc> = (1..=300).map(doc).collect();
    vec![
        segment(1, &docs[..70], Fields::All),
        segment(2, &docs[70..210], Fields::All),
        segment(3, &docs[210..], Fields::All),
        segment(4, &docs[..9], Fields::None),
        segment(5, &[], Fields::All),
    ]
}

pub(crate) fn names(count: usize) -> Vec<String> {
    (0..count).map(|i| format!("index-{i}")).collect()
}

pub(crate) fn one_node(
    tree: &AggTree,
    segments: &[Segment],
    sec: &SecurityContext,
) -> BTreeMap<String, AggResult> {
    let owners: Vec<usize> = (0..segments.len()).collect();
    execute_aggs_per_index(
        tree,
        segments,
        sec,
        None,
        None,
        &owners,
        &names(segments.len()),
        None,
        |_, _| 1.0,
    )
    .expect("one node")
}

/// The part of the indices `at`, after a way over the wire.
fn part(tree: &AggTree, segments: &[Segment], at: &[usize]) -> PartialAggs {
    part_for(tree, segments, at, &SecurityContext::unrestricted())
}

/// The same for a reader with rules for documents and fields.
pub(crate) fn part_for(
    tree: &AggTree,
    segments: &[Segment],
    at: &[usize],
    sec: &SecurityContext,
) -> PartialAggs {
    let own: Vec<Segment> = at.iter().map(|&i| Arc::clone(&segments[i])).collect();
    let partial = execute_partial(
        tree,
        &own,
        sec,
        None,
        None,
        at,
        &names(segments.len()),
        None,
        |_, _| 1.0,
    )
    .expect("partial");
    let bytes = partial.to_bytes();
    let read = PartialAggs::from_bytes(&bytes).expect("read");
    assert_eq!(read.to_bytes(), bytes, "the bytes give the same part again");
    read
}

pub(crate) fn several_nodes(
    tree: &AggTree,
    segments: &[Segment],
    nodes: &[&[usize]],
    sec: &SecurityContext,
) -> BTreeMap<String, AggResult> {
    let parts = nodes
        .iter()
        .map(|at| part_for(tree, segments, at, sec))
        .collect();
    let merged = reduce(parts, tree, None).expect("reduce");
    finalize(merged, tree, None, None).expect("finalize")
}

/// Compares the results of one node with those of several ones, for each aggregation of `json`.
pub(crate) fn assert_same_results(json: &str, segments: &[Segment]) {
    assert_same_results_for(json, segments, &SecurityContext::unrestricted());
}

/// The same for a reader with rules for documents and fields.
pub(crate) fn assert_same_results_for(json: &str, segments: &[Segment], sec: &SecurityContext) {
    let tree = parse_aggs(json).expect("parse");
    let expected = one_node(&tree, segments, sec);
    let mut different = Vec::new();
    let all: Vec<usize> = (0..segments.len()).collect();
    let singles: Vec<&[usize]> = all.chunks(1).collect();
    let pairs: Vec<&[usize]> = all.chunks(2).collect();
    for nodes in [vec![all.as_slice()], singles, pairs] {
        let found = several_nodes(&tree, segments, &nodes, sec);
        for (name, result) in &expected {
            // As text, because a value that is not a number is not equal to itself.
            let found = format!("{:#?}", found.get(name));
            let expected = format!("{:#?}", Some(result));
            let at = found
                .lines()
                .zip(expected.lines())
                .position(|(f, e)| f != e);
            if found != expected {
                let near = |text: &str| -> Vec<String> {
                    let from = at.unwrap_or(0).saturating_sub(8);
                    text.lines()
                        .skip(from)
                        .take(16)
                        .map(str::to_owned)
                        .collect()
                };
                different.push(format!(
                    "[{name}] over the nodes {nodes:?}: {:#?} instead of {:#?}",
                    near(&found),
                    near(&expected)
                ));
            }
        }
        assert_eq!(found.len(), expected.len());
    }
    assert!(different.is_empty(), "{}", different.join("\n"));
    // Merging the first two parts before the others changes nothing.
    let mut parts: Vec<PartialAggs> = all
        .chunks(1)
        .map(|at| part_for(&tree, segments, at, sec))
        .collect();
    let rest = parts.split_off(2);
    let first = reduce(parts, &tree, None).expect("reduce");
    let rest = reduce(rest, &tree, None).expect("reduce");
    let merged = reduce(vec![first, rest], &tree, None).expect("reduce");
    let found = finalize(merged, &tree, None, None).expect("finalize");
    assert_eq!(format!("{found:#?}"), format!("{expected:#?}"));
}

#[test]
fn metrics_and_single_buckets_of_parts_are_those_of_one_node() {
    let metrics = r#"
        "avg": { "avg": { "field": "price" } },
        "avg_missing": { "avg": { "field": "price", "missing": 2 } },
        "sum": { "sum": { "field": "price", "format": "0.00" } },
        "sum_nothing": { "sum": { "field": "nothing" } },
        "min_date": { "min": { "field": "ts" } },
        "max": { "max": { "field": "qty" } },
        "max_nothing": { "max": { "field": "nothing" } },
        "count": { "value_count": { "field": "category" } },
        "stats": { "stats": { "field": "price" } },
        "stats_bool": { "stats": { "field": "active" } },
        "extended": { "extended_stats": { "field": "price", "sigma": 3 } },
        "extended_nothing": { "extended_stats": { "field": "nothing" } },
        "weighted": { "weighted_avg": { "value": { "field": "price" }, "weight": { "field": "qty" } } },
        "distinct": { "cardinality": { "field": "category" } },
        "distinct_dense": { "cardinality": { "field": "price", "precision_threshold": 20 } },
        "percentiles": { "percentiles": { "field": "price" } },
        "percentiles_date": { "percentiles": { "field": "ts", "keyed": false } },
        "percentiles_hdr": { "percentiles": { "field": "qty", "hdr": { "number_of_significant_value_digits": 3 } } },
        "ranks": { "percentile_ranks": { "field": "price", "values": [0, 5, 10] } },
        "ranks_hdr": { "percentile_ranks": { "field": "qty", "values": [3, 7], "hdr": {} } },
        "script": { "sum": { "script": "doc['qty'].size() == 0 ? 0 : doc['qty'].value * 2" } }"#;
    let json = format!(
        r#"{{ {metrics},
        "filter": {{ "filter": {{ "term": {{ "category": "c04" }} }}, "aggs": {{ {metrics} }} }},
        "filter_nothing": {{ "filter": {{ "term": {{ "category": "none" }} }}, "aggs": {{ {metrics} }} }},
        "filters": {{ "filters": {{ "other_bucket_key": "rest", "filters": {{
            "low": {{ "range": {{ "qty": {{ "lt": 5 }} }} }},
            "high": {{ "range": {{ "qty": {{ "gte": 15 }} }} }} }} }}, "aggs": {{ {metrics} }} }},
        "filters_list": {{ "filters": {{ "other_bucket": true, "filters": [
            {{ "term": {{ "category": "c01" }} }}, {{ "match_all": {{}} }} ] }} }},
        "missing": {{ "missing": {{ "field": "price" }}, "aggs": {{ {metrics} }} }},
        "global": {{ "global": {{}}, "aggs": {{ {metrics} }} }},
        "sampler": {{ "sampler": {{ "shard_size": 20 }}, "aggs": {{ {metrics} }} }}
        }}"#
    );
    assert_same_results(&json, &indices());
}

#[test]
fn the_deviation_from_the_median_of_parts_is_that_of_one_node() {
    // Few enough values, so that the digests hold every one of them.
    let docs: Vec<Doc> = (1..=30).map(doc).collect();
    let segments = [
        segment(1, &docs[..10], Fields::All),
        segment(2, &docs[10..20], Fields::All),
        segment(3, &docs[20..], Fields::All),
    ];
    assert_same_results(
        r#"{ "deviation": { "median_absolute_deviation": { "field": "price" } },
             "nothing": { "median_absolute_deviation": { "field": "nothing" } } }"#,
        &segments,
    );
}

/// Numbers whose sum depends on the compensation: a part must send it with its sum.
#[test]
fn the_sum_of_parts_keeps_its_compensation() {
    let docs: Vec<Doc> = (0..30)
        .map(|n| Doc {
            price: Some(if n % 10 == 0 { 1e16 } else { 0.7 }),
            ..doc(1)
        })
        .collect();
    let segments = [
        segment(1, &docs[..10], Fields::All),
        segment(2, &docs[10..20], Fields::All),
        segment(3, &docs[20..], Fields::All),
    ];
    assert_same_results(r#"{ "sum": { "sum": { "field": "price" } } }"#, &segments);
}

#[test]
fn damaged_bytes_are_refused_without_a_panic() {
    let tree = parse_aggs(EVERYTHING).expect("parse");
    let segments = indices();
    let bytes = part(&tree, &segments, &[0, 1]).to_bytes();
    let use_it = |bytes: &[u8]| {
        if let Ok(read) = PartialAggs::from_bytes(bytes)
            && let Ok(merged) = reduce(vec![read.clone(), read], &tree, None)
        {
            // What is wrong only in its values may give a result or an error.
            let _ = finalize(merged, &tree, None, None);
        }
    };
    assert!(PartialAggs::from_bytes(&[]).is_err());
    let mut newer = bytes.clone();
    newer[0] += 1;
    assert!(PartialAggs::from_bytes(&newer).is_err(), "unknown version");
    let step = (bytes.len() / 500).max(1);
    for len in (0..bytes.len()).step_by(step) {
        assert!(
            PartialAggs::from_bytes(&bytes[..len]).is_err(),
            "cut at {len}"
        );
    }
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..2_000 {
        let mut copy = bytes.clone();
        for _ in 0..=random() % 3 {
            let at = random() as usize % copy.len();
            copy[at] = random() as u8;
        }
        use_it(&copy);
    }
}

/// The kinds of `terms`, histograms and ranges, with orders, limits, empty buckets and pipelines.
const BUCKETS: &str = r#"
    "terms": { "terms": { "field": "category" }, "aggs": { "avg": { "avg": { "field": "price" } },
        "days": { "date_histogram": { "field": "ts", "calendar_interval": "month" } } } },
    "terms_cut": { "terms": { "field": "category", "size": 3, "show_term_doc_count_error": true },
        "aggs": { "ips": { "terms": { "field": "ip", "size": 200 } } } },
    "terms_by_key": { "terms": { "field": "category", "size": 4, "order": { "_key": "desc" } } },
    "terms_by_value": { "terms": { "field": "category", "size": 4, "order": [ { "mean": "desc" }, { "_key": "asc" } ] },
        "aggs": { "mean": { "avg": { "field": "price" } } } },
    "terms_rarest": { "terms": { "field": "category", "order": { "_count": "asc" } } },
    "terms_missing": { "terms": { "field": "category", "missing": "none" } },
    "terms_zero": { "terms": { "field": "category", "min_doc_count": 0, "size": 50 } },
    "terms_many_docs": { "terms": { "field": "category", "min_doc_count": 20 } },
    "terms_long": { "terms": { "field": "qty", "size": 50 } },
    "terms_long_missing": { "terms": { "field": "qty", "size": 50, "missing": 7 } },
    "terms_format": { "terms": { "field": "qty", "size": 50, "format": "0.0" } },
    "terms_double": { "terms": { "field": "price", "size": 200 }, "aggs": { "max": { "max": { "field": "qty" } } } },
    "terms_date": { "terms": { "field": "ts", "size": 2000 } },
    "terms_bool": { "terms": { "field": "active" } },
    "terms_ip": { "terms": { "field": "ip", "size": 200 } },
    "terms_nothing": { "terms": { "field": "nothing" } },
    "histogram": { "histogram": { "field": "price", "interval": 2.5 }, "aggs": { "sum": { "sum": { "field": "qty" } } } },
    "histogram_offset": { "histogram": { "field": "qty", "interval": 10, "offset": 3, "min_doc_count": 1, "keyed": true } },
    "histogram_wide": { "histogram": { "field": "qty", "interval": 5, "extended_bounds": { "min": -12, "max": 41 } },
        "aggs": { "stats": { "stats": { "field": "price" } }, "names": { "terms": { "field": "category" } } } },
    "histogram_hard": { "histogram": { "field": "qty", "interval": 5, "hard_bounds": { "min": 5, "max": 14 } } },
    "histogram_order": { "histogram": { "field": "qty", "interval": 4, "order": { "mean": "desc" } },
        "aggs": { "mean": { "avg": { "field": "price" } } } },
    "histogram_nothing": { "histogram": { "field": "nothing", "interval": 1, "extended_bounds": { "min": 0, "max": 3 } } },
    "days": { "date_histogram": { "field": "ts", "fixed_interval": "1d" }, "aggs": { "sum": { "sum": { "field": "price" } },
        "all": { "cumulative_sum": { "buckets_path": "sum" } }, "change": { "derivative": { "buckets_path": "sum" } } } },
    "weeks": { "date_histogram": { "field": "ts", "calendar_interval": "week", "time_zone": "Europe/Istanbul",
        "offset": "+6h", "keyed": true, "format": "yyyy-MM-dd" } },
    "months": { "date_histogram": { "field": "ts", "calendar_interval": "month",
        "extended_bounds": { "min": "2024-11-15", "max": "2025-08-02" } } },
    "days_hard": { "date_histogram": { "field": "ts", "calendar_interval": "day", "min_doc_count": 3,
        "hard_bounds": { "min": "2025-02-01", "max": "2025-02-20" }, "order": { "_count": "desc" } } },
    "range": { "range": { "field": "price", "ranges": [ { "to": 5 }, { "from": 5, "to": 10, "key": "mid" }, { "from": 8 } ] },
        "aggs": { "names": { "terms": { "field": "category" } } } },
    "range_keyed": { "range": { "field": "price", "keyed": true, "ranges": [ { "to": 5 }, { "from": 500 } ] } },
    "date_range": { "date_range": { "field": "ts", "format": "yyyy-MM-dd", "ranges": [ { "to": "2025-02-10" }, { "from": "2025-02-10" } ] } },
    "ip_range": { "ip_range": { "field": "ip", "ranges": [ { "to": "10.0.1.0" }, { "mask": "10.0.1.0/24" } ] },
        "aggs": { "avg": { "avg": { "field": "price" } } } },
    "best_day": { "max_bucket": { "buckets_path": "days>sum" } }"#;

#[test]
fn buckets_of_parts_are_those_of_one_node() {
    let json = format!(
        r#"{{ {BUCKETS}, "filter": {{ "filter": {{ "range": {{ "qty": {{ "gte": 4 }} }} }}, "aggs": {{ {BUCKETS} }} }} }}"#
    );
    assert_same_results(&json, &indices());
}

pub(crate) fn categories(counts: &[(&str, usize)]) -> Vec<Doc> {
    counts
        .iter()
        .flat_map(|&(name, count)| std::iter::repeat_n(name, count))
        .map(|name| Doc {
            category: Some(name.to_owned()),
            ..doc(1)
        })
        .collect()
}

/// Three shards whose terms do not all fit into `shard_size`. The expected numbers follow from
/// the rules of a reduce over shards: a shard that sent as many terms as it may has dropped
/// terms with at most the documents of its last one.
#[test]
fn terms_that_shards_cut_have_the_error_bounds_of_a_reduce() {
    let shards: [&[(&str, usize)]; 3] = [
        &[
            ("A", 25),
            ("B", 18),
            ("C", 6),
            ("D", 3),
            ("E", 2),
            ("F", 2),
            ("G", 2),
            ("H", 2),
            ("I", 1),
            ("J", 1),
        ],
        &[
            ("A", 30),
            ("B", 25),
            ("F", 17),
            ("Z", 16),
            ("G", 15),
            ("H", 14),
            ("I", 10),
            ("Q", 6),
            ("J", 6),
            ("C", 4),
        ],
        &[
            ("A", 45),
            ("C", 44),
            ("Z", 36),
            ("G", 30),
            ("E", 29),
            ("H", 28),
            ("Q", 2),
            ("D", 1),
        ],
    ];
    let segments: Vec<Segment> = shards
        .iter()
        .enumerate()
        .map(|(i, counts)| segment(i as u128 + 1, &categories(counts), Fields::All))
        .collect();
    let json = r#"{ "t": { "terms": { "field": "category", "size": 5, "shard_size": 5,
        "show_term_doc_count_error": true } } }"#;
    let tree = parse_aggs(json).expect("parse");
    let found = several_nodes(
        &tree,
        &segments,
        &[&[0], &[1], &[2]],
        &SecurityContext::unrestricted(),
    );
    let Some(AggResult::Terms(terms)) = found.get("t") else {
        panic!("no terms");
    };
    let shown: Vec<(String, u64, Option<i64>)> = terms
        .buckets
        .iter()
        .map(|b| {
            (
                b.key.as_filter_string().into_owned(),
                b.doc_count,
                b.doc_count_error_upper_bound,
            )
        })
        .collect();
    let expected = [
        ("A", 100, 0),
        ("Z", 52, 2),
        ("C", 50, 15),
        ("G", 45, 2),
        ("B", 43, 29),
    ]
    .map(|(name, count, error)| (name.to_owned(), count, Some(error)));
    assert_eq!(shown, expected);
    assert_eq!(terms.doc_count_error_upper_bound, 2 + 15 + 29);
    assert_eq!(terms.sum_other_doc_count, 420 - 290);
    assert_same_results(json, &segments);
}

#[test]
fn whole_numbers_of_one_part_meet_the_fractions_of_another() {
    let docs: Vec<Doc> = (1..=200).map(doc).collect();
    let segments = [
        segment(1, &docs[..100], Fields::WholePrice),
        segment(2, &docs[100..], Fields::All),
        segment(3, &docs[..5], Fields::None),
    ];
    assert_same_results(
        r#"{ "avg": { "avg": { "field": "price" } }, "h": { "histogram": { "field": "price", "interval": 3 } } }"#,
        &segments,
    );
    let tree =
        parse_aggs(r#"{ "t": { "terms": { "field": "price", "size": 500, "missing": "4" } } }"#)
            .expect("parse");
    let mut expected: BTreeMap<String, u64> = BTreeMap::new();
    let prices = docs[..100]
        .iter()
        .map(|d| d.price.map_or(4.0, f64::trunc))
        .chain(docs[100..].iter().map(|d| d.price.unwrap_or(4.0)))
        .chain([4.0; 5]);
    for price in prices {
        // Zero has no sign once it came through a whole number.
        *expected.entry((price + 0.0).to_string()).or_default() += 1;
    }
    let found = several_nodes(
        &tree,
        &segments,
        &[&[0], &[1], &[2]],
        &SecurityContext::unrestricted(),
    );
    let Some(AggResult::Terms(terms)) = found.get("t") else {
        panic!("no terms");
    };
    let shown: BTreeMap<String, u64> = terms
        .buckets
        .iter()
        .map(|b| match b.key {
            BucketKey::Float(v) => (v.to_string(), b.doc_count),
            _ => panic!("{:?} is not a double", b.key),
        })
        .collect();
    assert_eq!(shown, expected);
}

#[test]
fn text_and_numbers_under_one_name_are_refused() {
    let numbers = segment(1, &[doc(1), doc(2)], Fields::All);
    let text = segment(2, &[doc(1), doc(2)], Fields::TextQty);
    let tree = parse_aggs(r#"{ "t": { "terms": { "field": "qty" } } }"#).expect("parse");
    let segments = [numbers, text];
    let parts = vec![part(&tree, &segments, &[0]), part(&tree, &segments, &[1])];
    let error = reduce(parts, &tree, None)
        .expect_err("two types")
        .to_string();
    assert!(error.contains("two different types"), "{error}");
}

/// A term takes about 15 bytes, and one with an average about 35.
#[test]
fn a_part_with_many_terms_stays_small() {
    let docs: Vec<Doc> = (0..10_000)
        .map(|n| Doc {
            category: Some(format!("term-{n:05}")),
            ..doc(n)
        })
        .collect();
    let segments = [segment(1, &docs, Fields::All)];
    let size = |json: &str| {
        part(&parse_aggs(json).expect("parse"), &segments, &[0])
            .to_bytes()
            .len()
    };
    let plain = size(r#"{ "t": { "terms": { "field": "category", "size": 10000 } } }"#);
    let with_avg = size(
        r#"{ "t": { "terms": { "field": "category", "size": 10000 }, "aggs": { "a": { "avg": { "field": "price" } } } } }"#,
    );
    assert!(plain < 200_000, "{plain}");
    assert!(with_avg < 450_000, "{with_avg}");
}

/// The kinds that need more than one key or whose buckets depend on all documents.
const OTHERS: &str = r#"
    "multi": { "multi_terms": { "size": 200, "terms": [ { "field": "category" }, { "field": "active" }, { "field": "qty" } ] },
        "aggs": { "avg": { "avg": { "field": "price" } } } },
    "multi_missing": { "multi_terms": { "size": 4, "shard_size": 100, "terms": [ { "field": "category", "missing": "none" }, { "field": "active" } ] } },
    "multi_by_value": { "multi_terms": { "size": 5, "shard_size": 100, "order": { "mean": "desc" }, "terms": [ { "field": "category" }, { "field": "active" } ] },
        "aggs": { "mean": { "avg": { "field": "price" } } } },
    "multi_date": { "multi_terms": { "size": 500, "terms": [ { "field": "ts" }, { "field": "active" } ] } },
    "rare": { "rare_terms": { "field": "ip", "max_doc_count": 2 }, "aggs": { "avg": { "avg": { "field": "price" } } } },
    "rare_numbers": { "rare_terms": { "field": "qty", "max_doc_count": 9 } },
    "rare_nothing": { "rare_terms": { "field": "nothing" } },
    "pages": { "composite": { "size": 7, "sources": [ { "name": { "terms": { "field": "category" } } },
        { "step": { "histogram": { "field": "qty", "interval": 5 } } } ] }, "aggs": { "sum": { "sum": { "field": "price" } } } },
    "pages_after": { "composite": { "size": 6, "after": { "day": "2025-02-10", "name": "c04" }, "sources": [
        { "day": { "date_histogram": { "field": "ts", "calendar_interval": "day", "format": "yyyy-MM-dd", "order": "desc" } } },
        { "name": { "terms": { "field": "category", "missing_bucket": true } } } ] } },
    "pages_all": { "composite": { "size": 500, "sources": [ { "price": { "terms": { "field": "price", "order": "desc" } } } ] } },
    "hashes": { "geohash_grid": { "field": "place", "precision": 3 }, "aggs": { "avg": { "avg": { "field": "price" } } } },
    "hashes_cut": { "geohash_grid": { "field": "place", "precision": 2, "size": 3 } },
    "tiles": { "geotile_grid": { "field": "place", "precision": 6 } },
    "hexes": { "geohex_grid": { "field": "place", "precision": 2 } },
    "distance": { "geo_distance": { "field": "place", "origin": "0,35", "unit": "km", "ranges": [ { "to": 500 }, { "from": 500, "to": 900 }, { "from": 900 } ] },
        "aggs": { "names": { "terms": { "field": "category" } } } },
    "bounds": { "geo_bounds": { "field": "place" } },
    "bounds_nothing": { "geo_bounds": { "field": "nothing" } },
    "centre": { "geo_centroid": { "field": "place" } },
    "auto": { "auto_date_histogram": { "field": "ts", "buckets": 10 }, "aggs": { "sum": { "sum": { "field": "price" } } } },
    "auto_many": { "auto_date_histogram": { "field": "ts", "buckets": 70, "time_zone": "Europe/Istanbul", "format": "yyyy-MM-dd HH:mm" } },
    "auto_nothing": { "auto_date_histogram": { "field": "nothing", "buckets": 5 } },
    "matrix": { "adjacency_matrix": { "filters": { "low": { "range": { "qty": { "lt": 9 } } },
        "yes": { "term": { "active": true } }, "c04": { "term": { "category": "c04" } } } },
        "aggs": { "avg": { "avg": { "field": "price" } } } },
    "diverse": { "diversified_sampler": { "field": "category", "shard_size": 15, "max_docs_per_value": 2 },
        "aggs": { "names": { "terms": { "field": "category" } } } },
    "hits": { "top_hits": { "from": 1, "size": 6, "sort": [ { "price": "desc" }, { "ts": "asc" } ], "_source": [ "category" ],
        "docvalue_fields": [ "qty" ] } },
    "hits_by_score": { "top_hits": { "size": 4 } },
    "best": { "top_metrics": { "size": 3, "metrics": [ { "field": "price" }, { "field": "category" } ], "sort": { "ts": "desc" } } },
    "script": { "scripted_metric": { "init_script": "state.total = 0; state.names = []",
        "map_script": "if (doc['qty'].size() != 0) { state.total += doc['qty'].value }",
        "combine_script": "return state.total",
        "reduce_script": "long all = 0; for (s in states) { if (s != null) { all += s } } return all" } },
    "names_with_hits": { "terms": { "field": "category", "size": 4 }, "aggs": {
        "hits": { "top_hits": { "size": 2, "sort": { "price": "asc" } } },
        "centre": { "geo_centroid": { "field": "place" } },
        "rare": { "rare_terms": { "field": "qty" } } } }"#;

#[test]
fn other_kinds_of_parts_are_those_of_one_node() {
    let json = format!(
        r#"{{ {OTHERS}, "filter": {{ "filter": {{ "range": {{ "qty": {{ "gte": 4 }} }} }}, "aggs": {{ {OTHERS} }} }} }}"#
    );
    assert_same_results(&json, &indices());
}

/// Every value of the foreground is in each part that has the field: a part does not send the
/// background of a term that its foreground lacks.
#[test]
fn significant_terms_of_parts_are_those_of_one_node() {
    let kinds = ["jlh", "chi_square", "mutual_information", "gnd", "percentage"].map(|kind| {
        format!(
            r#""{kind}": {{ "significant_terms": {{ "field": "active", "min_doc_count": 1, "{kind}": {{}} }},
                "aggs": {{ "avg": {{ "avg": {{ "field": "price" }} }} }} }},"#
        )
    });
    let json = format!(
        r#"{{ "some": {{ "filter": {{ "range": {{ "qty": {{ "gte": 12 }} }} }}, "aggs": {{ {}
            "filtered": {{ "significant_terms": {{ "field": "active", "min_doc_count": 1,
                "background_filter": {{ "range": {{ "qty": {{ "gte": 6 }} }} }} }} }},
            "nothing": {{ "significant_terms": {{ "field": "nothing" }} }} }} }} }}"#,
        kinds.concat()
    );
    assert_same_results(&json, &indices());
}

/// One node refuses a sort on a field that none of its indices has.
#[test]
fn a_sort_on_a_field_that_no_part_has_is_refused() {
    let tree =
        parse_aggs(r#"{ "h": { "top_hits": { "sort": { "nothing": "asc" } } } }"#).expect("parse");
    let segments = indices();
    let parts = vec![
        part(&tree, &segments, &[0]),
        part(&tree, &segments, &[3, 4]),
    ];
    let merged = reduce(parts, &tree, None).expect("reduce");
    let error = finalize(merged, &tree, None, None)
        .expect_err("no field")
        .to_string();
    assert!(error.contains("No mapping found for [nothing]"), "{error}");
}

#[test]
fn a_term_that_is_rare_only_in_each_part_is_not_rare() {
    let segments = [
        segment(1, &categories(&[("a", 1), ("b", 1), ("c", 4)]), Fields::All),
        segment(2, &categories(&[("a", 1), ("c", 1), ("d", 1)]), Fields::All),
    ];
    let tree =
        parse_aggs(r#"{ "r": { "rare_terms": { "field": "category", "max_doc_count": 1 } } }"#)
            .expect("parse");
    let found = several_nodes(
        &tree,
        &segments,
        &[&[0], &[1]],
        &SecurityContext::unrestricted(),
    );
    let Some(AggResult::RareTerms(rare)) = found.get("r") else {
        panic!("no rare terms");
    };
    let names: Vec<_> = rare
        .buckets
        .iter()
        .map(|b| b.key.as_filter_string())
        .collect();
    assert_eq!(names, ["b", "d"]);
}

/// The moments of pairs of indices are rounded in another order, so only the parts of single
/// indices give the last bit of one node.
#[test]
fn matrix_stats_of_parts_are_those_of_one_node() {
    let tree = parse_aggs(r#"{ "m": { "matrix_stats": { "fields": [ "price", "qty" ] } } }"#)
        .expect("parse");
    let segments = indices();
    let expected = one_node(&tree, &segments, &SecurityContext::unrestricted());
    let found = several_nodes(
        &tree,
        &segments,
        &[&[0], &[1], &[2], &[3], &[4]],
        &SecurityContext::unrestricted(),
    );
    assert_eq!(format!("{found:#?}"), format!("{expected:#?}"));
}

/// Clusters that lie far apart, so that every part finds the same ones.
#[test]
fn clusters_of_parts_are_those_of_one_node() {
    let docs: Vec<Doc> = (0..90)
        .map(|n| Doc {
            price: Some(f64::from(n % 3) * 1000.0 + f64::from(n * 7 % 5) * 0.25),
            ..doc(n)
        })
        .collect();
    let segments = [
        segment(1, &docs[..30], Fields::All),
        segment(2, &docs[30..60], Fields::All),
        segment(3, &docs[60..], Fields::All),
        segment(4, &docs[..3], Fields::None),
    ];
    assert_same_results(
        r#"{ "v": { "variable_width_histogram": { "field": "price", "buckets": 3 },
            "aggs": { "names": { "terms": { "field": "category" } }, "sum": { "sum": { "field": "qty" } } } } }"#,
        &segments,
    );
}

#[test]
fn vwh_reduces_each_shard_before_combining_parts() {
    let docs: Vec<Vec<Doc>> = (0..6)
        .map(|shard| {
            (shard..180)
                .step_by(6)
                .map(|n| Doc {
                    price: Some(f64::from(n)),
                    ..doc(n)
                })
                .collect()
        })
        .collect();
    let segments: Vec<Segment> = docs
        .iter()
        .enumerate()
        .map(|(i, list)| segment(10 + i as u128, list, Fields::All))
        .collect();
    let tree = parse_aggs(
        r#"{ "v": { "variable_width_histogram": { "field": "price", "buckets": 4 } } }"#,
    )
    .expect("parse");
    let found = several_nodes(
        &tree,
        &segments,
        &[&[0], &[1], &[2], &[3], &[4], &[5]],
        &SecurityContext::unrestricted(),
    );
    let counts = |res: &BTreeMap<String, AggResult>| -> Vec<u64> {
        match &res["v"] {
            AggResult::Metric(quorix_agg::MetricResult::VariableWidthHistogram(h)) => {
                h.buckets.iter().map(|b| b.doc_count).collect()
            }
            other => panic!("unexpected result: {other:?}"),
        }
    };
    assert_eq!(counts(&found), vec![48, 48, 48, 36]);
    let single = one_node(&tree, &segments, &SecurityContext::unrestricted());
    assert_ne!(counts(&single), counts(&found));
}

/// One aggregation of every group, for the test of the bytes.
const EVERYTHING: &str = r#"{
    "stats": { "extended_stats": { "field": "price" } },
    "distinct": { "cardinality": { "field": "category" } },
    "distinct_dense": { "cardinality": { "field": "price", "precision_threshold": 20 } },
    "percentiles": { "percentiles": { "field": "price" } },
    "percentiles_hdr": { "percentiles": { "field": "qty", "hdr": { "number_of_significant_value_digits": 1 } } },
    "deviation": { "median_absolute_deviation": { "field": "price" } },
    "filters": { "filters": { "filters": [ { "match_all": {} }, { "term": { "category": "c01" } } ] },
        "aggs": { "avg": { "avg": { "field": "price" } } } },
    "terms": { "terms": { "field": "category", "shard_size": 5, "size": 5 }, "aggs": { "h": { "histogram": { "field": "price", "interval": 5 } } } },
    "numbers": { "terms": { "field": "price", "missing": 1 } },
    "days": { "date_histogram": { "field": "ts", "calendar_interval": "week" } },
    "range": { "range": { "field": "price", "ranges": [ { "to": 5 }, { "from": 5 } ] } },
    "multi": { "multi_terms": { "terms": [ { "field": "category" }, { "field": "ts" } ] } },
    "rare": { "rare_terms": { "field": "ip", "max_doc_count": 1 } },
    "significant": { "significant_terms": { "field": "category", "min_doc_count": 1 } },
    "pages": { "composite": { "sources": [ { "name": { "terms": { "field": "category", "missing_bucket": true } } },
        { "day": { "date_histogram": { "field": "ts", "calendar_interval": "day", "format": "yyyy-MM-dd" } } } ] } },
    "tiles": { "geotile_grid": { "field": "place", "precision": 4 } },
    "bounds": { "geo_bounds": { "field": "place" } },
    "centre": { "geo_centroid": { "field": "place" } },
    "moments": { "matrix_stats": { "fields": [ "price", "qty" ] } },
    "auto": { "auto_date_histogram": { "field": "ts", "buckets": 10 } },
    "clusters": { "variable_width_histogram": { "field": "price", "buckets": 4 } },
    "hits": { "top_hits": { "size": 3, "sort": { "price": "desc" } } },
    "best": { "top_metrics": { "metrics": { "field": "price" }, "sort": { "ts": "desc" } } },
    "script": { "scripted_metric": { "init_script": "state.names = []",
        "map_script": "state.names.add(doc['qty'].size() == 0 ? null : doc['qty'].value)",
        "combine_script": "return state", "reduce_script": "return states.size()" } }
}"#;
