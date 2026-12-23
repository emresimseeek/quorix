//! Integration tests for `scripted_metric`, `bucket_script`, `bucket_selector`,
//! `moving_fn` custom Painless script, and `script` value sources on `sum`/`terms`/`histogram`.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use quorix_agg::{
    AggKind, AggResult, AggSpec, AggTree, BucketScriptSpec, BucketSelectorSpec, FieldMetricSpec,
    GapPolicy, HistogramResult, MetricAggSpec, MetricResult, ScriptedMetricSpec, TermsAggSpec,
    TermsResult, eval_bucket_script_value, eval_bucket_selector_keep, eval_moving_fn_custom_script,
    execute_aggs, execute_script_histogram_agg, execute_scripted_metric_agg,
};
use quorix_common::{FieldId, SecurityContext, SegmentUlid};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader,
};
use quorix_query::{ScriptParam, ScriptSpec, SelectionMask};

fn ulid_from_seed(seed: u64) -> SegmentUlid {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&seed.to_be_bytes());
    bytes[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(bytes)
}

fn build_numeric_segment(seed: u64, values: &[f64], cats: &[&str]) -> Arc<dyn SegmentReader> {
    let doc_count = values.len() as u32;
    let mut qseg = QsegWriter::new(ulid_from_seed(seed), doc_count).expect("QsegWriter::new");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "price".to_owned(),
                field_type: "double".to_owned(),
                multi_valued: false,
                indexed: false,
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
                name: "category".to_owned(),
                field_type: "keyword".to_owned(),
                multi_valued: false,
                indexed: false,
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
    qseg.add_field_infos(&field_infos).expect("field_infos");

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv writer");
    let prices: Vec<Option<f64>> = values.iter().map(|&v| Some(v)).collect();
    dv.add_f64_column(FieldId::new(1), &prices).expect("prices");

    let cat_rows: Vec<Option<&[u8]>> = cats.iter().map(|c| Some(c.as_bytes())).collect();
    dv.add_sorted_keyword_column(FieldId::new(2), &cat_rows)
        .expect("cats");

    let (dv_bytes, _) = dv.finish().expect("finish dv");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("add dv");

    let (bytes, _) = qseg.into_bytes().expect("into_bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open_bytes"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("from_qseg"))
}

fn fill_all(count: u32) -> impl FnMut(usize, u32, &mut SelectionMask) {
    move |_seg_idx, base, mask| {
        let rem = count.saturating_sub(base).min(1024);
        for rel in 0..rem {
            mask.set(rel as usize);
        }
    }
}

#[test]
fn scripted_metric_runs_init_map_combine_reduce() {
    let seg1 = build_numeric_segment(20_310, &[10.0, 20.0, 30.0], &["a", "b", "a"]);
    let seg2 = build_numeric_segment(20_311, &[5.0, 15.0], &["a", "b"]);
    let spec = ScriptedMetricSpec {
        init_script: Some(ScriptSpec::painless("state.total = 0.0;")),
        map_script: ScriptSpec::painless("state.total += doc['price'].value;"),
        combine_script: ScriptSpec::painless("return state.total;"),
        reduce_script: ScriptSpec::painless(
            "def sum = 0.0; for (def s : states) { sum += s; } return sum;",
        ),
        params: BTreeMap::new(),
    };
    let result = execute_scripted_metric_agg(
        &spec,
        &[seg1, seg2],
        &SecurityContext::unrestricted(),
        quorix_agg::AggContext::default(),
        fill_all(3),
    )
    .expect("scripted_metric");
    let val = result.as_f64().expect("numeric reduced value");
    assert!((val - 80.0).abs() < 1e-9, "got {val}");
}

#[test]
fn bucket_script_and_bucket_selector_evaluate_and_filter() {
    let bs_spec = BucketScriptSpec {
        buckets_path: BTreeMap::from([
            ("sales".to_owned(), "total_sales".to_owned()),
            ("cost".to_owned(), "total_cost".to_owned()),
        ]),
        script: ScriptSpec::painless("sales - cost"),
        gap_policy: GapPolicy::Skip,
        format: None,
    };
    let mut vars = BTreeMap::new();
    vars.insert("sales".to_owned(), Some(120.0));
    vars.insert("cost".to_owned(), Some(45.0));
    assert_eq!(
        eval_bucket_script_value(&bs_spec, &vars).expect("bucket_script"),
        Some(75.0)
    );

    vars.insert("cost".to_owned(), None);
    assert_eq!(
        eval_bucket_script_value(&bs_spec, &vars).expect("gap skip"),
        None
    );

    let bs_zero = BucketScriptSpec {
        gap_policy: GapPolicy::InsertZeros,
        ..bs_spec
    };
    assert_eq!(
        eval_bucket_script_value(&bs_zero, &vars).expect("gap zero"),
        Some(120.0)
    );

    let sel_spec = BucketSelectorSpec {
        buckets_path: BTreeMap::from([("profit".to_owned(), "profit".to_owned())]),
        script: ScriptSpec::painless("profit > 50.0"),
        gap_policy: GapPolicy::Skip,
    };
    let keep = eval_bucket_selector_keep(
        &sel_spec,
        &BTreeMap::from([("profit".to_owned(), Some(75.0))]),
    )
    .expect("keep");
    let drop_it = eval_bucket_selector_keep(
        &sel_spec,
        &BTreeMap::from([("profit".to_owned(), Some(10.0))]),
    )
    .expect("drop");
    assert!(keep);
    assert!(!drop_it);
}

#[test]
fn moving_fn_custom_script_executes() {
    let script = ScriptSpec::painless("def s = 0.0; for (def v : values) { s += v; } return s;");
    let val = eval_moving_fn_custom_script(&script, &[1.0, 2.0, 3.0, 4.0]).expect("moving_fn");
    assert_eq!(val, Some(10.0));
}

#[test]
fn script_value_source_on_sum_terms_and_histogram() {
    let seg = build_numeric_segment(20_312, &[10.0, 20.0, 30.0, 40.0], &["x", "x", "y", "z"]);

    let mut tree = AggTree::new();
    let mut sum_spec = FieldMetricSpec::new("price");
    sum_spec.script = Some(
        ScriptSpec::painless("doc['price'].value * params.mult")
            .with_param("mult", ScriptParam::Float(2.0)),
    );
    tree.insert(
        "double_sum",
        AggSpec {
            kind: AggKind::Metric(MetricAggSpec::Sum(sum_spec)),
            sub_aggs: AggTree::new(),
            value_sources: Vec::new(),
            meta: None,
        },
    );

    let mut terms_spec = TermsAggSpec::new("category");
    terms_spec.script = Some(ScriptSpec::painless("doc['category'].value + '_s'"));
    tree.insert(
        "cat_script",
        AggSpec {
            kind: AggKind::Terms(terms_spec),
            sub_aggs: AggTree::new(),
            value_sources: Vec::new(),
            meta: None,
        },
    );

    let results = execute_aggs(
        &tree,
        &[Arc::clone(&seg)],
        &SecurityContext::unrestricted(),
        None,
    )
    .expect("execute_aggs");

    match results.get("double_sum").expect("double_sum") {
        AggResult::Metric(MetricResult::Single { value, .. }) => {
            assert_eq!(*value, Some(200.0));
        }
        other => panic!("unexpected sum result: {other:?}"),
    }

    match results.get("cat_script").expect("cat_script") {
        AggResult::Terms(TermsResult { buckets, .. }) => {
            assert_eq!(buckets.len(), 3);
            assert_eq!(buckets[0].doc_count, 2);
        }
        other => panic!("unexpected terms result: {other:?}"),
    }

    let hist = execute_script_histogram_agg(
        &ScriptSpec::painless("doc['price'].value"),
        20.0,
        0.0,
        1,
        &[seg],
        &SecurityContext::unrestricted(),
        quorix_agg::AggContext::default(),
        fill_all(4),
    )
    .expect("script histogram");
    match hist {
        HistogramResult::Unkeyed { buckets } => {
            assert_eq!(buckets.len(), 3);
            assert_eq!(buckets[0].doc_count, 1); // [0, 20) -> 10
            assert_eq!(buckets[1].doc_count, 2); // [20, 40) -> 20, 30
            assert_eq!(buckets[2].doc_count, 1); // [40, 60) -> 40
        }
        other => panic!("unexpected histogram: {other:?}"),
    }
}
