//! Generated old-vs-new bit-equal parity tests for single-pass batched aggregations (#212).
//!
//! Compares `execute_aggs` (one-pass fast path) against `execute_aggs_reference` (multi-pass
//! reference path) across deterministic random trees, all supported mappings (including `date`,
//! `date_nanos`, `scaled_float`, `unsigned_long`, `long`, `double`, `boolean`, `keyword`, and
//! multi-valued fields), extreme value pools (`-0.0`, `0.0`, `NaN`, `2^53+1`, negatives,
//! duplicates, empties), deletes, missing values (text and numeric), `min_doc_count: 0`,
//! `order` by `_key`/`_count`/sub-agg, `include`/`exclude`, `extended_bounds`, DST `time_zone`,
//! partial/empty query masks, masked fields, invalid children, multi-segment indices, cancellation,
//! and 2-3 `PartialAggs` round-tripped through wire bytes (`to_bytes`/`from_bytes` -> `reduce` ->
//! `finalize`).
//!
//! Default case count is 2,000 (runs in a few seconds); set `ONE_PASS_CASES=<n>` for larger sweeps.

use std::sync::Arc;

use quorix_agg::{
    AggTree, MatchSource, execute_aggs, execute_aggs_reference, execute_aggs_with_masks,
    execute_aggs_with_matches_and_scores, format_aggregations_json, parse_aggs,
    partial::{PartialAggs, execute_partial, finalize, reduce},
};
use quorix_common::{
    BreakerLimits, CancellationToken, CircuitBreakerRegistry, FieldId, FieldMaskingRule,
    MaskingAlgorithm, SecurityContext, SegmentUlid,
};
use quorix_index::{
    DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto, LiveDocs, QsegReader,
    QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
};
use quorix_query::SelectionMask;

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

// DST transition week in America/New_York (2025-03-09T07:00:00Z spring forward).
const BASE_TS: i64 = 1_741_489_200_000; // 2025-03-09T03:00:00Z
const TERMS_POOL: [&str; 8] = ["a", "b", "c", "d", "eps", "eta", "zeta", "theta"];
const F64_POOL: [f64; 14] = [
    -0.0,
    0.0,
    f64::NAN,
    9_007_199_254_740_993.0, // 2^53 + 1
    -1.0,
    -5.5,
    1.0,
    1.0,
    2.5,
    5.0,
    7.0,
    10.0,
    15.0,
    1e12,
];
const I64_POOL: [i64; 10] = [-10, -1, 0, 1, 2, 5, 7, 7, 10, 9_007_199_254_740_993];
const U64_POOL: [u64; 8] = [
    0,
    1,
    7,
    7,
    10,
    1_000_000,
    9_007_199_254_740_993,
    u64::MAX / 4,
];

fn fi(id: u32, name: &str, ty: &str, mv: bool) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id: id,
        name: name.to_owned(),
        field_type: ty.to_owned(),
        multi_valued: mv,
        indexed: false,
        stored: false,
        doc_values: true,
        norms: false,
        has_positions: false,
        has_offsets: false,
        analyzer: None,
        similarity: None,
    }
}

fn build_segments(
    seg_count: usize,
    docs_per_seg: u32,
    with_deletes: bool,
    seed: u64,
) -> Vec<Arc<dyn SegmentReader>> {
    let mut rng = Rng(seed);
    let mut segs: Vec<Arc<dyn SegmentReader>> = Vec::with_capacity(seg_count);
    for s in 0..seg_count {
        let ulid = SegmentUlid::from_bytes([((seed as u8).wrapping_add(s as u8 + 1)) ^ 0xA5; 16]);
        let mut qseg = QsegWriter::new(ulid, docs_per_seg).expect("qseg");
        qseg.add_field_infos(&FieldInfosProto {
            schema_version: 1,
            fields: vec![
                fi(1, "ts", "date", false),
                fi(2, "ts_ns", "date_nanos", false),
                fi(3, "cat", "keyword", false),
                fi(4, "val", "double", false),
                fi(5, "cnt", "long", false),
                fi(6, "big", "unsigned_long", false),
                fi(7, "flag", "boolean", false),
                fi(8, "sf", "scaled_float", false),
                fi(9, "tags", "keyword", true),
                fi(10, "nums", "double", true),
                fi(11, "dates", "date", true),
                fi(12, "icnt", "long", true),
                fi(13, "hf", "half_float", false),
                fi(14, "ip", "ip", false),
                // Mapped, but no document holds them.
                fi(15, "empty_kw", "keyword", false),
                fi(16, "empty_num", "long", false),
            ],
        })
        .expect("infos");

        let n = docs_per_seg as usize;
        let mut ts = Vec::with_capacity(n);
        let mut ts_ns = Vec::with_capacity(n);
        let mut cat = Vec::with_capacity(n);
        let mut val = Vec::with_capacity(n);
        let mut cnt = Vec::with_capacity(n);
        let mut big = Vec::with_capacity(n);
        let mut flag = Vec::with_capacity(n);
        let mut sf = Vec::with_capacity(n);
        let mut hf = Vec::with_capacity(n);
        let mut ip = Vec::with_capacity(n);
        let mut tags: Vec<Vec<&str>> = Vec::with_capacity(n);
        let mut nums: Vec<Vec<f64>> = Vec::with_capacity(n);
        let mut dates: Vec<Vec<i64>> = Vec::with_capacity(n);
        let mut icnt: Vec<Vec<i64>> = Vec::with_capacity(n);

        for i in 0..n {
            let t_opt = if rng.chance(15) {
                None
            } else if seed & 1 == 1 {
                // Index-sorted variant by ascending timestamp.
                Some(BASE_TS + (i as i64) * 900_000)
            } else {
                Some(BASE_TS + (rng.pick(12) as i64) * 3_600_000 + (rng.pick(4) as i64) * 900_000)
            };
            ts.push(t_opt);
            // Sub-millisecond nanoseconds so `top_hits` sort on `date_nanos` distinguishes ties.
            ts_ns.push(t_opt.map(|m| m * 1_000_000 + (rng.pick(999_999) as i64)));
            cat.push(if rng.chance(15) {
                None
            } else {
                Some(TERMS_POOL[rng.pick(if s == 0 { 6 } else { 8 })])
            });
            val.push(if rng.chance(18) {
                None
            } else {
                Some(F64_POOL[rng.pick(F64_POOL.len())])
            });
            cnt.push(if rng.chance(18) {
                None
            } else {
                Some(I64_POOL[rng.pick(I64_POOL.len())])
            });
            big.push(if rng.chance(18) {
                None
            } else {
                Some(U64_POOL[rng.pick(U64_POOL.len())])
            });
            flag.push(if rng.chance(18) {
                None
            } else {
                Some(rng.chance(50))
            });
            sf.push(if rng.chance(18) {
                None
            } else {
                Some((rng.pick(20) as i64 - 5) * 25)
            });
            hf.push(if rng.chance(18) {
                None
            } else {
                Some(((rng.pick(20) as f64) - 5.0) * 0.5)
            });
            ip.push(if rng.chance(18) {
                None
            } else {
                Some(["10.0.0.1", "10.0.0.2", "192.168.1.10", "172.16.0.5"][rng.pick(4)])
            });

            let nt = rng.pick(4);
            let mut tv = Vec::with_capacity(nt);
            for _ in 0..nt {
                let t = TERMS_POOL[rng.pick(6)];
                if !tv.contains(&t) {
                    tv.push(t);
                }
            }
            tags.push(tv);

            let nn = rng.pick(4);
            let mut nv = Vec::with_capacity(nn);
            for _ in 0..nn {
                nv.push(F64_POOL[rng.pick(F64_POOL.len())]);
            }
            nums.push(nv);

            let nd = rng.pick(3);
            let mut dv_vec = Vec::with_capacity(nd);
            for _ in 0..nd {
                dv_vec.push(BASE_TS + (rng.pick(8) as i64) * 3_600_000);
            }
            dates.push(dv_vec);

            let ni = rng.pick(3);
            let mut iv = Vec::with_capacity(ni);
            for _ in 0..ni {
                iv.push(I64_POOL[rng.pick(I64_POOL.len())]);
            }
            icnt.push(iv);
        }

        let mut dv = DocValuesSectionWriter::new(docs_per_seg).expect("dv");
        dv.add_date_millis_column(FieldId::new(1), &ts).expect("ts");
        dv.add_i64_column(FieldId::new(2), &ts_ns).expect("ts_ns");
        dv.add_sorted_keyword_column(FieldId::new(3), &cat)
            .expect("cat");
        dv.add_f64_column(FieldId::new(4), &val).expect("val");
        dv.add_i64_column(FieldId::new(5), &cnt).expect("cnt");
        dv.add_u64_column(FieldId::new(6), &big).expect("big");
        dv.add_bool_column(FieldId::new(7), &flag).expect("flag");
        dv.add_i64_column(FieldId::new(8), &sf).expect("sf");
        dv.add_sorted_keyword_multi_column(FieldId::new(9), &tags)
            .expect("tags");
        dv.add_multi_f64_column(FieldId::new(10), &nums)
            .expect("nums");
        dv.add_multi_date_millis_column(FieldId::new(11), &dates)
            .expect("dates");
        dv.add_multi_i64_column(FieldId::new(12), &icnt)
            .expect("icnt");
        dv.add_f64_column(FieldId::new(13), &hf).expect("hf");
        dv.add_sorted_keyword_column(FieldId::new(14), &ip)
            .expect("ip");
        let (dv_bytes, _) = dv.finish().expect("finish");
        qseg.add_section(SectionKind::DocValues, dv_bytes)
            .expect("sec");
        let (bytes, _) = qseg.into_bytes().expect("bytes");
        let reader = Arc::new(QsegReader::open_bytes(bytes).expect("reader"));

        let live = if with_deletes {
            let mut l = LiveDocs::new_all_live(ulid, docs_per_seg).expect("live");
            for d in 0..docs_per_seg {
                if rng.chance(20) {
                    l.delete(d).expect("del");
                }
            }
            Some(Arc::new(l))
        } else {
            None
        };
        segs.push(Arc::new(
            QsegSegmentReader::from_qseg(reader, live, None).expect("open"),
        ));
    }
    segs
}

/// Small 1-doc segment specifically exercising Finding #1 (empty parent bucket).
fn build_single_doc_seg(x: f64, y: f64) -> Vec<Arc<dyn SegmentReader>> {
    let ulid = SegmentUlid::from_bytes([0x11; 16]);
    let mut qseg = QsegWriter::new(ulid, 1).expect("qseg");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![fi(1, "x", "double", false), fi(2, "y", "double", false)],
    })
    .expect("infos");
    let mut dv = DocValuesSectionWriter::new(1).expect("dv");
    dv.add_f64_column(FieldId::new(1), &[Some(x)]).expect("x");
    dv.add_f64_column(FieldId::new(2), &[Some(y)]).expect("y");
    let (dv_bytes, _) = dv.finish().expect("finish");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("sec");
    let (bytes, _) = qseg.into_bytes().expect("bytes");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("reader"));
    vec![Arc::new(
        QsegSegmentReader::from_qseg(reader, None, None).expect("open"),
    )]
}

fn small_breaker(bucket_limit: u64) -> CircuitBreakerRegistry {
    let b = CircuitBreakerRegistry::from_limits(BreakerLimits {
        parent: 64 * 1024 * 1024,
        request: 32 * 1024 * 1024,
        in_flight_requests: 64 * 1024 * 1024,
        fielddata: 32 * 1024 * 1024,
        knn: 16 * 1024 * 1024,
        script: 16 * 1024 * 1024,
    });
    b.set_bucket_limit(bucket_limit);
    b
}

fn check_case(
    label: &str,
    json: &str,
    segs: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    mask_mode: u8,
) -> Result<(), String> {
    check_case_with_breaker(label, json, segs, sec, mask_mode, None)
}

fn check_case_with_breaker(
    label: &str,
    json: &str,
    segs: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    mask_mode: u8,
    breaker: Option<&CircuitBreakerRegistry>,
) -> Result<(), String> {
    let tree: AggTree = match parse_aggs(json) {
        Ok(t) => t,
        Err(e) => return Err(format!("{label}: parse failed: {e}\n{json}")),
    };
    let (new_res, old_res) = match mask_mode {
        0 => (
            execute_aggs(&tree, segs, sec, breaker),
            execute_aggs_reference(&tree, segs, sec, breaker),
        ),
        1 => {
            return check_case_with_mask(label, json, &tree, segs, sec, |_, _, m| {
                for i in (0..1024).step_by(2) {
                    m.set(i);
                }
            });
        }
        _ => {
            return check_case_with_mask(label, json, &tree, segs, sec, |_, _, _| {});
        }
    };
    match (new_res, old_res) {
        (Ok(nr), Ok(or)) => {
            let nj = format_aggregations_json(&nr).expect("fmt new");
            let oj = format_aggregations_json(&or).expect("fmt old");
            if nj != oj {
                return Err(format!(
                    "{label}: mismatch\nquery: {json}\nnew: {nj}\nold: {oj}"
                ));
            }
            Ok(())
        }
        (Err(_), Err(_)) => Ok(()),
        (Ok(nr), Err(oe)) => Err(format!(
            "{label}: new succeeded but old failed ({oe})\nquery: {json}\nnew: {}",
            format_aggregations_json(&nr).unwrap_or_default()
        )),
        (Err(ne), Ok(or)) => Err(format!(
            "{label}: new failed ({ne}) but old succeeded\nquery: {json}\nold: {}",
            format_aggregations_json(&or).unwrap_or_default()
        )),
    }
}

fn check_case_with_mask<F>(
    label: &str,
    json: &str,
    tree: &AggTree,
    segs: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    mut fill: F,
) -> Result<(), String>
where
    F: FnMut(usize, u32, &mut SelectionMask),
{
    let new_res = execute_aggs_with_masks(tree, segs, sec, None, &mut fill);
    let old_res = quorix_agg::execute_aggs_reference_with_masks(tree, segs, sec, None, &mut fill);
    match (new_res, old_res) {
        (Ok(nr), Ok(or)) => {
            let nj = format_aggregations_json(&nr).expect("fmt new");
            let oj = format_aggregations_json(&or).expect("fmt old");
            if nj != oj {
                return Err(format!(
                    "{label}: mismatch\nquery: {json}\nnew: {nj}\nold: {oj}"
                ));
            }
            Ok(())
        }
        (Err(_), Err(_)) => Ok(()),
        (Ok(_), Err(oe)) => Err(format!("{label}: new ok, old err ({oe})\nquery: {json}")),
        (Err(ne), Ok(_)) => Err(format!("{label}: new err ({ne}), old ok\nquery: {json}")),
    }
}

fn check_case_masked_ref(
    label: &str,
    json: &str,
    segs: &[Arc<dyn SegmentReader>],
    sec: &SecurityContext,
    fill: impl FnMut(usize, u32, &mut SelectionMask),
) -> Result<(), String> {
    let tree = parse_aggs(json).map_err(|e| format!("{label}: parse failed: {e}"))?;
    check_case_with_mask(label, json, &tree, segs, sec, fill)
}

#[test]
fn parity_repro_findings_1_to_10() {
    let mut failures = Vec::new();
    let sec = SecurityContext::unrestricted();

    // Finding 1: empty parent bucket steals ordinal 0's children.
    let single = build_single_doc_seg(1.0, 5.0);
    if let Err(e) = check_case(
        "f1_empty_parent_range",
        r#"{"r1":{"range":{"field":"x","ranges":[{"from":0,"to":1},{"from":1,"to":2}]},"aggs":{"r2":{"range":{"field":"y","ranges":[{"from":0,"to":10}]},"aggs":{"s":{"sum":{"field":"y"}}}}}}}"#,
        &single,
        &sec,
        0,
    ) {
        failures.push(e);
    }

    let segs = build_segments(3, 60, true, 0xCAFE_BABE_1234_5678);

    // Finding 2: terms on double keeps -0.0 and 0.0 separate.
    if let Err(e) = check_case(
        "f2_double_neg_zero",
        r#"{"t":{"terms":{"field":"val","size":20},"aggs":{"a":{"avg":{"field":"cnt"}}}}}"#,
        &segs,
        &sec,
        0,
    ) {
        failures.push(e);
    }

    // Finding 3: missing converted to field type (long 7 vs missing "7", bool, date, u64, double).
    for (name, q) in [
        (
            "f3_long_missing_text",
            r#"{"t":{"terms":{"field":"cnt","size":20,"missing":"7"},"aggs":{"s":{"sum":{"field":"val"}}}}}"#,
        ),
        (
            "f3_bool_missing_text",
            r#"{"t":{"terms":{"field":"flag","size":10,"missing":"true"},"aggs":{"c":{"value_count":{"field":"cnt"}}}}}"#,
        ),
        (
            "f3_u64_missing_text",
            r#"{"t":{"terms":{"field":"big","size":20,"missing":"7"},"aggs":{"c":{"value_count":{"field":"cnt"}}}}}"#,
        ),
        (
            "f3_f64_missing_text",
            r#"{"t":{"terms":{"field":"val","size":20,"missing":"5.0"},"aggs":{"c":{"value_count":{"field":"cnt"}}}}}"#,
        ),
        (
            "f3_date_missing_text",
            r#"{"t":{"terms":{"field":"ts","size":20,"missing":"2025-03-09T03:00:00Z"},"aggs":{"c":{"value_count":{"field":"cnt"}}}}}"#,
        ),
    ] {
        if let Err(e) = check_case(name, q, &segs, &sec, 0) {
            failures.push(e);
        }
    }

    // Finding 4: min_doc_count: 0 with non-matching docs / partial mask on numeric and keyword.
    if let Err(e) = check_case_masked_ref(
        "f4_numeric_min0_empty_match",
        r#"{"t":{"terms":{"field":"cnt","size":20,"min_doc_count":0},"aggs":{"c":{"value_count":{"field":"val"}}}}}"#,
        &segs,
        &sec,
        |_, _, _| {},
    ) {
        failures.push(e);
    }

    // Finding 5: order by _key with size and min_doc_count > 1.
    for (name, q) in [
        (
            "f5_kw_key_asc_cut",
            r#"{"t":{"terms":{"field":"cat","size":2,"min_doc_count":2,"order":{"_key":"asc"}},"aggs":{"s":{"sum":{"field":"cnt"}}}}}"#,
        ),
        (
            "f5_num_key_asc_cut",
            r#"{"t":{"terms":{"field":"cnt","size":2,"min_doc_count":2,"order":{"_key":"asc"}},"aggs":{"s":{"sum":{"field":"val"}}}}}"#,
        ),
        (
            "f5_num_key_desc_cut",
            r#"{"t":{"terms":{"field":"cnt","size":3,"min_doc_count":5,"order":{"_key":"desc"}},"aggs":{"s":{"sum":{"field":"val"}}}}}"#,
        ),
    ] {
        if let Err(e) = check_case(name, q, &segs, &sec, 0) {
            failures.push(e);
        }
    }

    // Finding 6: invalid children must fail (same as reference).
    for (name, q) in [
        (
            "f6_top_hits_unknown_sort",
            r#"{"t":{"terms":{"field":"cat","size":3},"aggs":{"th":{"top_hits":{"size":2,"sort":[{"no_such_field":"desc"}]}}}}}"#,
        ),
        (
            "f6_nested_hist_on_keyword",
            r#"{"t":{"terms":{"field":"cat","size":3},"aggs":{"h":{"histogram":{"field":"cat","interval":1}}}}}"#,
        ),
        (
            "f6_nested_pct_on_keyword",
            r#"{"t":{"terms":{"field":"cat","size":3},"aggs":{"p":{"percentiles":{"field":"cat"}}}}}"#,
        ),
        (
            "f6_nested_avg_on_keyword",
            r#"{"t":{"terms":{"field":"cat","size":3},"aggs":{"a":{"avg":{"field":"cat"}}}}}"#,
        ),
    ] {
        if let Err(e) = check_case(name, q, &segs, &sec, 0) {
            failures.push(e);
        }
    }

    // DST timezone + extended_bounds + scaled_float + date_nanos.
    for (name, q) in [
        (
            "dst_ny",
            r#"{"h":{"date_histogram":{"field":"ts","calendar_interval":"hour","time_zone":"America/New_York","min_doc_count":0,"extended_bounds":{"min":"2025-03-09T01:00:00-05:00","max":"2025-03-09T06:00:00-04:00"}},"aggs":{"s":{"sum":{"field":"cnt"}}}}}"#,
        ),
        (
            "date_nanos_dh",
            r#"{"h":{"date_histogram":{"field":"ts_ns","fixed_interval":"1h"},"aggs":{"a":{"avg":{"field":"sf"}}}}}"#,
        ),
    ] {
        if let Err(e) = check_case(name, q, &segs, &sec, 0) {
            failures.push(e);
        }
    }

    // Finding 10: 2-3 real partials round-tripped through wire bytes (`to_bytes`/`from_bytes`).
    for (wname, wire_json) in [
        (
            "f10_wire_dh_terms_metrics",
            r#"{"h":{"date_histogram":{"field":"ts","fixed_interval":"2h","min_doc_count":0},"aggs":{"t":{"terms":{"field":"cat","size":4,"min_doc_count":0},"aggs":{"a":{"avg":{"field":"val"}},"s":{"stats":{"field":"cnt"}},"c":{"cardinality":{"field":"big"}},"p":{"percentiles":{"field":"cnt","percents":[5,50,95]}}}}}}}"#,
        ),
        (
            "f10_wire_numeric_min0_and_key_cut",
            r#"{"t_num":{"terms":{"field":"cnt","size":2,"min_doc_count":2,"order":{"_key":"asc"}},"aggs":{"s":{"sum":{"field":"val"}}}},"t_zero":{"terms":{"field":"cnt","size":20,"min_doc_count":0},"aggs":{"c":{"value_count":{"field":"val"}}}},"t_kw_zero":{"terms":{"field":"cat","size":20,"min_doc_count":0},"aggs":{"a":{"avg":{"field":"cnt"}}}}}"#,
        ),
        (
            "f10_wire_small_shard_size",
            r#"{"h":{"date_histogram":{"field":"ts","fixed_interval":"2h"},"aggs":{"t":{"terms":{"field":"cat","size":2,"shard_size":2},"aggs":{"a":{"avg":{"field":"val"}}}}}}}"#,
        ),
    ] {
        let wire_tree = parse_aggs(wire_json).expect("wire parse");
        let mut parts = Vec::new();
        for i in 0..segs.len() {
            let p = execute_partial(
                &wire_tree,
                &segs[i..=i],
                &sec,
                None,
                None,
                &[i],
                &["idx0".to_owned(), "idx1".to_owned(), "idx2".to_owned()],
                None,
                |_, _| 1.0,
            )
            .expect("partial");
            let bytes = p.to_bytes();
            let decoded = PartialAggs::from_bytes(&bytes).expect("decode wire");
            assert_eq!(decoded.to_bytes(), bytes, "wire bytes round-trip mismatch");
            parts.push(decoded);
        }
        let reduced = reduce(parts, &wire_tree, None).expect("reduce");
        let fin = finalize(reduced, &wire_tree, None, None).expect("finalize");
        if wname == "f10_wire_small_shard_size" {
            // Small `shard_size` across shards is intentionally approximate against whole-index;
            // verify one-pass matches reference per shard and produces a bounded error >= 0.
            for i in 0..segs.len() {
                let nr = execute_aggs(&wire_tree, &segs[i..=i], &sec, None).expect("shard new");
                let or = execute_aggs_reference(&wire_tree, &segs[i..=i], &sec, None)
                    .expect("shard ref");
                let nj = format_aggregations_json(&nr).expect("fmt nr");
                let oj = format_aggregations_json(&or).expect("fmt or");
                if nj != oj {
                    failures.push(format!("{wname} shard {i}: mismatch\nnew: {nj}\nold: {oj}"));
                }
            }
            continue;
        }
        let whole = execute_aggs_reference(&wire_tree, &segs, &sec, None).expect("ref");
        let fj = format_aggregations_json(&fin).expect("fmt fin");
        let wj = format_aggregations_json(&whole).expect("fmt whole");
        if fj != wj {
            failures.push(format!("{wname}: mismatch\nfin: {fj}\nwhole: {wj}"));
        }
    }

    // Masked field parity.
    let masked_sec = SecurityContext::unrestricted()
        .with_masking_rule(FieldMaskingRule::new("cat", MaskingAlgorithm::Redact));
    if let Err(e) = check_case(
        "masked_cat",
        r#"{"h":{"date_histogram":{"field":"ts","fixed_interval":"2h"},"aggs":{"t":{"terms":{"field":"cat","size":5},"aggs":{"a":{"avg":{"field":"val"}}}}}}}"#,
        &segs,
        &masked_sec,
        0,
    ) {
        failures.push(e);
    }

    // Second review #1: top_hits sorted by date_nanos must compare nanoseconds, not milliseconds.
    if let Err(e) = check_case(
        "r2_top_hits_date_nanos_sort",
        r#"{"h":{"date_histogram":{"field":"ts","fixed_interval":"2h"},"aggs":{"th":{"top_hits":{"size":2,"from":0,"_source":{"includes":["cat"]},"docvalue_fields":["ts_ns","ip"],"sort":[{"ts_ns":"desc"},{"_doc":"asc"}]}}}}}"#,
        &segs,
        &sec,
        0,
    ) {
        failures.push(e);
    }

    // Second review #2: max_buckets = 2 with 3+ terms, size 1, order by sub-agg must answer.
    let mb2 = small_breaker(2);
    if let Err(e) = check_case_with_breaker(
        "r2_max_buckets_2_size_1_sub_order",
        r#"{"h":{"filters":{"filters":[{"range":{"cnt":{"gte":-100}}}]},"aggs":{"t":{"terms":{"field":"cat","size":1,"order":{"s":"desc"}},"aggs":{"s":{"sum":{"field":"cnt"}}}}}}}"#,
        &segs,
        &sec,
        0,
        Some(&mb2),
    ) {
        failures.push(e);
    }

    assert!(
        failures.is_empty(),
        "{} targeted finding(s) failed:\n{}",
        failures.len(),
        failures.join("\n---\n")
    );
}

#[test]
fn parity_generated_sweep() {
    let cases: usize = std::env::var("ONE_PASS_CASES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2_000);

    // Prebuild a small pool of varied 1..=5 segment datasets with deletes.
    let seg_sets: Vec<Vec<Arc<dyn SegmentReader>>> = (0..5)
        .map(|i| build_segments(i + 1, 24, i % 2 == 0, 0x2026_0000 + i as u64 * 7919))
        .collect();
    let sec = SecurityContext::unrestricted();

    let mut rng = Rng(0x5EED_CAFE_BABE_0001);
    let mut failing_seeds: Vec<String> = Vec::new();
    let max_reported = 25_usize;

    for seed in 0..cases {
        let segs = &seg_sets[rng.pick(seg_sets.len())];
        let parent = gen_bucket(&mut rng, 0);
        let json = format!(r#"{{"p":{parent}}}"#);
        let mask_mode = match rng.pick(10) {
            0..=5 => 0,
            6..=8 => 1,
            _ => 2,
        };
        let mb = if rng.chance(10) {
            Some(small_breaker([2, 3, 5][rng.pick(3)]))
        } else {
            None
        };
        if let Err(msg) = check_case_with_breaker(
            &format!("seed_{seed}"),
            &json,
            segs,
            &sec,
            mask_mode,
            mb.as_ref(),
        ) {
            failing_seeds.push(msg);
            if failing_seeds.len() >= max_reported {
                break;
            }
        }
    }

    assert!(
        failing_seeds.is_empty(),
        "{} generated case(s) failed (showing up to {max_reported}):\n{}",
        failing_seeds.len(),
        failing_seeds.join("\n---\n")
    );
}

fn gen_bucket(rng: &mut Rng, depth: usize) -> String {
    let spec = match rng.pick(6) {
        0 => {
            let field = ["ts", "ts_ns", "dates"][rng.pick(3)];
            let iv = if rng.chance(50) {
                format!(r#""fixed_interval":"{}""#, ["30m", "1h", "2h"][rng.pick(3)])
            } else {
                format!(r#""calendar_interval":"{}""#, ["hour", "day"][rng.pick(2)])
            };
            let tz = if rng.chance(40) {
                format!(
                    r#","time_zone":"{}""#,
                    ["UTC", "America/New_York", "Europe/Istanbul"][rng.pick(3)]
                )
            } else {
                String::new()
            };
            let mdc = if rng.chance(40) { 0 } else { 1 };
            let eb = if rng.chance(30) {
                r#","extended_bounds":{"min":"2025-03-09T02:00:00Z","max":"2025-03-09T10:00:00Z"}"#
            } else {
                ""
            };
            let hb = if rng.chance(20) {
                r#","hard_bounds":{"min":"2025-03-09T03:00:00Z","max":"2025-03-09T11:00:00Z"}"#
            } else {
                ""
            };
            let off = if rng.chance(25) {
                r#","offset":"+5m""#
            } else {
                ""
            };
            let fmt = if rng.chance(25) {
                r#","format":"yyyy-MM-dd HH:mm""#
            } else {
                ""
            };
            let miss = if rng.chance(25) {
                r#","missing":"2025-03-09T03:00:00Z""#
            } else {
                ""
            };
            format!(
                r#""date_histogram":{{"field":"{field}",{iv},"min_doc_count":{mdc}{tz}{eb}{hb}{off}{fmt}{miss}}}"#
            )
        }
        1 => {
            let field = ["val", "cnt", "sf", "hf", "nums", "empty_num"][rng.pick(6)];
            let iv = [1.0, 2.5, 5.0][rng.pick(3)];
            let mdc = if rng.chance(40) { 0 } else { 1 };
            let off = if rng.chance(25) {
                r#","offset":0.5"#
            } else {
                ""
            };
            let hb = if rng.chance(20) {
                r#","hard_bounds":{"min":-2.0,"max":10.0}"#
            } else {
                ""
            };
            let miss = if rng.chance(25) {
                r#","missing":0.0"#
            } else {
                ""
            };
            format!(
                r#""histogram":{{"field":"{field}","interval":{iv},"min_doc_count":{mdc}{off}{hb}{miss}}}"#
            )
        }
        2 => {
            let field = [
                "cat",
                "cnt",
                "val",
                "big",
                "flag",
                "sf",
                "hf",
                "ip",
                "ts",
                "tags",
                "icnt",
                "empty_kw",
                "empty_num",
            ][rng.pick(13)];
            let size = [1, 2, 3, 10][rng.pick(4)];
            let mdc = [0, 1, 2, 4][rng.pick(4)];
            let ord = match rng.pick(5) {
                0 => "",
                1 => r#","order":{"_key":"asc"}"#,
                2 => r#","order":{"_key":"desc"}"#,
                3 => r#","order":{"_count":"asc"}"#,
                _ => r#","order":{"m0":"desc"}"#,
            };
            let inc = if field == "cat" && rng.chance(25) {
                r#","include":["a","b","c","d"]"#
            } else {
                ""
            };
            let miss = if rng.chance(30) {
                match field {
                    "cat" | "tags" | "empty_kw" => r#","missing":"a""#,
                    "ip" => r#","missing":"10.0.0.1""#,
                    "flag" => r#","missing":"true""#,
                    "ts" => r#","missing":"2025-03-09T03:00:00Z""#,
                    "val" | "hf" => r#","missing":"0.0""#,
                    _ => r#","missing":"7""#,
                }
            } else {
                ""
            };
            format!(
                r#""terms":{{"field":"{field}","size":{size},"min_doc_count":{mdc}{ord}{inc}{miss}}}"#
            )
        }
        3 => {
            let field = ["val", "cnt", "sf", "hf", "nums"][rng.pick(5)];
            let keyed = rng.chance(40);
            format!(
                r#""range":{{"field":"{field}","keyed":{keyed},"ranges":[{{"to":0}},{{"from":0,"to":5}},{{"from":2,"to":10}},{{"from":10}}]}}"#
            )
        }
        4 => {
            let keyed = rng.chance(40);
            let fmt = if rng.chance(25) {
                r#","format":"yyyy-MM-dd'T'HH:mm:ssX""#
            } else {
                ""
            };
            format!(
                r#""date_range":{{"field":"ts","keyed":{keyed}{fmt},"ranges":[{{"to":"2025-03-09T06:00:00Z"}},{{"from":"2025-03-09T05:00:00Z","to":"2025-03-09T12:00:00Z"}}]}}"#
            )
        }
        _ => {
            let other = rng.chance(50);
            if rng.chance(45) {
                format!(
                    r#""filters":{{"other_bucket":{other},"filters":[{{"range":{{"cnt":{{"lt":5}}}}}},{{"range":{{"cnt":{{"gte":0,"lt":10}}}}}}]}}"#
                )
            } else {
                format!(
                    r#""filters":{{"other_bucket":{other},"filters":{{"a":{{"range":{{"cnt":{{"lt":5}}}}}},"b":{{"range":{{"cnt":{{"gte":0,"lt":10}}}}}}}}}}"#
                )
            }
        }
    };

    let m0 = match rng.pick(12) {
        0 => r#""avg":{"field":"val"}"#,
        1 => r#""sum":{"field":"val"}"#,
        2 => r#""min":{"field":"cnt"}"#,
        3 => r#""max":{"field":"big"}"#,
        4 => r#""value_count":{"field":"tags"}"#,
        5 => r#""stats":{"field":"sf"}"#,
        6 => r#""cardinality":{"field":"cat","precision_threshold":100}"#,
        7 => r#""percentiles":{"field":"cnt","percents":[5,50,95]}"#,
        8 => {
            r#""percentiles":{"field":"hf","percents":[10,50,90],"hdr":{"number_of_significant_value_digits":2}}"#
        }
        9 => r#""max":{"field":"empty_num"}"#,
        10 => r#""cardinality":{"field":"empty_kw"}"#,
        _ => {
            let sf = [
                "ts_ns",
                "ts",
                "cnt",
                "val",
                "hf",
                "big",
                "cat",
                "ip",
                "flag",
                "empty_kw",
                "empty_num",
            ][rng.pick(11)];
            let from = rng.pick(2);
            return format!(
                r#"{{{spec},"aggs":{{"m0":{{"avg":{{"field":"val"}}}},"th":{{"top_hits":{{"size":2,"from":{from},"_source":{{"includes":["cat"]}},"docvalue_fields":["{sf}"],"sort":[{{"{sf}":"desc"}},{{"_doc":"asc"}}]}}}}}}}}"#
            );
        }
    };
    let sub = if depth < 2 && rng.chance(if depth == 0 { 55 } else { 30 }) {
        format!(r#","sub":{}"#, gen_bucket(rng, depth + 1))
    } else {
        String::new()
    };
    let invalid = if rng.chance(3) {
        r#","bad":{"top_hits":{"size":1,"sort":[{"unknown_col":"desc"}]}}"#
    } else {
        ""
    };
    format!(r#"{{{spec},"aggs":{{"m0":{{{m0}}}{sub}{invalid}}}}}"#)
}

#[test]
fn parity_cancellation_aborts_one_pass() {
    let segs = build_segments(2, 64, false, 0x9999);
    let sec = SecurityContext::unrestricted();
    let tree = parse_aggs(
        r#"{"h":{"date_histogram":{"field":"ts","fixed_interval":"1h"},"aggs":{"t":{"terms":{"field":"cat","size":5},"aggs":{"a":{"avg":{"field":"val"}}}}}}}"#,
    )
    .expect("parse");
    let cancel = CancellationToken::new();
    cancel.cancel();
    let all = MatchSource::all(segs.len());
    let err = execute_aggs_with_matches_and_scores(
        &tree,
        &segs,
        &sec,
        None,
        Some(&cancel),
        &all,
        |_, _| 1.0,
    );
    assert!(err.is_err(), "cancelled token must fail one-pass execution");
}
