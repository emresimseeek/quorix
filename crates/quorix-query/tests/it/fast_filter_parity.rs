//! Gap G7: randomized parity test comparing `PreparedShardPlan::segment_match_bitset`
//! (`fast_filter_set`) and `fast_filter_count` (`fast_query_count`) against full window
//! evaluation (`eval_segment_windows`) across sparse BKD fields, deletions, DLS, `bool`
//! combinations, `unsigned_long`, `scaled_float`, `-0.0`/`+0.0`, and `date_nanos`.

#![deny(unsafe_code)]

use std::sync::Arc;

use quorix_common::{
    BitsetView, CancellationToken, DlsFilter, FieldId, FixedBitset, SecurityContext, SegmentUlid,
};
use quorix_index::{
    BkdSectionWriter, DlsBitsetProvider, DocValuesSectionWriter, FieldInfoEntry, FieldInfosProto,
    LiveDocs, QsegReader, QsegSegmentReader, QsegWriter, SectionKind, SegmentReader,
};
use quorix_query::{
    AnalyzerRegistry, BoolQuery, PreparedShardPlan, Query, QueryExecOptions, RangeBound,
    RangeQuery, RangeRelation, RangeValue, TermQuery, TermValue,
};

struct StaticDls(Arc<FixedBitset>);

impl DlsBitsetProvider for StaticDls {
    fn dls_bitset(&self, _: SegmentUlid, _: &SecurityContext) -> Option<Arc<FixedBitset>> {
        Some(Arc::clone(&self.0))
    }
}

fn ulid(seed: u64) -> SegmentUlid {
    let mut b = [0u8; 16];
    b[..8].copy_from_slice(&seed.to_be_bytes());
    b[8..].copy_from_slice(&seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_be_bytes());
    SegmentUlid::from_bytes(b)
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn build_mixed_segment(
    seed: u64,
    doc_count: u32,
    deleted: &[u32],
    dls_hidden: &[u32],
) -> Arc<dyn SegmentReader> {
    let mut rng = seed.wrapping_mul(0xA24B_AED4_963E_E407) | 1;
    let mut qseg = QsegWriter::new(ulid(seed), doc_count).expect("QsegWriter::new");
    let field_infos = FieldInfosProto {
        schema_version: 1,
        fields: vec![
            FieldInfoEntry {
                field_id: 1,
                name: "u64f".to_owned(),
                field_type: "unsigned_long".to_owned(),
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
                name: "f64f".to_owned(),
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
                field_id: 3,
                name: "scaled".to_owned(),
                field_type: "scaled_float".to_owned(),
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
                field_id: 4,
                name: "dnanos".to_owned(),
                field_type: "date_nanos".to_owned(),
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
    qseg.add_field_infos(&field_infos).expect("field infos");

    let u64_choices = [
        0_u64,
        1,
        42,
        i64::MAX as u64,
        (i64::MAX as u64) + 1,
        u64::MAX,
    ];
    let f64_choices = [-10.0_f64, -0.0, 0.0, 0.5, 1.5, 100.0];
    let scaled_choices = [-500_i64, -10, 0, 10, 250, 1000];
    let nanos_choices = [
        -1_000_000_000_i64,
        0,
        1,
        1_000_000_000,
        1_700_000_000_123_456_789,
    ];

    let mut u64_col = Vec::with_capacity(doc_count as usize);
    let mut f64_col = Vec::with_capacity(doc_count as usize);
    let mut sc_col = Vec::with_capacity(doc_count as usize);
    let mut ns_col = Vec::with_capacity(doc_count as usize);
    let mut u64_pts = Vec::new();
    let mut f64_pts = Vec::new();
    let mut sc_pts = Vec::new();
    let mut ns_pts = Vec::new();

    for d in 0..doc_count {
        let u = if next_u64(&mut rng).is_multiple_of(3) {
            None
        } else {
            let v = u64_choices[(next_u64(&mut rng) as usize) % u64_choices.len()];
            u64_pts.push((d, v));
            Some(v)
        };
        let f = if next_u64(&mut rng).is_multiple_of(3) {
            None
        } else {
            let v = f64_choices[(next_u64(&mut rng) as usize) % f64_choices.len()];
            f64_pts.push((d, v));
            Some(v)
        };
        let sc = if next_u64(&mut rng).is_multiple_of(3) {
            None
        } else {
            let v = scaled_choices[(next_u64(&mut rng) as usize) % scaled_choices.len()];
            sc_pts.push((d, v));
            Some(v)
        };
        let ns = if next_u64(&mut rng).is_multiple_of(3) {
            None
        } else {
            let v = nanos_choices[(next_u64(&mut rng) as usize) % nanos_choices.len()];
            ns_pts.push((d, v));
            Some(v)
        };
        u64_col.push(u);
        f64_col.push(f);
        sc_col.push(sc);
        ns_col.push(ns);
    }

    let mut dv = DocValuesSectionWriter::new(doc_count).expect("dv");
    dv.add_u64_column(FieldId::new(1), &u64_col)
        .expect("u64 dv");
    dv.add_f64_column(FieldId::new(2), &f64_col)
        .expect("f64 dv");
    dv.add_i64_column(FieldId::new(3), &sc_col).expect("sc dv");
    dv.add_i64_column(FieldId::new(4), &ns_col).expect("ns dv");
    dv.write_to_qseg(&mut qseg).expect("write dv");

    let mut bkd = BkdSectionWriter::with_max_points_in_leaf(32).expect("bkd");
    bkd.add_u64_field(FieldId::new(1), &u64_pts)
        .expect("u64 bkd");
    bkd.add_f64_field(FieldId::new(2), &f64_pts)
        .expect("f64 bkd");
    bkd.add_i64_field(FieldId::new(3), &sc_pts).expect("sc bkd");
    bkd.add_i64_field(FieldId::new(4), &ns_pts).expect("ns bkd");
    qseg.add_section(SectionKind::BkdPoints, bkd.finish().expect("bkd finish"))
        .expect("bkd section");

    let (bytes, _) = qseg.into_bytes().expect("qseg finish");
    let reader = Arc::new(QsegReader::open_bytes(bytes).expect("open"));
    let mut live = LiveDocs::new_all_live(reader.segment_ulid(), doc_count).expect("live");
    for &d in deleted {
        if d < doc_count {
            live.delete(d).expect("delete");
        }
    }
    let dls = if dls_hidden.is_empty() {
        None
    } else {
        let mut allowed = FixedBitset::new_all_set(doc_count);
        for &d in dls_hidden {
            if d < doc_count {
                allowed.clear(d);
            }
        }
        Some(Arc::new(StaticDls(Arc::new(allowed))) as Arc<dyn DlsBitsetProvider>)
    };
    let mut seg = QsegSegmentReader::from_qseg(reader, Some(Arc::new(live)), None).expect("seg");
    if let Some(dls) = dls {
        seg = seg.with_dls_provider(Some(dls));
    }
    Arc::new(seg)
}

fn random_leaf(rng: &mut u64) -> Query {
    match next_u64(rng) % 8 {
        0 => {
            let vals = [
                0_u64,
                1,
                42,
                i64::MAX as u64,
                (i64::MAX as u64) + 1,
                u64::MAX,
            ];
            let a = vals[(next_u64(rng) as usize) % vals.len()];
            let b = vals[(next_u64(rng) as usize) % vals.len()];
            let (lo, hi) = (a.min(b), a.max(b));
            Query::Range(RangeQuery {
                field: "u64f".to_owned(),
                lower: if next_u64(rng).is_multiple_of(2) {
                    RangeBound::Included(RangeValue::Uint(lo))
                } else {
                    RangeBound::Excluded(RangeValue::Uint(lo))
                },
                upper: if next_u64(rng).is_multiple_of(2) {
                    RangeBound::Included(RangeValue::Uint(hi))
                } else {
                    RangeBound::Excluded(RangeValue::Uint(hi))
                },
                boost: 1.0,
                relation: RangeRelation::Intersects,
            })
        }
        1 => {
            let vals = [0_u64, 42, (i64::MAX as u64) + 1, u64::MAX];
            Query::Term(TermQuery {
                field: "u64f".to_owned(),
                value: TermValue::Uint(vals[(next_u64(rng) as usize) % vals.len()]),
                doc_freq: None,
                boost: 1.0,
            })
        }
        2 => {
            let vals = [-10.0_f64, -0.0, 0.0, 0.5, 1.5, 100.0];
            let a = vals[(next_u64(rng) as usize) % vals.len()];
            let b = vals[(next_u64(rng) as usize) % vals.len()];
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            Query::Range(RangeQuery {
                field: "f64f".to_owned(),
                lower: if next_u64(rng).is_multiple_of(2) {
                    RangeBound::Included(RangeValue::Float(lo))
                } else {
                    RangeBound::Excluded(RangeValue::Float(lo))
                },
                upper: if next_u64(rng).is_multiple_of(2) {
                    RangeBound::Included(RangeValue::Float(hi))
                } else {
                    RangeBound::Excluded(RangeValue::Float(hi))
                },
                boost: 1.0,
                relation: RangeRelation::Intersects,
            })
        }
        3 => {
            let vals = [-0.0_f64, 0.0, 0.5, 100.0];
            Query::Term(TermQuery {
                field: "f64f".to_owned(),
                value: TermValue::Float(vals[(next_u64(rng) as usize) % vals.len()]),
                doc_freq: None,
                boost: 1.0,
            })
        }
        4 => {
            let vals = [-500_i64, -10, 0, 10, 250, 1000];
            let a = vals[(next_u64(rng) as usize) % vals.len()];
            let b = vals[(next_u64(rng) as usize) % vals.len()];
            let (lo, hi) = (a.min(b), a.max(b));
            Query::Range(RangeQuery {
                field: "scaled".to_owned(),
                lower: RangeBound::Included(RangeValue::Int(lo)),
                upper: RangeBound::Included(RangeValue::Int(hi)),
                boost: 1.0,
                relation: RangeRelation::Intersects,
            })
        }
        5 => {
            let vals = [-10_i64, 0, 250, 1000];
            Query::Term(TermQuery {
                field: "scaled".to_owned(),
                value: TermValue::Int(vals[(next_u64(rng) as usize) % vals.len()]),
                doc_freq: None,
                boost: 1.0,
            })
        }
        6 => {
            let vals = [
                -1_000_000_000_i64,
                0,
                1,
                1_000_000_000,
                1_700_000_000_123_456_789,
            ];
            let a = vals[(next_u64(rng) as usize) % vals.len()];
            let b = vals[(next_u64(rng) as usize) % vals.len()];
            let (lo, hi) = (a.min(b), a.max(b));
            Query::Range(RangeQuery {
                field: "dnanos".to_owned(),
                lower: if next_u64(rng).is_multiple_of(2) {
                    RangeBound::Included(RangeValue::Int(lo))
                } else {
                    RangeBound::Excluded(RangeValue::Int(lo))
                },
                upper: if next_u64(rng).is_multiple_of(2) {
                    RangeBound::Included(RangeValue::Int(hi))
                } else {
                    RangeBound::Excluded(RangeValue::Int(hi))
                },
                boost: 1.0,
                relation: RangeRelation::Intersects,
            })
        }
        _ => {
            let vals = [0_i64, 1, 1_700_000_000_123_456_789];
            Query::Term(TermQuery {
                field: "dnanos".to_owned(),
                value: TermValue::Int(vals[(next_u64(rng) as usize) % vals.len()]),
                doc_freq: None,
                boost: 1.0,
            })
        }
    }
}

#[test]
fn fast_filter_set_and_count_match_window_eval() {
    let analyzers = AnalyzerRegistry::with_builtins();
    let doc_count = 1500_u32;
    let deleted: Vec<u32> = (0..doc_count).filter(|d| d % 13 == 0).collect();
    let dls_hidden: Vec<u32> = (0..doc_count).filter(|d| d % 19 == 0).collect();

    let seg_configs = [
        (
            "live",
            build_mixed_segment(9101, doc_count, &[], &[]),
            SecurityContext::unrestricted(),
        ),
        (
            "deleted",
            build_mixed_segment(9102, doc_count, &deleted, &[]),
            SecurityContext::unrestricted(),
        ),
        (
            "dls",
            build_mixed_segment(9103, doc_count, &deleted, &dls_hidden),
            SecurityContext::unrestricted().with_dls(DlsFilter::Predicate {
                expr_hash: 42,
                raw_query_json: r#"{"term":{"scaled":0}}"#.into(),
                has_user_substitution: false,
            }),
        ),
    ];

    let mut rng = 0x5eed_9700_0001_u64;
    for (name, seg, sec) in &seg_configs {
        let seg_ref: &dyn SegmentReader = seg.as_ref();
        for case in 0..120_u32 {
            let query = match case % 4 {
                0 => random_leaf(&mut rng),
                _ => Query::Bool(BoolQuery {
                    filter: (0..(next_u64(&mut rng) % 3) + 1)
                        .map(|_| random_leaf(&mut rng))
                        .collect(),
                    must: (0..(next_u64(&mut rng) % 2))
                        .map(|_| random_leaf(&mut rng))
                        .collect(),
                    must_not: (0..(next_u64(&mut rng) % 2))
                        .map(|_| random_leaf(&mut rng))
                        .collect(),
                    ..BoolQuery::default()
                }),
            };
            let plan = PreparedShardPlan::prepare(
                &query,
                &[seg_ref],
                sec,
                &analyzers,
                QueryExecOptions::default(),
            )
            .expect("prepare");

            let mut window_bits = FixedBitset::new_empty(doc_count);
            let cancel = CancellationToken::new();
            plan.eval_segment_windows(
                seg_ref,
                sec,
                &analyzers,
                false,
                Some(&cancel),
                |base, mask, _| {
                    for local in 0..1024_u32 {
                        let doc = base + local;
                        if doc < doc_count && mask.is_set(local as usize) {
                            window_bits.set(doc);
                        }
                    }
                    Ok(())
                },
            )
            .expect("eval windows");

            if let Some(fast_bits) = plan.segment_match_bitset(seg_ref, sec).expect("fast bits") {
                for d in 0..doc_count {
                    assert_eq!(
                        fast_bits.contains(d),
                        window_bits.contains(d),
                        "seg={name} case={case} doc={d}: fast_bits != window_bits for {query:?}"
                    );
                }
            }
            if let Some(fast_cnt) = plan.fast_filter_count(seg_ref, sec).expect("fast count") {
                assert_eq!(
                    fast_cnt,
                    u64::from(window_bits.count_ones()),
                    "seg={name} case={case}: fast_count != window_count for {query:?}"
                );
            }
        }
    }
}
