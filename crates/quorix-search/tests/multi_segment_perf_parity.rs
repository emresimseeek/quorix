//! Multi-segment (8 × 25,000 = 200,000 docs) performance and parity regression tests for
//! parallel query execution, primitive sorted Top-K, and parallel aggregations.

#![deny(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use quorix_agg::{
    AggResult, DateHistogramResult, MetricResult, execute_aggs, execute_aggs_with_masks_and_scores,
    parse_aggs,
};
use quorix_common::{
    CancellationToken, FieldId, PoolConfig, SecurityContext, SegmentUlid, ThreadPoolRegistry,
    ThreadPoolRegistryConfig,
};
use quorix_index::{
    BkdFieldBuilder, BkdKeyKind, BkdSectionWriter, DocValuesSectionWriter, FieldBm25Stats,
    FieldInfoEntry, FieldInfosProto, IndexOptions, NormsWriter, PositionOccurrence,
    PositionsSectionWriter, PostingInput, PostingsSectionWriter, QsegReader, QsegSegmentReader,
    QsegWriter, SectionKind, SegmentReader, TermDictSectionWriter, TermMeta, int_to_byte4,
};
use quorix_query::{
    AnalyzerRegistry, QueryExecOptions, SelectionMask, execute_query_on_shard, parse_query_dsl,
};
use quorix_search::{
    LocalSearchCoordinator, SearchRequest, SortField, SortMissing, SortMode, SortOrder, SortSpec,
    SortValue,
};

const SEGMENTS: usize = 8;
const DOCS: u32 = 25_000;
const TOTAL_DOCS: u32 = SEGMENTS as u32 * DOCS;
const PRICE_MOD: u32 = 10_000;
const BASE_TS: i64 = 1_735_689_600_000; // 2025-01-01T00:00:00Z
const MONTH_DAYS: [i64; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];

const TITLE_FILLERS: &[&str] = &[
    "ceramic", "barista", "brewing", "coffee", "grinder", "latte", "roaster", "crema",
];
const DESC_FILLERS: &[&str] = &[
    "shoes", "runner", "training", "race", "road", "mountain", "gear", "socks",
];

fn title_of(g: u32) -> Vec<&'static str> {
    let mut terms = Vec::with_capacity(5);
    if g.is_multiple_of(3) {
        terms.push("espresso");
    }
    if g.is_multiple_of(5) {
        terms.push("machine");
    }
    if g.is_multiple_of(3) {
        terms.push("pro");
    }
    terms.push(TITLE_FILLERS[(g as usize) % TITLE_FILLERS.len()]);
    terms.push(TITLE_FILLERS[(g as usize + 3) % TITLE_FILLERS.len()]);
    terms
}

fn desc_of(g: u32) -> Vec<&'static str> {
    if g.is_multiple_of(37) {
        vec!["marathon", "trail", "running"]
    } else {
        let base = (g as usize) % DESC_FILLERS.len();
        vec![
            DESC_FILLERS[base],
            DESC_FILLERS[(base + 1) % DESC_FILLERS.len()],
            DESC_FILLERS[(base + 2) % DESC_FILLERS.len()],
        ]
    }
}

fn status_of(g: u32) -> &'static str {
    if g.is_multiple_of(2) {
        "active"
    } else {
        "archived"
    }
}

fn category_of(g: u32) -> &'static str {
    if g % 5 < 2 { "electronics" } else { "other" }
}

fn region_of(g: u32) -> &'static str {
    if g.is_multiple_of(10) {
        "tr-istanbul"
    } else {
        "other"
    }
}

fn price_of(g: u32) -> i64 {
    i64::from((g.wrapping_mul(37)) % PRICE_MOD)
}

fn rating_of(g: u32) -> i64 {
    i64::from((g.wrapping_mul(7)) % 5 + 1)
}

fn stock_of(g: u32) -> i64 {
    i64::from((g.wrapping_mul(13)) % 1_000)
}

fn created_at_of(g: u32) -> i64 {
    let month = (g % 12) as usize;
    let hour = i64::from((g % 24) * 3_600_000);
    BASE_TS + MONTH_DAYS[month] * 86_400_000 + hour
}

fn field_entry(
    fid: u32,
    name: &str,
    field_type: &str,
    indexed: bool,
    dv: bool,
    norms: bool,
    positions: bool,
) -> FieldInfoEntry {
    FieldInfoEntry {
        field_id: fid,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        multi_valued: false,
        indexed,
        doc_values: dv,
        stored: false,
        norms,
        has_positions: positions,
        has_offsets: false,
        analyzer: if field_type == "text" {
            Some("standard".to_owned())
        } else {
            None
        },
        similarity: if field_type == "text" {
            Some("BM25".to_owned())
        } else {
            None
        },
    }
}

fn build_segment(seg_idx: usize) -> Arc<dyn SegmentReader> {
    let base = seg_idx as u32 * DOCS;
    let ulid = SegmentUlid::from_bytes([(seg_idx + 1) as u8; 16]);
    let mut qseg = QsegWriter::new(ulid, DOCS).expect("qseg writer");
    qseg.add_field_infos(&FieldInfosProto {
        schema_version: 1,
        fields: vec![
            field_entry(1, "title", "text", true, false, true, false),
            field_entry(2, "description", "text", true, false, true, true),
            field_entry(3, "status", "keyword", true, false, false, false),
            field_entry(4, "category", "keyword", true, false, false, false),
            field_entry(5, "region", "keyword", true, false, false, false),
            field_entry(6, "price", "long", true, true, false, false),
            field_entry(7, "rating", "long", true, true, false, false),
            field_entry(8, "stock", "long", true, true, false, false),
            field_entry(9, "created_at", "date", false, true, false, false),
        ],
    })
    .expect("field infos");

    let mut title_map: BTreeMap<&'static str, BTreeMap<u32, Vec<u32>>> = BTreeMap::new();
    let mut desc_map: BTreeMap<&'static str, BTreeMap<u32, Vec<u32>>> = BTreeMap::new();
    let mut status_map: BTreeMap<&'static str, Vec<u32>> = BTreeMap::new();
    let mut category_map: BTreeMap<&'static str, Vec<u32>> = BTreeMap::new();
    let mut region_map: BTreeMap<&'static str, Vec<u32>> = BTreeMap::new();
    let mut title_norms = Vec::with_capacity(DOCS as usize);
    let mut desc_norms = Vec::with_capacity(DOCS as usize);
    let mut title_dc = 0_u64;
    let mut title_ttf = 0_u64;
    let mut desc_dc = 0_u64;
    let mut desc_ttf = 0_u64;
    let mut prices = Vec::with_capacity(DOCS as usize);
    let mut ratings = Vec::with_capacity(DOCS as usize);
    let mut stocks = Vec::with_capacity(DOCS as usize);
    let mut created = Vec::with_capacity(DOCS as usize);

    for local in 0..DOCS {
        let g = base + local;
        let title = title_of(g);
        title_norms.push(int_to_byte4(title.len() as u32));
        title_dc += 1;
        title_ttf += title.len() as u64;
        for (pos, term) in title.iter().enumerate() {
            title_map
                .entry(*term)
                .or_default()
                .entry(local)
                .or_default()
                .push(pos as u32);
        }
        let desc = desc_of(g);
        desc_norms.push(int_to_byte4(desc.len() as u32));
        desc_dc += 1;
        desc_ttf += desc.len() as u64;
        for (pos, term) in desc.iter().enumerate() {
            desc_map
                .entry(*term)
                .or_default()
                .entry(local)
                .or_default()
                .push(pos as u32);
        }
        status_map.entry(status_of(g)).or_default().push(local);
        category_map.entry(category_of(g)).or_default().push(local);
        region_map.entry(region_of(g)).or_default().push(local);
        prices.push(Some(price_of(g)));
        ratings.push(Some(rating_of(g)));
        stocks.push(Some(stock_of(g)));
        created.push(Some(created_at_of(g)));
    }

    let mut postings_writer = PostingsSectionWriter::new();
    let mut positions_writer = PositionsSectionWriter::new();
    let mut term_dict_writer = TermDictSectionWriter::new();

    let mut write_text = |fid: u32,
                          map: &BTreeMap<&'static str, BTreeMap<u32, Vec<u32>>>,
                          norms: &[u8],
                          with_positions: bool| {
        let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(map.len());
        for (term, per_doc) in map {
            let mut postings = Vec::with_capacity(per_doc.len());
            for (&d, positions) in per_doc {
                postings.push(PostingInput::new(
                    d,
                    positions.len() as u32,
                    norms[d as usize],
                ));
            }
            let pmeta = postings_writer
                .write_term(&postings, true)
                .expect("write postings");
            let mut meta = TermMeta::from(&pmeta);
            if with_positions {
                let mut pos_inputs = Vec::with_capacity(per_doc.len());
                for (&d, positions) in per_doc {
                    let occs: Vec<PositionOccurrence> = positions
                        .iter()
                        .map(|&p| PositionOccurrence::position_only(p))
                        .collect();
                    pos_inputs.push((d, occs));
                }
                let posmeta = positions_writer
                    .write_term(
                        IndexOptions::Positions,
                        pos_inputs.iter().map(|(d, v)| (*d, v.as_slice())),
                    )
                    .expect("write positions");
                meta = meta.with_positions_meta(&posmeta).expect("positions meta");
            }
            entries.push((term.as_bytes().to_vec(), meta));
        }
        term_dict_writer
            .write_field(
                fid,
                u64::from(DOCS),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("write field");
    };
    write_text(1, &title_map, &title_norms, false);
    write_text(2, &desc_map, &desc_norms, true);

    for (fid, map) in [
        (3_u32, &status_map),
        (4_u32, &category_map),
        (5_u32, &region_map),
    ] {
        let mut entries: Vec<(Vec<u8>, TermMeta)> = Vec::with_capacity(map.len());
        for (term, docs) in map {
            let postings: Vec<PostingInput> =
                docs.iter().map(|&d| PostingInput::new(d, 1, 0)).collect();
            let pmeta = postings_writer
                .write_term(&postings, false)
                .expect("keyword postings");
            entries.push((term.as_bytes().to_vec(), TermMeta::from(&pmeta)));
        }
        term_dict_writer
            .write_field(
                fid,
                u64::from(DOCS),
                entries.iter().map(|(k, m)| (k.as_slice(), *m)),
            )
            .expect("write keyword field");
    }
    let (term_dict_bytes, _) = term_dict_writer.finish().expect("term dict finish");
    let postings_bytes = postings_writer.finish();
    let positions_bytes = positions_writer.finish().expect("positions finish");

    let mut norms_writer = NormsWriter::new(DOCS).expect("norms writer");
    norms_writer
        .add_field(FieldId::new(1), title_norms)
        .expect("title norms");
    norms_writer
        .add_field(FieldId::new(2), desc_norms)
        .expect("desc norms");

    let mut dv_writer = DocValuesSectionWriter::new(DOCS).expect("dv writer");
    dv_writer
        .add_i64_column(FieldId::new(6), &prices)
        .expect("price dv");
    dv_writer
        .add_i64_column(FieldId::new(7), &ratings)
        .expect("rating dv");
    dv_writer
        .add_i64_column(FieldId::new(8), &stocks)
        .expect("stock dv");
    dv_writer
        .add_date_millis_column(FieldId::new(9), &created)
        .expect("created_at dv");
    let (dv_bytes, _) = dv_writer.finish().expect("dv finish");

    let mut bkd_writer = BkdSectionWriter::new();
    for (fid, kind, values) in [
        (6_u32, BkdKeyKind::I64, &prices),
        (7_u32, BkdKeyKind::I64, &ratings),
        (8_u32, BkdKeyKind::I64, &stocks),
    ] {
        let mut builder =
            BkdFieldBuilder::with_max_points_in_leaf(FieldId::new(fid), kind, 16).expect("bkd");
        for (local, value) in values.iter().enumerate() {
            if let Some(v) = value {
                builder.add_i64(local as u32, *v).expect("add bkd");
            }
        }
        bkd_writer
            .add_field_builder(builder)
            .expect("add bkd field");
    }
    let bkd_bytes = bkd_writer.finish().expect("bkd finish");

    qseg.set_field_stats(vec![
        FieldBm25Stats {
            field_id: 1,
            doc_count: title_dc,
            sum_total_term_freq: title_ttf,
            sum_doc_freq: title_map.values().map(|m| m.len() as u64).sum(),
        },
        FieldBm25Stats {
            field_id: 2,
            doc_count: desc_dc,
            sum_total_term_freq: desc_ttf,
            sum_doc_freq: desc_map.values().map(|m| m.len() as u64).sum(),
        },
    ]);
    qseg.add_section(SectionKind::TermDictFst, term_dict_bytes)
        .expect("term dict section");
    qseg.add_section(SectionKind::Postings, postings_bytes)
        .expect("postings section");
    qseg.add_section(SectionKind::PositionsOffsets, positions_bytes)
        .expect("positions section");
    qseg.add_section(SectionKind::DocValues, dv_bytes)
        .expect("dv section");
    qseg.add_section(SectionKind::BkdPoints, bkd_bytes)
        .expect("bkd section");
    norms_writer
        .finish_into_qseg(&mut qseg)
        .expect("norms finish");

    let (raw, _) = qseg.into_bytes().expect("qseg bytes");
    let reader = Arc::new(QsegReader::open_bytes(raw).expect("open qseg"));
    Arc::new(QsegSegmentReader::from_qseg(reader, None, None).expect("segment reader"))
}

fn make_coordinator(search_threads: usize) -> LocalSearchCoordinator {
    let cfg = ThreadPoolRegistryConfig::default_for_cores(search_threads)
        .with_search(PoolConfig::new(search_threads, 64).expect("pool config"));
    LocalSearchCoordinator::new(Arc::new(
        ThreadPoolRegistry::new(cfg).expect("thread pool registry"),
    ))
}

fn budget(debug_ms: u64, release_ms: u64) -> Duration {
    Duration::from_millis(if cfg!(debug_assertions) {
        debug_ms
    } else {
        release_ms
    })
}

#[test]
fn multi_segment_parallel_search_sort_and_agg_parity_and_speed() {
    let segs: Vec<Arc<dyn SegmentReader>> = (0..SEGMENTS).map(build_segment).collect();
    let seg_refs: Vec<&dyn SegmentReader> = segs.iter().map(Arc::as_ref).collect();
    let analyzers = AnalyzerRegistry::with_builtins();
    let analyzers_ref: &AnalyzerRegistry = &analyzers;
    let sec = SecurityContext::unrestricted();
    let coord = make_coordinator(2);

    // 1. Score-sorted queries: exact hit-score parity against the sequential shard executor.
    let score_queries = [
        (
            "match",
            r#"{"match":{"title":"Espresso Machine"}}"#,
            budget(2_000, 250),
        ),
        (
            "multi_match",
            r#"{"multi_match":{"query":"ceramic barista brewing","fields":["title^2","description"]}}"#,
            budget(2_000, 250),
        ),
        (
            "match_phrase",
            r#"{"match_phrase":{"description":"marathon trail running"}}"#,
            budget(2_000, 250),
        ),
        (
            "bool_filter_range",
            r#"{"bool":{"must":[{"match":{"title":"Pro"}}],"filter":[{"term":{"category":"electronics"}},{"term":{"status":"active"}},{"range":{"price":{"gte":100,"lte":800}}},{"range":{"rating":{"gte":4}}}]}}"#,
            budget(2_000, 250),
        ),
    ];
    for (name, json, limit) in score_queries {
        let query = parse_query_dsl(json).expect("parse query");
        let reference = execute_query_on_shard(
            &query,
            &seg_refs,
            &sec,
            &analyzers,
            QueryExecOptions::default(),
        )
        .expect("sequential reference");
        let mut req = SearchRequest::new("test", query);
        req.size = 10;
        let started = Instant::now();
        let response = coord
            .search(&segs, &req, analyzers_ref, &sec, CancellationToken::new())
            .expect("parallel search");
        let elapsed = started.elapsed();
        assert!(
            elapsed < limit,
            "{name} on {TOTAL_DOCS} docs took {elapsed:?} (limit {limit:?})"
        );
        assert_eq!(
            response.hits.len(),
            10.min(reference.hits.len()),
            "{name} hit count"
        );
        for (got, expected) in response.hits.iter().zip(reference.hits.iter()) {
            assert_eq!(got.segment_index, expected.segment_index, "{name}");
            assert_eq!(got.doc_id, expected.doc_id, "{name}");
            assert_eq!(
                got.score.map(f32::to_bits),
                Some(expected.score.to_bits()),
                "{name}"
            );
        }
        let total_len = reference.hits.len() as u64;
        let expected_matches = if total_len > 10_000 {
            (10_000, quorix_query::TotalHitsRelation::Gte)
        } else {
            (total_len, quorix_query::TotalHitsRelation::Eq)
        };
        assert_eq!(
            (response.total_hits.value, response.total_hits.relation),
            expected_matches,
            "{name} total_hits"
        );
    }

    // 2. Primitive numeric sorted query: exact order against brute-force global doc order.
    let sorted_query = parse_query_dsl(
        r#"{"bool":{"filter":[{"term":{"region":"tr-istanbul"}},{"range":{"stock":{"gte":100}}}]}}"#,
    )
    .expect("sorted query");
    let mut sorted_req = SearchRequest::new("test", sorted_query);
    sorted_req.size = 20;
    sorted_req.sort = vec![SortSpec {
        field: SortField::Field("price".to_owned()),
        order: SortOrder::Desc,
        missing: SortMissing::Last,
        mode: SortMode::Max,
        nested: None,
        scaled_float_factor: None,
        unmapped_type: None,
    }];
    let sorted_started = Instant::now();
    let sorted = coord
        .search(
            &segs,
            &sorted_req,
            analyzers_ref,
            &sec,
            CancellationToken::new(),
        )
        .expect("sorted search");
    let sorted_elapsed = sorted_started.elapsed();
    assert!(
        sorted_elapsed < budget(2_000, 250),
        "bool_sorted_price_desc took {sorted_elapsed:?}"
    );
    let mut expected_docs: Vec<(i64, usize, u32)> = (0..TOTAL_DOCS)
        .filter_map(|g| {
            if region_of(g) == "tr-istanbul" && stock_of(g) >= 100 {
                Some((price_of(g), (g / DOCS) as usize, g % DOCS))
            } else {
                None
            }
        })
        .collect();
    expected_docs.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    expected_docs.truncate(20);
    assert_eq!(sorted.hits.len(), 20);
    for (i, (price, seg, doc)) in expected_docs.iter().enumerate() {
        let hit = &sorted.hits[i];
        assert_eq!(
            (hit.segment_index, hit.doc_id),
            (*seg, *doc),
            "sorted hit {i}"
        );
        assert_eq!(hit.sort, vec![SortValue::I64(*price)], "sorted price {i}");
    }

    // 3. Filtered stats + percentiles aggregation over per-segment masks.
    let stats_tree = parse_aggs(
        r#"{
            "price_stats":{"stats":{"field":"price"}},
            "price_pct":{"percentiles":{"field":"price","percents":[50,95,99]}}
        }"#,
    )
    .expect("stats aggs");
    let mut fill = |seg_idx: usize, base_doc: u32, mask: &mut SelectionMask| {
        let seg_base = seg_idx as u32 * DOCS;
        let end = (base_doc + 1024).min(DOCS);
        for local in base_doc..end {
            if status_of(seg_base + local) == "active" {
                mask.set((local - base_doc) as usize);
            }
        }
    };
    let agg_started = Instant::now();
    let stats_results = execute_aggs_with_masks_and_scores(
        &stats_tree,
        &segs,
        &sec,
        None,
        &mut fill,
        |_seg, _doc| 1.0_f32,
    )
    .expect("stats aggs");
    let agg_elapsed = agg_started.elapsed();
    assert!(
        agg_elapsed < budget(2_000, 250),
        "stats+percentiles took {agg_elapsed:?}"
    );
    let mut active_count = 0_u64;
    let mut active_sum = 0.0_f64;
    let mut active_min = f64::INFINITY;
    let mut active_max = f64::NEG_INFINITY;
    for g in 0..TOTAL_DOCS {
        if status_of(g) == "active" {
            let price = price_of(g) as f64;
            active_count += 1;
            active_sum += price;
            active_min = active_min.min(price);
            active_max = active_max.max(price);
        }
    }
    match stats_results.get("price_stats") {
        Some(AggResult::Metric(MetricResult::Stats {
            count,
            min,
            max,
            avg,
            sum,
            ..
        })) => {
            assert_eq!(*count, active_count);
            assert_eq!(*min, Some(active_min));
            assert_eq!(*max, Some(active_max));
            assert!((*sum - active_sum).abs() < 1e-6);
            assert!(((*avg).unwrap() - active_sum / active_count as f64).abs() < 1e-9);
        }
        other => panic!("unexpected stats result: {other:?}"),
    }
    assert!(matches!(
        stats_results.get("price_pct"),
        Some(AggResult::Metric(MetricResult::Percentiles(_)))
    ));

    // 4. Date histogram (calendar month) exact bucket counts.
    let hist_tree = parse_aggs(
        r#"{"by_month":{"date_histogram":{"field":"created_at","calendar_interval":"month"}}}"#,
    )
    .expect("hist aggs");
    let hist_started = Instant::now();
    let hist_results = execute_aggs(&hist_tree, &segs, &sec, None).expect("date histogram");
    let hist_elapsed = hist_started.elapsed();
    assert!(
        hist_elapsed < budget(2_000, 250),
        "date_histogram took {hist_elapsed:?}"
    );
    let mut expected_months: BTreeMap<i64, u64> = BTreeMap::new();
    for g in 0..TOTAL_DOCS {
        let month = (g % 12) as usize;
        let key = BASE_TS + MONTH_DAYS[month] * 86_400_000;
        *expected_months.entry(key).or_insert(0) += 1;
    }
    match hist_results.get("by_month") {
        Some(AggResult::DateHistogram(DateHistogramResult::Unkeyed { buckets })) => {
            assert_eq!(buckets.len(), expected_months.len());
            for bucket in buckets {
                assert_eq!(
                    Some(&bucket.doc_count),
                    expected_months.get(&bucket.key),
                    "month bucket {}",
                    bucket.key
                );
            }
        }
        other => panic!("unexpected date_histogram result: {other:?}"),
    }
}
