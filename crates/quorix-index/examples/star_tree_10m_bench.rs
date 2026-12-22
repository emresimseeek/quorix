//! 10M-doc Section 11 (`STAR_TREE`) sub-millisecond release benchmark.
//!
//! Run with:
//! `cargo run --release -p quorix-index --example star_tree_10m_bench`

use std::time::Instant;

use quorix_index::{
    DateCalendarGranularity, StarTreeBuilder, StarTreeConfig, StarTreeDimFilter,
    StarTreeDimValueRef, StarTreeDimensionSpec, StarTreeMetricSpec, StarTreeReader,
};

const TOTAL_DOCS: usize = 10_000_000;
const STATUSES: &[&str] = &["200", "201", "301", "404", "500"];
const REGIONS: &[&str] = &[
    "us-east",
    "us-west",
    "eu-central",
    "eu-west",
    "ap-south",
    "ap-northeast",
    "sa-east",
    "af-south",
];
const HOURS: usize = 168; // 7 days of hourly buckets

fn main() {
    let base_hour_ms: i64 = (1_700_000_000_000_i64 / 3_600_000) * 3_600_000;

    let config = StarTreeConfig::new(
        vec![
            StarTreeDimensionSpec::keyword("status"),
            StarTreeDimensionSpec::keyword("region"),
            StarTreeDimensionSpec::date("@timestamp", DateCalendarGranularity::Hour),
        ],
        vec![StarTreeMetricSpec::all_for("latency")],
    )
    .with_max_leaf_docs(10_000);

    let build_start = Instant::now();
    let mut builder = StarTreeBuilder::new(config).expect("star_tree builder");

    let mut expected_sum = 0.0_f64;
    let mut expected_count = 0_u64;
    let mut expected_eu_west_count = 0_u64;
    let mut expected_eu_west_sum = 0.0_f64;

    for i in 0..TOTAL_DOCS {
        let status = STATUSES[i % STATUSES.len()];
        let region = REGIONS[(i / 5) % REGIONS.len()];
        let hour = (i / 40) % HOURS;
        let ts_ms = base_hour_ms + (hour as i64) * 3_600_000 + ((i % 3_599) as i64) * 1_000;
        let latency = ((i % 500) + 1) as f64;

        expected_count += 1;
        expected_sum += latency;
        if region == "eu-west" {
            expected_eu_west_count += 1;
            expected_eu_west_sum += latency;
        }

        builder
            .push_row_borrowed(
                &[
                    StarTreeDimValueRef::Keyword(status),
                    StarTreeDimValueRef::Keyword(region),
                    StarTreeDimValueRef::Date(ts_ms),
                ],
                &[Some(latency)],
            )
            .expect("push row");
    }

    let built = builder.finish().expect("finish star_tree");
    let build_elapsed = build_start.elapsed();
    let reader = StarTreeReader::open(&built.section_bytes).expect("open star_tree");

    println!(
        "Built 10M-doc STAR_TREE in {:.2} ms (nodes={}, agg_docs={}, size={:.2} KiB)",
        build_elapsed.as_secs_f64() * 1000.0,
        reader.node_count(),
        reader.agg_doc_count(),
        (built.section_bytes.len() as f64) / 1024.0
    );

    // Benchmark 1: Global metric (O(1) root lookup)
    let t0 = Instant::now();
    let (docs, agg, g_stats) = reader
        .eval_metric(Some("latency"), &[])
        .expect("global metric");
    let global_elapsed = t0.elapsed();
    assert_eq!(docs, expected_count);
    assert_eq!(agg.count, expected_count);
    assert!((agg.sum - expected_sum).abs() < 1e-3);
    assert_eq!(agg.min, 1.0);
    assert_eq!(agg.max, 500.0);

    // Benchmark 2: Filtered metric skipping unconstrained status via STAR(*)
    let t1 = Instant::now();
    let (eu_docs, eu_agg, eu_stats) = reader
        .eval_metric(
            Some("latency"),
            &[(1, StarTreeDimFilter::KeywordEq("eu-west"))],
        )
        .expect("filtered metric");
    let filtered_elapsed = t1.elapsed();
    assert_eq!(eu_docs, expected_eu_west_count);
    assert!((eu_agg.sum - expected_eu_west_sum).abs() < 1e-3);
    assert!(eu_stats.star_nodes_followed >= 1);

    // Benchmark 3: Hourly date_histogram over all 10M docs
    let t2 = Instant::now();
    let (buckets, h_stats) = reader
        .eval_date_histogram("@timestamp", Some("latency"), &[])
        .expect("date_histogram");
    let hist_elapsed = t2.elapsed();
    assert_eq!(buckets.len(), HOURS);
    assert_eq!(
        buckets.iter().map(|b| b.doc_count).sum::<u64>(),
        expected_count
    );

    let total_query_ms = (global_elapsed + filtered_elapsed + hist_elapsed).as_secs_f64() * 1000.0;

    println!(
        "  global metric:   {:>7.4} ms (nodes={}, agg_docs={})",
        global_elapsed.as_secs_f64() * 1000.0,
        g_stats.nodes_visited,
        g_stats.agg_docs_merged
    );
    println!(
        "  filtered metric: {:>7.4} ms (nodes={}, star_hops={}, agg_docs={})",
        filtered_elapsed.as_secs_f64() * 1000.0,
        eu_stats.nodes_visited,
        eu_stats.star_nodes_followed,
        eu_stats.agg_docs_merged
    );
    println!(
        "  date_histogram:  {:>7.4} ms (buckets={}, nodes={}, star_hops={}, agg_docs={})",
        hist_elapsed.as_secs_f64() * 1000.0,
        buckets.len(),
        h_stats.nodes_visited,
        h_stats.star_nodes_followed,
        h_stats.agg_docs_merged
    );
    println!(
        "  combined total:  {:>7.4} ms (target < 0.5 ms)",
        total_query_ms
    );

    assert!(
        total_query_ms < 0.5,
        "10M-doc STAR_TREE queries exceeded 0.5 ms budget: {total_query_ms:.4} ms"
    );
}
