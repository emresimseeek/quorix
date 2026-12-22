//! Live OSB `vectorsearch` Cohere-1M (`in_memory`) & Cohere-10M (`on_disk`) tests.

use quorix_conformance::{
    COHERE_DIM, OsbVectorConfig, VECTOR_KPI_MIN_RECALL_AT_10, evaluate_vector_kpi_comparison,
    run_all_osb_vector_workloads,
};
use serde_json::Value;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn osb_vectorsearch_live_and_reports() {
    let config = OsbVectorConfig {
        dim: COHERE_DIM,
        in_memory_corpus_size: 200,
        in_memory_query_count: 16,
        on_disk_corpus_size: 200,
        on_disk_query_count: 16,
        batch_size: 100,
        ef_search: 128,
        beam_width: 64,
        prefetch: 16,
        seed: 0xC04E_4000,
        hybrid_technique: "rrf".to_owned(),
    };

    let report = run_all_osb_vector_workloads(&config)
        .await
        .expect("run all OSB vectorsearch workloads");

    assert_eq!(
        report.tracks.len(),
        2,
        "expected cohere_1m_in_memory and cohere_10m_on_disk"
    );
    assert_eq!(report.baselines.len(), 2);
    assert_eq!(report.comparisons.len(), 2);
    assert_eq!(
        report.total_errors, 0,
        "unexpected OSB vectorsearch errors: {:#?}",
        report.tracks
    );

    let expected_tracks = [
        ("cohere_1m_in_memory", "in_memory"),
        ("cohere_10m_on_disk", "on_disk"),
    ];
    for (track, (expected_name, expected_mode)) in report.tracks.iter().zip(expected_tracks.iter())
    {
        assert_eq!(track.track, *expected_name);
        assert_eq!(track.mode, *expected_mode);
        assert_eq!(track.dim, COHERE_DIM);
        assert_eq!(track.corpus_size, 200);
        assert_eq!(track.query_count, 16);
        assert!(
            track.index_vecs_per_sec > 0.0,
            "{} index_vecs_per_sec",
            track.track
        );
        assert!(track.overall_qps > 0.0, "{} overall_qps", track.track);
        assert!(track.overall_p50_ms >= 0.0);
        assert!(track.overall_p99_ms >= track.overall_p50_ms);
        assert!(track.overall_p999_ms >= track.overall_p99_ms);
        assert!(
            track.peak_rss_bytes > 0,
            "{} peak_rss_bytes > 0",
            track.track
        );
        assert!(track.disk_bytes > 0, "{} disk_bytes > 0", track.track);
        assert_eq!(track.total_errors, 0);
        assert!(
            track.recall_at_10 >= VECTOR_KPI_MIN_RECALL_AT_10,
            "{} recall@10 = {:.4} < {:.2}",
            track.track,
            track.recall_at_10,
            VECTOR_KPI_MIN_RECALL_AT_10
        );
        assert!(
            track.recall_at_100 >= 0.0 && track.recall_at_100 <= 1.0,
            "{} recall@100 out of bounds: {}",
            track.track,
            track.recall_at_100
        );
        assert_eq!(
            track.query_steps.len(),
            4,
            "expected unfiltered_k10, unfiltered_k100, filtered_10pct_k10, hybrid_rrf_k10"
        );
        for step in &track.query_steps {
            assert_eq!(step.errors, 0, "{}.{} errors", track.track, step.name);
            assert_eq!(step.iterations, 16);
            assert!(step.qps > 0.0, "{}.{} qps", track.track, step.name);
        }

        if track.mode == "on_disk" {
            assert!(
                track.on_disk_ram_estimate_bytes.unwrap_or(0) > 0,
                "on_disk track must report compact RaBitQ RAM estimate"
            );
            assert!(
                track.graph_hop_iops.unwrap_or(0) > 0,
                "unfiltered on_disk search must record graph-hop disk IOPS"
            );
            assert_eq!(
                track.filtered_10pct_graph_hop_iops,
                Some(0),
                "10%-selectivity filtered on_disk search should use RAM RaBitQ fast path"
            );
        }

        let baseline = report
            .baselines
            .iter()
            .find(|b| b.track == track.track)
            .expect("baseline present");
        let cmp = evaluate_vector_kpi_comparison(track, baseline);
        assert!(cmp.recall_target_met);
        assert!(cmp.speedup_qps > 0.0);
        assert!(cmp.rss_ratio > 0.0);
        assert!(cmp.p99_ratio >= 0.0);
    }

    let markdown = report.render_markdown();
    assert!(markdown.contains("# Quorix vs OpenSearch 3.10.1 — OSB Vectorsearch Report"));
    assert!(markdown.contains("`cohere_1m_in_memory`"));
    assert!(markdown.contains("`cohere_10m_on_disk`"));
    assert!(markdown.contains("`filtered_10pct_k10`"));
    assert!(markdown.contains("`hybrid_rrf_k10`"));

    let json_text = report.render_json().expect("render json report");
    let parsed: Value = serde_json::from_str(&json_text).expect("valid json report");
    assert_eq!(parsed["total_errors"], 0);
    assert_eq!(parsed["tracks"].as_array().unwrap().len(), 2);

    println!("{markdown}");
}
