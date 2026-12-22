//! Live OSB `big5`, `nyc_taxis`, and `http_logs` workload & comparative report tests.

use quorix_conformance::{OsbWorkloadConfig, evaluate_kpi_comparison, run_all_osb_workloads};
use serde_json::Value;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn osb_workloads_live_and_reports() {
    let config = OsbWorkloadConfig {
        doc_count: 500,
        batch_size: 100,
        query_iterations: 10,
    };

    let report = run_all_osb_workloads(&config)
        .await
        .expect("run all OSB workloads");

    assert_eq!(
        report.tracks.len(),
        3,
        "expected big5, nyc_taxis, http_logs"
    );
    assert_eq!(report.baselines.len(), 3);
    assert_eq!(report.comparisons.len(), 3);
    assert_eq!(
        report.total_errors, 0,
        "unexpected OSB query errors: {:#?}",
        report.tracks
    );
    assert_eq!(
        report.total_mismatches, 0,
        "unexpected OSB parity mismatches: {:#?}",
        report.tracks
    );

    let expected_tracks = ["big5", "nyc_taxis", "http_logs"];
    for (track, expected_name) in report.tracks.iter().zip(expected_tracks.iter()) {
        assert_eq!(track.track, *expected_name);
        assert_eq!(track.doc_count, config.doc_count);
        assert!(
            track.bulk_docs_per_sec > 0.0,
            "{} bulk_docs_per_sec",
            track.track
        );
        assert!(track.overall_qps > 0.0, "{} overall_qps", track.track);
        assert!(track.overall_p50_ms >= 0.0);
        assert!(track.overall_p99_ms >= track.overall_p50_ms);
        assert!(track.overall_p999_ms >= track.overall_p99_ms);
        assert!(
            track.peak_rss_bytes > 0,
            "{} peak_rss_bytes must be > 0",
            track.track
        );
        assert!(
            track.disk_bytes > 0,
            "{} disk_bytes must be > 0",
            track.track
        );
        assert_eq!(track.total_errors, 0);
        assert_eq!(track.total_mismatches, 0);
        assert!(!track.query_steps.is_empty());

        for step in &track.query_steps {
            assert_eq!(step.iterations, config.query_iterations);
            assert_eq!(step.errors, 0, "{}.{} errors", track.track, step.name);
            assert_eq!(
                step.mismatches, 0,
                "{}.{} mismatches",
                track.track, step.name
            );
            assert!(step.qps > 0.0, "{}.{} qps", track.track, step.name);
        }

        let baseline = report
            .baselines
            .iter()
            .find(|b| b.track == track.track)
            .expect("baseline present");
        let cmp = evaluate_kpi_comparison(track, baseline);
        assert!(cmp.speedup_qps > 0.0);
        assert!(cmp.speedup_bulk > 0.0);
        assert!(cmp.rss_ratio > 0.0);
        assert!(cmp.p99_ratio >= 0.0);
    }

    let markdown = report.render_markdown();
    assert!(markdown.contains("# Quorix vs OpenSearch 3.10.1"));
    assert!(markdown.contains("`big5`"));
    assert!(markdown.contains("`nyc_taxis`"));
    assert!(markdown.contains("`http_logs`"));

    let json_text = report.render_json().expect("render json report");
    let parsed: Value = serde_json::from_str(&json_text).expect("valid json report");
    assert_eq!(parsed["total_errors"], 0);
    assert_eq!(parsed["total_mismatches"], 0);
    assert_eq!(parsed["tracks"].as_array().unwrap().len(), 3);

    println!("{markdown}");
}
