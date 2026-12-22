#!/usr/bin/env python3
"""Compare OpenSearch 3.10.1 vs Quorix OSB JSON reports and emit Markdown + JSON KPI tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

TRACKS = ("big5", "nyc_taxis", "http_logs")
MIN_QPS_SPEEDUP = 2.0
MIN_BULK_SPEEDUP = 2.0
MAX_RSS_RATIO = 1.0 / 3.0
MAX_P99_RATIO = 0.5


def load_track_summary(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    # Support both Quorix OsbTrackReport shape and official opensearch-benchmark output.
    if "bulk_docs_per_sec" in data and "overall_qps" in data:
        return {
            "bulk_docs_per_sec": float(data["bulk_docs_per_sec"]),
            "query_qps": float(data["overall_qps"]),
            "p50_ms": float(data.get("overall_p50_ms", 0.0)),
            "p99_ms": float(data.get("overall_p99_ms", 0.0)),
            "peak_rss_bytes": int(data.get("peak_rss_bytes", 0)),
        }

    ops = data.get("results", {}).get("op_metrics", [])
    bulk_tput = 0.0
    query_throughputs = []
    p50_vals = []
    p99_vals = []
    for op in ops:
        name = str(op.get("task", ""))
        tput = float(op.get("throughput", {}).get("median", 0.0))
        lat = op.get("latency", {})
        if "index" in name or "bulk" in name:
            bulk_tput = max(bulk_tput, tput)
        else:
            if tput > 0:
                query_throughputs.append(tput)
            if "50_0" in lat:
                p50_vals.append(float(lat["50_0"]))
            if "99_0" in lat:
                p99_vals.append(float(lat["99_0"]))

    rss_bytes = int(data.get("results", {}).get("peak_rss_bytes", 0))
    return {
        "bulk_docs_per_sec": bulk_tput,
        "query_qps": sum(query_throughputs) / len(query_throughputs) if query_throughputs else 0.0,
        "p50_ms": sum(p50_vals) / len(p50_vals) if p50_vals else 0.0,
        "p99_ms": max(p99_vals) if p99_vals else 0.0,
        "peak_rss_bytes": rss_bytes,
    }


def compare_track(track: str, baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    speedup_qps = candidate["query_qps"] / baseline["query_qps"] if baseline["query_qps"] > 0 else 0.0
    speedup_bulk = (
        candidate["bulk_docs_per_sec"] / baseline["bulk_docs_per_sec"]
        if baseline["bulk_docs_per_sec"] > 0
        else 0.0
    )
    rss_ratio = (
        candidate["peak_rss_bytes"] / baseline["peak_rss_bytes"]
        if baseline["peak_rss_bytes"] > 0
        else 0.0
    )
    p99_ratio = candidate["p99_ms"] / baseline["p99_ms"] if baseline["p99_ms"] > 0 else 0.0
    qps_ok = speedup_qps >= MIN_QPS_SPEEDUP
    bulk_ok = speedup_bulk >= MIN_BULK_SPEEDUP
    rss_ok = rss_ratio > 0 and rss_ratio <= MAX_RSS_RATIO
    p99_ok = p99_ratio > 0 and p99_ratio <= MAX_P99_RATIO
    return {
        "track": track,
        "baseline": baseline,
        "candidate": candidate,
        "speedup_qps": speedup_qps,
        "speedup_bulk": speedup_bulk,
        "rss_ratio": rss_ratio,
        "p99_ratio": p99_ratio,
        "qps_target_met": qps_ok,
        "bulk_target_met": bulk_ok,
        "rss_target_met": rss_ok,
        "p99_target_met": p99_ok,
        "all_targets_met": qps_ok and bulk_ok and rss_ok and p99_ok,
    }


def render_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# OpenSearch Benchmark Comparison: Quorix vs OpenSearch 3.10.1",
        "",
        "| Track | QPS Speedup (`>=2x`) | Bulk Speedup (`>=2x`) | RSS Ratio (`<=0.33x`) | p99 Ratio (`<=0.50x`) | Gate |",
        "|-------|---------------------:|----------------------:|----------------------:|----------------------:|:----:|",
    ]
    for r in rows:
        gate = "PASS" if r["all_targets_met"] else "CHECK"
        lines.append(
            f"| `{r['track']}` | {r['speedup_qps']:.2f}x | {r['speedup_bulk']:.2f}x | "
            f"{r['rss_ratio']:.3f}x | {r['p99_ratio']:.3f}x | {gate} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=Path, help="Directory with {target}_{track}.json files")
    parser.add_argument("--baseline", type=Path, help="Single baseline summary JSON")
    parser.add_argument("--candidate", type=Path, help="Single candidate summary JSON")
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    comparisons: list[dict[str, Any]] = []
    if args.reports_dir:
        for track in TRACKS:
            base_path = args.reports_dir / f"opensearch_{track}.json"
            cand_path = args.reports_dir / f"quorix_{track}.json"
            if base_path.exists() and cand_path.exists():
                comparisons.append(
                    compare_track(track, load_track_summary(base_path), load_track_summary(cand_path))
                )
    elif args.baseline and args.candidate:
        comparisons.append(
            compare_track("combined", load_track_summary(args.baseline), load_track_summary(args.candidate))
        )
    else:
        parser.error("Provide either --reports-dir or both --baseline and --candidate")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_markdown(comparisons), encoding="utf-8")
    args.out_json.write_text(json.dumps({"comparisons": comparisons}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
