#!/usr/bin/env python3
"""Compare OpenSearch 3.10.1 vs Quorix OSB vectorsearch JSON reports and emit KPI tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROFILES = ("cohere_1m_in_memory", "cohere_10m_on_disk")
MIN_RECALL_AT_10 = 0.95
MIN_QPS_SPEEDUP = 2.0
MAX_RSS_RATIO = 1.0 / 3.0
MAX_P99_RATIO = 0.5


def load_vector_summary(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    # Support both Quorix OsbVectorTrackReport shape and official opensearch-benchmark output.
    if "index_vecs_per_sec" in data and "overall_qps" in data:
        return {
            "index_vecs_per_sec": float(data["index_vecs_per_sec"]),
            "query_qps": float(data["overall_qps"]),
            "p50_ms": float(data.get("overall_p50_ms", 0.0)),
            "p99_ms": float(data.get("overall_p99_ms", 0.0)),
            "recall_at_10": float(data.get("recall_at_10", 0.0)),
            "peak_rss_bytes": int(data.get("peak_rss_bytes", 0)),
        }

    ops = data.get("results", {}).get("op_metrics", [])
    index_tput = 0.0
    query_tputs = []
    p50_vals = []
    p99_vals = []
    recall_vals = []
    for op in ops:
        name = str(op.get("task", ""))
        tput = float(op.get("throughput", {}).get("median", 0.0))
        lat = op.get("latency", {})
        if "index" in name or "bulk" in name or "force-merge" in name:
            index_tput = max(index_tput, tput)
        else:
            if tput > 0:
                query_tputs.append(tput)
            if "50_0" in lat:
                p50_vals.append(float(lat["50_0"]))
            if "99_0" in lat:
                p99_vals.append(float(lat["99_0"]))
            if "recall@10" in op:
                recall_vals.append(float(op["recall@10"]))

    rss_bytes = int(data.get("results", {}).get("peak_rss_bytes", 0))
    return {
        "index_vecs_per_sec": index_tput,
        "query_qps": sum(query_tputs) / len(query_tputs) if query_tputs else 0.0,
        "p50_ms": sum(p50_vals) / len(p50_vals) if p50_vals else 0.0,
        "p99_ms": max(p99_vals) if p99_vals else 0.0,
        "recall_at_10": sum(recall_vals) / len(recall_vals) if recall_vals else 0.0,
        "peak_rss_bytes": rss_bytes,
    }


def compare_profile(profile: str, baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    speedup_qps = candidate["query_qps"] / baseline["query_qps"] if baseline["query_qps"] > 0 else 0.0
    speedup_index = (
        candidate["index_vecs_per_sec"] / baseline["index_vecs_per_sec"]
        if baseline["index_vecs_per_sec"] > 0
        else 0.0
    )
    rss_ratio = (
        candidate["peak_rss_bytes"] / baseline["peak_rss_bytes"]
        if baseline["peak_rss_bytes"] > 0
        else 0.0
    )
    p99_ratio = candidate["p99_ms"] / baseline["p99_ms"] if baseline["p99_ms"] > 0 else 0.0
    recall_ok = candidate["recall_at_10"] >= MIN_RECALL_AT_10
    qps_ok = speedup_qps >= MIN_QPS_SPEEDUP
    rss_ok = rss_ratio > 0 and rss_ratio <= MAX_RSS_RATIO
    p99_ok = p99_ratio > 0 and p99_ratio <= MAX_P99_RATIO
    return {
        "profile": profile,
        "baseline": baseline,
        "candidate": candidate,
        "recall_at_10": candidate["recall_at_10"],
        "speedup_qps": speedup_qps,
        "speedup_index": speedup_index,
        "rss_ratio": rss_ratio,
        "p99_ratio": p99_ratio,
        "recall_target_met": recall_ok,
        "qps_target_met": qps_ok,
        "rss_target_met": rss_ok,
        "p99_target_met": p99_ok,
        "all_targets_met": recall_ok and qps_ok and rss_ok and p99_ok,
    }


def render_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# OSB Vectorsearch Comparison: Quorix vs OpenSearch 3.10.1",
        "",
        "| Profile | Recall@10 (`>=0.95`) | QPS Speedup (`>=2x`) | Index Speedup | RSS Ratio (`<=0.33x`) | p99 Ratio (`<=0.50x`) | Gate |",
        "|---------|---------------------:|---------------------:|--------------:|----------------------:|----------------------:|:----:|",
    ]
    for r in rows:
        gate = "PASS" if r["all_targets_met"] else "CHECK"
        lines.append(
            f"| `{r['profile']}` | {r['recall_at_10']:.4f} | {r['speedup_qps']:.2f}x | "
            f"{r['speedup_index']:.2f}x | {r['rss_ratio']:.3f}x | {r['p99_ratio']:.3f}x | {gate} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=Path, help="Directory with {target}_{profile}.json files")
    parser.add_argument("--baseline", type=Path, help="Single baseline summary JSON")
    parser.add_argument("--candidate", type=Path, help="Single candidate summary JSON")
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    comparisons: list[dict[str, Any]] = []
    if args.reports_dir:
        for profile in PROFILES:
            base_path = args.reports_dir / f"opensearch_{profile}.json"
            cand_path = args.reports_dir / f"quorix_{profile}.json"
            if base_path.exists() and cand_path.exists():
                comparisons.append(
                    compare_profile(profile, load_vector_summary(base_path), load_vector_summary(cand_path))
                )
    elif args.baseline and args.candidate:
        comparisons.append(
            compare_profile("combined", load_vector_summary(args.baseline), load_vector_summary(args.candidate))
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
