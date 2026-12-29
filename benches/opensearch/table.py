#!/usr/bin/env python3
"""Render the Markdown comparison table from one or more benchmark run directories.

Checks that every run passed correctness 100/100 before printing or updating README.md.
Uses the median across runs for each metric and a 3 % band for ahead/equal/behind.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from compare import compare_correctness, format_correctness_report  # noqa: E402

MARKER_START = "<!-- results:start -->"
MARKER_END = "<!-- results:end -->"


def _get_path(data: Dict[str, Any], path: str) -> Any:
    x: Any = data
    for k in path.split("/"):
        if x is None:
            return None
        x = x[int(k)] if isinstance(x, list) else x.get(k)
    return x


def _fmt(val: Any) -> str:
    if val is None:
        return "-"
    if isinstance(val, float) and abs(val) < 100:
        return f"{val:,.2f}"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{val:,.0f}"
    return str(val)


def _ratio(a: Any, b: Any, better: str) -> str:
    if (
        isinstance(a, (int, float))
        and not isinstance(a, bool)
        and isinstance(b, (int, float))
        and not isinstance(b, bool)
        and a
        and b
    ):
        k = a / b if better == "low" else b / a
        tag = "ahead" if k > 1.03 else "behind" if k < 0.97 else "equal"
        return f"{k:.2f}x {tag}"
    return ""


def _median_of(runs: List[Dict[str, Any]], path: str) -> Any:
    vals = [
        v for r in runs
        if (v := _get_path(r, path)) is not None
        and isinstance(v, (int, float))
        and not isinstance(v, bool)
    ]
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    return statistics.median(vals)


def _discover_run_dirs(dirs: List[Path]) -> Tuple[List[Path], Optional[Path]]:
    run_dirs: List[Path] = []
    byq_path: Optional[Path] = None
    for d in dirs:
        # The runs come first: the prepare step leaves result files without measurements beside them.
        subs = sorted(
            (p for p in d.glob("run-*") if (p / "result-os.json").exists() or (p / "result-qx.json").exists()),
            key=lambda p: (len(p.name), p.name),
        )
        if not subs:
            if not ((d / "result-os.json").exists() or (d / "result-qx.json").exists()):
                raise RuntimeError(f"No result-os.json/result-qx.json or run-* directories found in {d}")
            subs = [d]
        run_dirs.extend(subs)
        if byq_path is None and (d / "byquery.json").exists():
            byq_path = d / "byquery.json"
    return run_dirs, byq_path


def _check_correctness(run_dir: Path, raw_os: Dict[str, Any], raw_qx: Dict[str, Any]) -> Dict[str, Any]:
    if (run_dir / "correctness-os.json").exists() and (run_dir / "correctness-qx.json").exists():
        corr = compare_correctness(run_dir)
    else:
        corr = raw_qx.get("correctness_compare") or raw_os.get("correctness_compare") or {"status": "missing"}
    if (
        corr.get("status") != "compared"
        or not corr.get("counts_equal")
        or corr.get("schedule_equal") is False
        or corr.get("length_mismatch")
        or corr.get("http_errors", 0) > 0
        or corr.get("queries_compared") != 100
        or corr.get("equal") != 100
    ):
        raise RuntimeError(f"Correctness gate failed in {run_dir}:\n{format_correctness_report(corr)}")
    return corr


def render_tables(run_dirs: List[Path], byq_path: Optional[Path]) -> Tuple[str, Dict[str, Any]]:
    steps_by_prod: Dict[str, List[Dict[str, Any]]] = {"os": [], "qx": []}
    corr_reports: List[Dict[str, Any]] = []

    for d in run_dirs:
        raw: Dict[str, Dict[str, Any]] = {}
        for p in ("os", "qx"):
            f = d / f"result-{p}.json"
            if not f.exists():
                raise RuntimeError(f"Missing {f}")
            raw[p] = json.loads(f.read_text())
            steps_by_prod[p].append(raw[p].get("steps", {}))
        corr_reports.append(_check_correctness(d, raw["os"], raw["qx"]))

    lines: List[str] = ["| | OpenSearch | Quorix | |", "|---|---|---|---|"]

    def row(name: str, path: str, better: str = "low", unit: str = "") -> None:
        a = _median_of(steps_by_prod["os"], path)
        b = _median_of(steps_by_prod["qx"], path)
        lines.append(f"| {name} | {_fmt(a)}{unit} | {_fmt(b)}{unit} | {_ratio(a, b, better)} |")

    row("load logs MB/s", "load/logs/mb_per_s", "high")
    row("load texts MB/s", "load/texts/mb_per_s", "high")
    refused = [
        sum(((x.get("load") or {}).get(k) or {}).get("refused_429", 0) for x in steps_by_prod[p] for k in ("logs", "texts"))
        for p in ("os", "qx")
    ]
    lines.append(f"| load: requests refused with 429, all runs | {refused[0]} | {refused[1]} | |")
    row("load + merges s", "load/load_plus_drain_wall_s")
    row("merges after load s", "load/drain_wall_s")
    row("CPU load+merges s", "load/load_plus_drain_cgroup/cpu_delta_s")
    row("RAM own peak load MiB", "load/load_plus_drain_cgroup/anon_peak_mib")
    row("RAM own at rest MiB", "rest/anon_end_mib")
    row("RAM own after restart MiB", "rest/after_restart_anon_mib")
    row("CPU at rest s/min", "rest/cpu_s_per_min")
    row("restart to search s", "rest/restart_to_search_s")
    row("disk after load MiB", "load/disk_after_drain/total_mib")

    for r in ("low", "high"):
        b = f"daily/rates/{r}/"
        row(f"{r}: p50 ms", b + "total_p50_ms")
        row(f"{r}: p95 ms", b + "total_p95_ms")
        row(f"{r}: p99 ms", b + "total_p99_ms")
        row(f"{r}: write p99 ms", b + "writes/p99_ms")
        row(f"{r}: CPU cores", b + "cpu_cores_used")
        row(f"{r}: RAM own peak MiB", b + "cgroup/anon_peak_mib")
        row(f"{r}: errors", b + "total_search_errors")
        search_keys = _get_path(steps_by_prod["os"][0], b + "searches") or {}
        for q in search_keys:
            row(f"{r}: {q} p50", b + f"searches/{q}/p50_ms")
            row(f"{r}: {q} p99", b + f"searches/{q}/p99_ms")

    max_qps_keys = _get_path(steps_by_prod["os"][0], "daily/max_qps") or {}
    for q in max_qps_keys:
        row(f"alone {q} qps", f"daily/max_qps/{q}/qps", "high")
        row(f"alone {q} p99", f"daily/max_qps/{q}/p99_ms")

    row("force merge s", "forcemerge/duration_s")
    row("force merge RAM peak MiB", "forcemerge/cgroup/anon_peak_mib")
    row("force merge CPU s", "forcemerge/cgroup/cpu_delta_s")
    row("disk after force merge MiB", "forcemerge/disk_after/total_mib")

    if byq_path is not None and byq_path.exists():
        byq = json.loads(byq_path.read_text())
        if byq.get("os") and byq.get("qx"):
            lines.append("")
            lines.append("| Operation | OpenSearch s | Quorix s | |")
            lines.append("|---|---|---|---|")
            for key, label in (("ubq", "_update_by_query"), ("ri", "_reindex"), ("dbq", "_delete_by_query")):
                o = statistics.median(x[key + "_took_ms"] for x in byq["os"]) / 1000.0
                q = statistics.median(x[key + "_took_ms"] for x in byq["qx"]) / 1000.0
                lines.append(f"| {label} | {o:.2f} | {q:.2f} | {_ratio(o, q, 'low')} |")

    meta = {"runs": len(run_dirs), "correctness": corr_reports}
    return "\n".join(lines), meta


def update_readme(readme_path: Path, table_md: str) -> None:
    content = readme_path.read_text()
    pattern = re.compile(
        re.escape(MARKER_START) + r".*?" + re.escape(MARKER_END),
        re.DOTALL,
    )
    if not pattern.search(content):
        raise RuntimeError(f"Markers {MARKER_START} / {MARKER_END} not found in {readme_path}")
    replacement = f"{MARKER_START}\n{table_md}\n{MARKER_END}"
    readme_path.write_text(pattern.sub(lambda _: replacement, content, count=1))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Print comparison table from benchmark result directories")
    p.add_argument("dirs", nargs="+", help="Result directory (containing run-* or result-{os,qx}.json)")
    p.add_argument("--byquery", default=None, help="Override path to byquery.json")
    p.add_argument(
        "--update-readme",
        nargs="?",
        const=str(SCRIPT_DIR / "README.md"),
        default=None,
        help="Replace the marker block in README.md with the rendered table",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dirs = [Path(d) for d in args.dirs]
    run_dirs, auto_byq = _discover_run_dirs(dirs)
    byq_path = Path(args.byquery) if args.byquery else auto_byq
    table_md, meta = render_tables(run_dirs, byq_path)
    print(table_md)
    if args.update_readme:
        update_readme(Path(args.update_readme), table_md)
        print(f"\nUpdated {args.update_readme} ({meta['runs']} run(s), correctness 100/100).", file=sys.stderr)


if __name__ == "__main__":
    main()
