#!/usr/bin/env python3
"""Run the full OpenSearch vs Quorix comparison N times in turn and print the median table.

Order: prepares the data (files that fit are kept), then runs (os, qx) x N rounds into
`<out-dir>/run-<i>/`, verifies correctness 100/100 after each round, optionally
runs `byquery.py` N times in turn, and prints the Markdown table via `table.py`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run N alternating rounds of OpenSearch vs Quorix")
    p.add_argument("--mode", choices=["full", "trial"], default="full")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--os-image", default="opensearchproject/opensearch:3.10.1")
    p.add_argument("--quorix-image", default="ghcr.io/emresimseeek/quorix:1.2.1")
    p.add_argument("--cpus", type=int, default=4)
    p.add_argument("--mem", default="2g")
    p.add_argument("--os-heap", default="1g")
    p.add_argument("--total-gb", type=float, default=None)
    p.add_argument("--rest-secs", type=int, default=None)
    p.add_argument("--daily-secs", type=int, default=None)
    p.add_argument("--warmup-secs", type=int, default=None)
    p.add_argument("--max-qps-secs", type=int, default=None)
    p.add_argument("--byq-docs", type=int, default=None)
    p.add_argument("--skip-byquery", action="store_true")
    p.add_argument("--min-free-gb", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default=str(SCRIPT_DIR / "data"))
    p.add_argument("--out-dir", default=str(SCRIPT_DIR / "results"))
    p.add_argument(
        "--update-readme",
        nargs="?",
        const=str(SCRIPT_DIR / "README.md"),
        default=None,
        help="Write the resulting median table into README.md between marker comments",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    is_trial = args.mode == "trial"

    total_gb = args.total_gb if args.total_gb is not None else (0.1 if is_trial else 5.0)
    rest_secs = args.rest_secs if args.rest_secs is not None else (5 if is_trial else 60)
    daily_secs = args.daily_secs if args.daily_secs is not None else (10 if is_trial else 300)
    warmup_secs = args.warmup_secs if args.warmup_secs is not None else (2 if is_trial else 60)
    max_qps_secs = args.max_qps_secs if args.max_qps_secs is not None else (3 if is_trial else 20)
    byq_docs = args.byq_docs if args.byq_docs is not None else (5_000 if is_trial else 200_000)
    min_free_gb = args.min_free_gb if args.min_free_gb is not None else (5.0 if is_trial else 40.0)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    compare_py = str(SCRIPT_DIR / "compare.py")
    byquery_py = str(SCRIPT_DIR / "byquery.py")
    table_py = str(SCRIPT_DIR / "table.py")

    common_compare = [
        "--mode", args.mode,
        "--total-gb", str(total_gb),
        "--cpus", str(args.cpus),
        "--mem", args.mem,
        "--os-heap", args.os_heap,
        "--rest-secs", str(rest_secs),
        "--daily-secs", str(daily_secs),
        "--warmup-secs", str(warmup_secs),
        "--max-qps-secs", str(max_qps_secs),
        "--min-free-gb", str(min_free_gb),
        "--seed", str(args.seed),
        "--os-image", args.os_image,
        "--quorix-image", args.quorix_image,
        "--data-dir", str(data_dir),
    ]

    try:
        # Keeps files that fit the options and replaces the others, so the data always belongs to --total-gb and --seed.
        _run([
            sys.executable, "-u", compare_py,
            "--steps", "prepare",
            "--out-dir", str(out_dir),
            *common_compare,
        ])

        for i in range(1, args.runs + 1):
            run_dir = out_dir / f"run-{i}"
            for prod in ("os", "qx"):
                print(f"=== Run {i}/{args.runs}: {prod} ===", flush=True)
                _run([
                    sys.executable, "-u", compare_py,
                    "--product", prod,
                    "--steps", "load,rest,daily,forcemerge,correctness",
                    "--out-dir", str(run_dir),
                    *common_compare,
                ])

        if not args.skip_byquery:
            _run([
                sys.executable, "-u", byquery_py,
                "--os-image", args.os_image,
                "--quorix-image", args.quorix_image,
                "--docs", str(byq_docs),
                "--runs", str(args.runs),
                "--cpus", str(args.cpus),
                "--mem", args.mem,
                "--os-heap", args.os_heap,
                "--out-dir", str(out_dir),
            ])

        table_cmd = [sys.executable, table_py, str(out_dir)]
        if args.update_readme:
            table_cmd.extend(["--update-readme", args.update_readme])
        _run(table_cmd)
    finally:
        subprocess.run([sys.executable, compare_py, "--clean"], check=False)


if __name__ == "__main__":
    main()
