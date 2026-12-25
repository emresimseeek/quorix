"""Run all OpenSearch 3.10.1 comparison scripts against Quorix and gate on expected differences.

The output JSON written to --out uses the exact same schema as expected-differences.json:
  { "<script>": [ { "case": "<case name>", "reason": "<one line>" }, ... ] }
Differences not listed in --expected fail with exit code 1; listed entries that now match print a note.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import cmp_analysis
import cmp_explain
import cmp_geoquery
import cmp_ingest
import cmp_ltr
import cmp_mapping
import cmp_mapping_values
import cmp_params
import cmp_scores
from common import SuiteResult

SUITES: dict[str, Callable[..., SuiteResult]] = {
    "scores": cmp_scores.run,
    "ingest": cmp_ingest.run,
    "params": cmp_params.run,
    "analysis": cmp_analysis.run,
    "mapping": cmp_mapping.run,
    "mapping_values": cmp_mapping_values.run,
    "geoquery": cmp_geoquery.run,
    "explain": cmp_explain.run,
    "ltr": cmp_ltr.run,
}


def load_expected(path: Path) -> dict[str, dict[str, str]]:
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a JSON object mapping script names to lists")
    out: dict[str, dict[str, str]] = {}
    for script, entries in raw.items():
        if not isinstance(entries, list):
            raise ValueError(f"{path}: value for '{script}' must be a list")
        mapping: dict[str, str] = {}
        for item in entries:
            if not isinstance(item, dict) or "case" not in item or "reason" not in item:
                raise ValueError(f"{path}: entries for '{script}' must have 'case' and 'reason'")
            mapping[str(item["case"])] = str(item["reason"])
        out[script] = mapping
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Quorix responses with OpenSearch 3.10.1.")
    parser.add_argument("--quorix", required=True, help="Quorix base URL")
    parser.add_argument("--opensearch", required=True, help="OpenSearch base URL")
    parser.add_argument(
        "--expected",
        default=str(Path(__file__).with_name("expected-differences.json")),
        help="Path to expected-differences.json",
    )
    parser.add_argument("--out", required=True, help="Path to write full observed differences JSON")
    parser.add_argument("--only", default=None, help="Comma-separated subset of suites to run")
    parser.add_argument("--workers", type=int, default=4, help="Worker threads for parallel suites")
    parser.add_argument("--openapi", default=None, help="Optional OpenAPI YAML to augment params suite")
    args = parser.parse_args()

    expected = load_expected(Path(args.expected))
    selected = list(SUITES) if not args.only else [s.strip() for s in args.only.split(",") if s.strip()]
    unknown = [s for s in selected if s not in SUITES]
    if unknown:
        print(f"unknown suites: {', '.join(unknown)}", file=sys.stderr)
        return 2

    observed: dict[str, list[dict[str, str]]] = {}
    unexpected_total = 0
    known_total = 0
    fixed_total = 0
    suite_errors = 0

    for name in selected:
        runner = SUITES[name]
        try:
            if name == "params":
                res = runner(args.quorix, args.opensearch, workers=args.workers, openapi_path=args.openapi)
            elif name == "explain":
                res = runner(args.quorix, args.opensearch, workers=args.workers)
            else:
                res = runner(args.quorix, args.opensearch)
        except Exception as err:
            suite_errors += 1
            msg = f"suite crashed: {type(err).__name__}: {err}"
            print(f"ERROR {name}: {msg}", flush=True)
            observed[name] = [{"case": "__suite_error__", "reason": msg}]
            continue

        observed[name] = [
            {"case": case, "reason": reason}
            for case, reason in sorted(res.diffs.items())
        ]
        exp_map = expected.get(name, {})
        unexpected = sorted(c for c in res.diffs if c not in exp_map)
        known = sorted(c for c in res.diffs if c in exp_map)
        fixed = sorted(c for c in exp_map if c not in res.diffs)

        unexpected_total += len(unexpected)
        known_total += len(known)
        fixed_total += len(fixed)

        print(
            f"[{name}] {res.total} cases, {len(res.diffs)} diffs "
            f"(unexpected={len(unexpected)}, known={len(known)}, fixed={len(fixed)}, order_only={res.order_only})",
            flush=True,
        )
        for case in unexpected:
            print(f"  UNEXPECTED {name} :: {case} -> {res.diffs[case]}", flush=True)
        for case in known:
            print(f"  KNOWN      {name} :: {case} ({exp_map[case]})", flush=True)
        for case in fixed:
            print(f"  NOTE FIXED {name} :: {case} (was: {exp_map[case]})", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(observed, indent=2, sort_keys=False) + "\n")
    print(
        f"Summary: unexpected={unexpected_total}, known={known_total}, "
        f"fixed={fixed_total}, suite_errors={suite_errors}, report={out_path}",
        flush=True,
    )
    return 1 if (unexpected_total or suite_errors) else 0


if __name__ == "__main__":
    raise SystemExit(main())
