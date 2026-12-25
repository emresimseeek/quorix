"""Run all OpenSearch 3.10.1 comparison scripts against Quorix and gate on expected differences.

The schema of expected-differences.json is:
  { "<script>": [ { "case": "<name or glob>", "path": "<json path or status>", "reason": "<one line>" }, ... ] }
Differences not covered by a matching (case, path) entry fail with exit code 1; entries that
no longer match any observed difference print a note.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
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

DOCS_PREFIX_RE = re.compile(r"^docs=\[[^\]]*\] ")
PAIR_SUMMARY_RE = re.compile(r"^Q (.*) \| O (.*)$")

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


def _glob_matches(text: str, pattern: str) -> bool:
    """Match text against a pattern where only '*' is a wildcard; brackets stay literal for JSON."""
    if "*" not in pattern:
        return text == pattern
    regex = "^" + ".*".join(re.escape(part) for part in pattern.split("*")) + "$"
    return re.match(regex, text, re.DOTALL) is not None


@dataclass(frozen=True)
class ExpectedEntry:
    """One allowed difference scoped to a case (or glob pattern) and diff path."""

    case: str
    path: str
    reason: str

    def matches(self, case: str, diff_path: str) -> bool:
        return _glob_matches(case, self.case) and _glob_matches(diff_path, self.path)


def extract_diff_paths(reason: str) -> list[str]:
    """Extract the JSON path or status marker from each ' || '-joined diff reason."""
    paths: list[str] = []
    for part in reason.split(" || "):
        text = part.strip()
        if text.startswith("docs="):
            text = DOCS_PREFIX_RE.sub("", text, count=1)
        if text.startswith("Q "):
            paths.append(_summary_diff_path(text))
        elif " Q " in text:
            paths.append(text.split(" Q ", 1)[0].strip() or ".")
        elif text in ("refused by quorix only", "refused by opensearch only"):
            paths.append("params")
        elif text.startswith("Q=") and " O=" in text:
            paths.append("params")
        else:
            paths.append(".")
    return paths


def _summary_diff_path(text: str) -> str:
    """Distinguish HTTP status diffs from payload diffs in 'Q <json> | O <json>' summaries."""
    match = PAIR_SUMMARY_RE.match(text)
    if not match:
        return "."
    q_raw, o_raw = match.group(1), match.group(2)
    q_status = _leading_status(q_raw)
    o_status = _leading_status(o_raw)
    if q_status is not None and o_status is not None:
        return "[0]" if q_status != o_status else "[1]"
    return "."


def _leading_status(raw: str) -> int | None:
    try:
        val = json.loads(raw)
        if isinstance(val, list) and val and isinstance(val[0], int):
            return val[0]
        if isinstance(val, dict) and isinstance(val.get("status"), int):
            return val["status"]
    except ValueError:
        pass
    m = re.match(r'^\[(\d+),|\{"status":\s*(\d+)', raw)
    if m:
        return int(m.group(1) or m.group(2))
    return None


def load_expected(path: Path) -> dict[str, list[ExpectedEntry]]:
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must be a JSON object mapping script names to lists")
    out: dict[str, list[ExpectedEntry]] = {}
    for script, entries in raw.items():
        if not isinstance(entries, list):
            raise ValueError(f"{path}: value for '{script}' must be a list")
        parsed: list[ExpectedEntry] = []
        for item in entries:
            if not isinstance(item, dict) or not all(k in item for k in ("case", "path", "reason")):
                raise ValueError(f"{path}: entries for '{script}' must have 'case', 'path', and 'reason'")
            case = str(item["case"])
            diff_path = str(item["path"])
            reason = str(item["reason"])
            if not case or not diff_path:
                raise ValueError(f"{path}: entries for '{script}' must have non-empty 'case' and 'path'")
            parsed.append(ExpectedEntry(case=case, path=diff_path, reason=reason))
        out[script] = parsed
    return out


def classify_diffs(
    diffs: dict[str, str],
    entries: list[ExpectedEntry],
) -> tuple[list[tuple[str, list[str], str]], list[tuple[str, list[str], ExpectedEntry]], list[ExpectedEntry]]:
    """Classify diffs into (unexpected, known, fixed) requiring every path of a case to match."""
    unexpected: list[tuple[str, list[str], str]] = []
    known: list[tuple[str, list[str], ExpectedEntry]] = []
    used: set[int] = set()
    for case in sorted(diffs):
        reason = diffs[case]
        paths = extract_diff_paths(reason)
        matched_entry: ExpectedEntry | None = None
        all_matched = True
        for diff_path in paths:
            hit = next(
                ((idx, entry) for idx, entry in enumerate(entries) if entry.matches(case, diff_path)),
                None,
            )
            if hit is None:
                all_matched = False
                break
            used.add(hit[0])
            if matched_entry is None:
                matched_entry = hit[1]
        if all_matched and matched_entry is not None:
            known.append((case, paths, matched_entry))
        else:
            unexpected.append((case, paths, reason))
    fixed = [entry for idx, entry in enumerate(entries) if idx not in used]
    return unexpected, known, fixed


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
            {"case": case, "path": ",".join(extract_diff_paths(reason)), "reason": reason}
            for case, reason in sorted(res.diffs.items())
        ]
        entries = expected.get(name, [])
        unexpected, known, fixed = classify_diffs(res.diffs, entries)

        unexpected_total += len(unexpected)
        known_total += len(known)
        fixed_total += len(fixed)

        print(
            f"[{name}] {res.total} cases, {len(res.diffs)} diffs "
            f"(unexpected={len(unexpected)}, known={len(known)}, fixed={len(fixed)}, order_only={res.order_only})",
            flush=True,
        )
        for case, paths, reason in unexpected:
            print(f"  UNEXPECTED {name} :: {case} @ {','.join(paths)} -> {reason}", flush=True)
        for case, paths, entry in known:
            print(f"  KNOWN      {name} :: {case} @ {','.join(paths)} ({entry.reason})", flush=True)
        for entry in fixed:
            print(f"  NOTE FIXED {name} :: {entry.case} @ {entry.path} (was: {entry.reason})", flush=True)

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
