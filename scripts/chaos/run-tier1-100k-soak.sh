#!/usr/bin/env bash
# Sharded release-mode Tier-1 DST soak runner.
#
# Runs the unified Tier-1 soak orchestrator (OpenRaft 5-node consensus + failover/S3 412
# zombie fencing + virtual bucket scheduler + steady-state RSS monitor) across a sharded
# seed range in release mode, then merges per-shard JSON reports into a combined JSON and
# Markdown report.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SEEDS="${QUORIX_SOAK_SEEDS:-100000}"
START_SEED="${QUORIX_SOAK_START_SEED:-0}"
BATCH_SIZE="${QUORIX_SOAK_BATCH_SIZE:-500}"
if [[ -n "${QUORIX_SOAK_SHARDS:-}" ]]; then
  SHARDS="${QUORIX_SOAK_SHARDS}"
elif command -v nproc >/dev/null 2>&1; then
  SHARDS="$(nproc)"
else
  SHARDS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${REPO_ROOT}/target/soak/tier1-${STAMP}"
TEST_FILTER="tier1_full_release_soak_from_env"

usage() {
  cat <<'EOF'
Usage: scripts/chaos/run-tier1-100k-soak.sh [options]

Options:
  --seeds <N>        Seeds per subsystem (default: 100000, or QUORIX_SOAK_SEEDS)
  --start-seed <N>   First seed (default: 0, or QUORIX_SOAK_START_SEED)
  --shards <N>       Parallel shards (default: CPU count, or QUORIX_SOAK_SHARDS)
  --batch-size <N>   Seeds between RSS samples (default: 500)
  --out-dir <DIR>    Output directory for reports and shard logs
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seeds) SEEDS="$2"; shift 2 ;;
    --start-seed) START_SEED="$2"; shift 2 ;;
    --shards) SHARDS="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! [[ "$SEEDS" =~ ^[0-9]+$ ]] || (( SEEDS == 0 )); then
  echo "error: --seeds must be a positive integer" >&2
  exit 2
fi
if ! [[ "$SHARDS" =~ ^[0-9]+$ ]] || (( SHARDS == 0 )); then
  echo "error: --shards must be a positive integer" >&2
  exit 2
fi
if (( SHARDS > SEEDS )); then
  SHARDS="$SEEDS"
fi

mkdir -p "$OUT_DIR/shards"
echo "[tier1-soak] building release test binary for dst_soak..."
cd "$REPO_ROOT"
META_FILE="${OUT_DIR}/cargo-test-meta.jsonl"
cargo test --release -p quorix-conformance --test dst_soak --no-run \
  --message-format=json > "$META_FILE"

TEST_BIN="$(python3 - "$META_FILE" <<'PY'
import json, sys
for line in open(sys.argv[1], encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        continue
    if (
        obj.get("reason") == "compiler-artifact"
        and obj.get("target", {}).get("name") == "dst_soak"
        and obj.get("executable")
    ):
        print(obj["executable"])
        break
PY
)"
if [[ -z "$TEST_BIN" || ! -x "$TEST_BIN" ]]; then
  echo "error: could not resolve dst_soak release test binary" >&2
  exit 1
fi
echo "[tier1-soak] binary: ${TEST_BIN}"

declare -a SHARD_PIDS=()
declare -a SHARD_JSONS=()
declare -a SHARD_MDS=()

remaining="$SEEDS"
base=$(( SEEDS / SHARDS ))
rem=$(( SEEDS % SHARDS ))
cursor="$START_SEED"

for (( i = 0; i < SHARDS; i++ )); do
  count="$base"
  if (( i < rem )); then
    count=$(( count + 1 ))
  fi
  if (( count == 0 )); then
    continue
  fi
  shard_start="$cursor"
  cursor=$(( cursor + count ))
  shard_json="${OUT_DIR}/shards/shard-${i}.json"
  shard_md="${OUT_DIR}/shards/shard-${i}.md"
  shard_log="${OUT_DIR}/shards/shard-${i}.log"
  SHARD_JSONS+=("$shard_json")
  SHARD_MDS+=("$shard_md")

  echo "[tier1-soak] shard ${i}: start=${shard_start} seeds=${count}"
  (
    QUORIX_SOAK_START_SEED="$shard_start" \
    QUORIX_SOAK_SEEDS="$count" \
    QUORIX_SOAK_BATCH_SIZE="$BATCH_SIZE" \
    QUORIX_SOAK_REPORT_JSON="$shard_json" \
    QUORIX_SOAK_REPORT_MD="$shard_md" \
      "$TEST_BIN" "$TEST_FILTER" --ignored --nocapture --test-threads=1
  ) >"$shard_log" 2>&1 &
  SHARD_PIDS+=("$!")
  remaining=$(( remaining - count ))
done

if (( remaining != 0 )); then
  echo "error: internal shard accounting error (remaining=${remaining})" >&2
  exit 1
fi

FAILED=0
for idx in "${!SHARD_PIDS[@]}"; do
  pid="${SHARD_PIDS[$idx]}"
  if ! wait "$pid"; then
    echo "[tier1-soak] shard ${idx} FAILED (see ${OUT_DIR}/shards/shard-${idx}.log)" >&2
    tail -n 30 "${OUT_DIR}/shards/shard-${idx}.log" >&2 || true
    FAILED=1
  fi
done

COMBINED_JSON="${OUT_DIR}/tier1-soak-report.json"
COMBINED_MD="${OUT_DIR}/tier1-soak-report.md"

MERGE_STATUS=0
if ! python3 - "$COMBINED_JSON" "$COMBINED_MD" "${SHARD_JSONS[@]}" <<'PY'
import json, sys
from pathlib import Path

out_json, out_md, *shard_paths = sys.argv[1:]
reports = []
for path in shard_paths:
    p = Path(path)
    if p.is_file() and p.stat().st_size > 0:
        reports.append(json.loads(p.read_text(encoding="utf-8")))

if not reports:
    raise SystemExit("error: no shard reports produced")

def add_dict(key):
    result = {}
    for report in reports:
        for k, v in report.get(key, {}).items():
            result[k] = result.get(k, 0) + v
    return result

failures = []
for report in reports:
    failures.extend(report.get("failures", []))

rss_reports = [r.get("rss", {}) for r in reports]
rss_samples = sum(r.get("samples", 0) for r in rss_reports)
rss_max_growth = max((r.get("max_growth_bytes", 0) for r in rss_reports), default=0)
rss_max_allowed = max((r.get("max_allowed_growth_bytes", 0) for r in rss_reports), default=0)
rss_steady = bool(rss_reports) and all(r.get("steady_state", True) for r in rss_reports)

merged = {
    "start_seed": min(r.get("start_seed", 0) for r in reports),
    "seed_count_per_subsystem": sum(r.get("seed_count_per_subsystem", 0) for r in reports),
    "total_seed_runs": sum(r.get("total_seed_runs", 0) for r in reports),
    "batches": sum(r.get("batches", 0) for r in reports),
    "subsystems": reports[0].get("subsystems", []),
    "raft": add_dict("raft"),
    "failover": add_dict("failover"),
    "scheduler": add_dict("scheduler"),
    "data_loss_violations": sum(r.get("data_loss_violations", 0) for r in reports),
    "split_brain_violations": sum(r.get("split_brain_violations", 0) for r in reports),
    "duplicate_firing_violations": sum(r.get("duplicate_firing_violations", 0) for r in reports),
    "linearizability_violations": sum(r.get("linearizability_violations", 0) for r in reports),
    "rss_violations": sum(r.get("rss_violations", 0) for r in reports),
    "failures": failures,
    "failures_dropped": sum(r.get("failures_dropped", 0) for r in reports),
    "rss": {
        "samples": rss_samples,
        "warmup_samples": max((r.get("warmup_samples", 0) for r in rss_reports), default=0),
        "baseline_rss_bytes": min((r.get("baseline_rss_bytes", 0) for r in rss_reports), default=0),
        "final_rss_bytes": max((r.get("final_rss_bytes", 0) for r in rss_reports), default=0),
        "peak_rss_bytes": max((r.get("peak_rss_bytes", 0) for r in rss_reports), default=0),
        "max_growth_bytes": rss_max_growth,
        "max_allowed_growth_bytes": rss_max_allowed,
        "first_exceeding_sequence": None,
        "steady_state": rss_steady,
    },
    "elapsed_ms": max((r.get("elapsed_ms", 0) for r in reports), default=0),
    "completed_at_unix_s": max((r.get("completed_at_unix_s", 0) for r in reports), default=0),
    "shards": len(reports),
}
clean = (
    merged["total_seed_runs"] > 0
    and merged["data_loss_violations"] == 0
    and merged["split_brain_violations"] == 0
    and merged["duplicate_firing_violations"] == 0
    and merged["linearizability_violations"] == 0
    and merged["rss_violations"] == 0
    and len(failures) == 0
    and merged["rss"]["steady_state"]
)
merged["clean"] = clean
Path(out_json).write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

lines = [
    "# Tier-1 DST Soak Report",
    "",
    f"- Status: **{'PASS' if clean else 'FAIL'}**",
    f"- Shards: `{len(reports)}`",
    f"- Start seed: `{merged['start_seed']}`",
    f"- Seeds per subsystem: `{merged['seed_count_per_subsystem']}` (total seed runs: `{merged['total_seed_runs']}`)",
    f"- Batches: `{merged['batches']}`",
    f"- Elapsed (slowest shard): `{merged['elapsed_ms']} ms`",
    "",
    "## Invariants",
    "",
    "| Invariant | Violations |",
    "| --- | ---: |",
    f"| Data loss | {merged['data_loss_violations']} |",
    f"| Split brain | {merged['split_brain_violations']} |",
    f"| Duplicate firing | {merged['duplicate_firing_violations']} |",
    f"| Linearizability | {merged['linearizability_violations']} |",
    f"| RSS growth | {merged['rss_violations']} |",
    "",
    "## Subsystems",
    "",
    f"- OpenRaft: `{merged['raft'].get('seeds', 0)}` seeds, `{merged['raft'].get('acknowledged_proposals', 0)}` acknowledged proposals",
    f"- Failover/remote: `{merged['failover'].get('seeds', 0)}` seeds, `{merged['failover'].get('acknowledged_writes', 0)}` writes, `{merged['failover'].get('zombie_412_fenced_attempts', 0)}` zombie-412 fences",
    f"- Scheduler: `{merged['scheduler'].get('seeds', 0)}` seeds, `{merged['scheduler'].get('alert_deliveries', 0)}` alerts, `{merged['scheduler'].get('ism_rollovers', 0)}` ISM rollovers",
    f"- RSS: `{merged['rss']['samples']}` samples, max growth `{merged['rss']['max_growth_bytes']}` B (limit `{merged['rss']['max_allowed_growth_bytes']}` B), steady-state `{merged['rss']['steady_state']}`",
]
if failures:
    lines += ["", "## Failing Seeds", ""]
    for failure in failures[:64]:
        lines.append(
            f"- `{failure.get('subsystem')}` seed `{failure.get('seed')}` "
            f"({failure.get('kind')}): {failure.get('reason')}"
        )
Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")

if not clean:
    raise SystemExit(1)
PY
then
  MERGE_STATUS=1
fi

echo "[tier1-soak] JSON report: ${COMBINED_JSON}"
echo "[tier1-soak] Markdown report: ${COMBINED_MD}"

if (( FAILED != 0 || MERGE_STATUS != 0 )); then
  echo "[tier1-soak] soak FAILED" >&2
  exit 1
fi
echo "[tier1-soak] soak PASSED"
