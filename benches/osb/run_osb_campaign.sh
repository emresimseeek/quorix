#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OS_HOST="http://127.0.0.1:9201"
QUORIX_HOST="http://127.0.0.1:9200"
OUT_DIR="target/osb-reports"
TEST_MODE="test"
TRACKS=("big5" "nyc_taxis" "http_logs")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --os-host)
      OS_HOST="$2"
      shift 2
      ;;
    --quorix-host)
      QUORIX_HOST="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --full)
      TEST_MODE="full"
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${OUT_DIR}"

if ! command -v opensearch-benchmark >/dev/null 2>&1; then
  echo "error: opensearch-benchmark CLI not found in PATH" >&2
  echo "Install with: pip install opensearch-benchmark" >&2
  exit 1
fi

run_target() {
  local label="$1"
  local host="$2"
  local extra_flags=()
  if [[ "${TEST_MODE}" == "test" ]]; then
    extra_flags+=("--test-mode")
  fi

  for track in "${TRACKS[@]}"; do
    local results_file="${OUT_DIR}/${label}_${track}.json"
    echo "[osb] Running track=${track} target=${label} (${host}) -> ${results_file}"
    opensearch-benchmark execute-test \
      --target-hosts="${host}" \
      --workload="${track}" \
      --pipeline=benchmark-only \
      --results-format=json \
      --results-file="${results_file}" \
      --kill-running-processes \
      "${extra_flags[@]}"
  done
}

run_target "opensearch" "${OS_HOST}"
run_target "quorix" "${QUORIX_HOST}"

python3 "${SCRIPT_DIR}/compare_osb_reports.py" \
  --reports-dir "${OUT_DIR}" \
  --out-md "${OUT_DIR}/comparison.md" \
  --out-json "${OUT_DIR}/comparison.json"

echo "[osb] Wrote ${OUT_DIR}/comparison.md and ${OUT_DIR}/comparison.json"
