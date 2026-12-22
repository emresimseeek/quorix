#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OS_HOST="http://127.0.0.1:9201"
QUORIX_HOST="http://127.0.0.1:9200"
OUT_DIR="target/osb-vector-reports"
TEST_MODE="test"
PROFILES=("cohere_1m_in_memory" "cohere_10m_on_disk")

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

  for profile in "${PROFILES[@]}"; do
    local workload_params="${SCRIPT_DIR}/workloads/${profile}.json"
    local results_file="${OUT_DIR}/${label}_${profile}.json"
    echo "[osb-vector] Running profile=${profile} target=${label} (${host}) -> ${results_file}"
    opensearch-benchmark execute-test \
      --target-hosts="${host}" \
      --workload=vectorsearch \
      --workload-params="${workload_params}" \
      --pipeline=benchmark-only \
      --results-format=json \
      --results-file="${results_file}" \
      --kill-running-processes \
      "${extra_flags[@]}"
  done
}

run_target "opensearch" "${OS_HOST}"
run_target "quorix" "${QUORIX_HOST}"

python3 "${SCRIPT_DIR}/compare_vector_reports.py" \
  --reports-dir "${OUT_DIR}" \
  --out-md "${OUT_DIR}/comparison.md" \
  --out-json "${OUT_DIR}/comparison.json"

echo "[osb-vector] Wrote ${OUT_DIR}/comparison.md and ${OUT_DIR}/comparison.json"
