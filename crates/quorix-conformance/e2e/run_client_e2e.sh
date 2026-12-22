#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
QUORIX_BIN="${QUORIX_BIN:-${REPO_ROOT}/target/debug/quorix}"
PORT="${QUORIX_PORT:-19299}"
DATA_DIR="$(mktemp -d "${TMPDIR:-/tmp}/quorix-e2e-data.XXXXXX")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR=""
QUORIX_PID=""

cleanup() {
    local exit_code=$?
    if [[ -n "${QUORIX_PID}" ]] && kill -0 "${QUORIX_PID}" 2>/dev/null; then
        kill -TERM "${QUORIX_PID}" 2>/dev/null || true
        wait "${QUORIX_PID}" || true
    fi
    if [[ -n "${VENV_DIR}" && -d "${VENV_DIR}" ]]; then
        rm -rf "${VENV_DIR}"
    fi
    if [[ -d "${DATA_DIR}" ]]; then
        rm -rf "${DATA_DIR}"
    fi
    exit "${exit_code}"
}
trap cleanup EXIT

if [[ ! -x "${QUORIX_BIN}" ]]; then
    echo "Building quorix binary..."
    CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-3}" CARGO_INCREMENTAL=0 \
        cargo build -p quorix-cli --bin quorix
fi

echo "Starting quorix on 127.0.0.1:${PORT} (data: ${DATA_DIR})..."
"${QUORIX_BIN}" \
    -E "network.host=127.0.0.1" \
    -E "http.port=${PORT}" \
    -E "path.data=${DATA_DIR}" \
    >"${DATA_DIR}/quorix.log" 2>&1 &
QUORIX_PID=$!

QUORIX_URL="http://127.0.0.1:${PORT}"
ready=0
for _ in $(seq 1 100); do
    if curl -fsS "${QUORIX_URL}/" >/dev/null 2>&1; then
        ready=1
        break
    fi
    if ! kill -0 "${QUORIX_PID}" 2>/dev/null; then
        echo "quorix exited prematurely:" >&2
        cat "${DATA_DIR}/quorix.log" >&2 || true
        exit 1
    fi
    sleep 0.1
done

if [[ "${ready}" -ne 1 ]]; then
    echo "Timed out waiting for quorix at ${QUORIX_URL}" >&2
    cat "${DATA_DIR}/quorix.log" >&2 || true
    exit 1
fi

echo "Running opensearch-py smoke suite..."
if ! "${PYTHON_BIN}" -c "import opensearchpy" >/dev/null 2>&1; then
    VENV_DIR="$(mktemp -d "${TMPDIR:-/tmp}/quorix-ospy-venv.XXXXXX")"
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
    "${VENV_DIR}/bin/pip" install --quiet -r "${SCRIPT_DIR}/opensearch-py/requirements.txt"
    "${VENV_DIR}/bin/python" "${SCRIPT_DIR}/opensearch-py/smoke_test.py" --url "${QUORIX_URL}"
else
    "${PYTHON_BIN}" "${SCRIPT_DIR}/opensearch-py/smoke_test.py" --url "${QUORIX_URL}"
fi

echo "Running opensearch-rs smoke suite..."
QUORIX_URL="${QUORIX_URL}" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-3}" CARGO_INCREMENTAL=0 \
    cargo run --manifest-path "${SCRIPT_DIR}/opensearch-rs/Cargo.toml"

echo "Stopping quorix (PID ${QUORIX_PID}) with SIGTERM..."
kill -TERM "${QUORIX_PID}"
wait "${QUORIX_PID}"
status=$?
QUORIX_PID=""
if [[ "${status}" -ne 0 ]]; then
    echo "quorix exited with non-zero status ${status} after SIGTERM" >&2
    exit "${status}"
fi

echo "All client E2E smoke suites passed and quorix exited cleanly (0)."
