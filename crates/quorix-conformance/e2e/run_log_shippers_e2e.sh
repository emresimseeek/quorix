#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
QUORIX_BIN="${QUORIX_BIN:-${REPO_ROOT}/target/debug/quorix}"
PORT="${QUORIX_PORT:-19298}"
DATA_DIR="$(mktemp -d "${TMPDIR:-/tmp}/quorix-shippers-data.XXXXXX")"
QUORIX_PID=""

cleanup() {
    local code=$?
    docker compose -f "${REPO_ROOT}/docker/docker-compose.log-shippers.yml" down -v >/dev/null 2>&1 || true
    if [[ -n "${QUORIX_PID}" ]] && kill -0 "${QUORIX_PID}" 2>/dev/null; then
        kill -TERM "${QUORIX_PID}" 2>/dev/null || true
        wait "${QUORIX_PID}" || true
    fi
    rm -rf "${DATA_DIR}"
    exit "${code}"
}
trap cleanup EXIT

if [[ ! -x "${QUORIX_BIN}" ]]; then
    cargo build -p quorix-cli --bin quorix
fi

"${QUORIX_BIN}" -E "network.host=0.0.0.0" -E "http.port=${PORT}" -E "path.data=${DATA_DIR}" \
    >"${DATA_DIR}/quorix.log" 2>&1 &
QUORIX_PID=$!

URL="http://127.0.0.1:${PORT}"
for _ in $(seq 1 100); do
    curl -fsS "${URL}/" >/dev/null 2>&1 && break
    sleep 0.1
done

curl -fsS -X PUT "${URL}/_index_template/logs-template" -H "Content-Type: application/json" -d '{
  "index_patterns": ["logs-*"],
  "data_stream": {},
  "template": {
    "mappings": {
      "properties": {
        "@timestamp": {"type": "date"},
        "client_ip": {"type": "ip"},
        "level": {"type": "keyword"},
        "status": {"type": "long"},
        "message": {"type": "text"}
      }
    }
  }
}' >/dev/null

curl -fsS -X PUT "${URL}/_ingest/pipeline/logs-enrich" -H "Content-Type: application/json" -d '{
  "processors": [
    {"lowercase": {"field": "level"}},
    {"set": {"field": "enriched", "value": true}}
  ]
}' >/dev/null

QUORIX_HOST=host.docker.internal QUORIX_PORT="${PORT}" \
    docker compose -f "${REPO_ROOT}/docker/docker-compose.log-shippers.yml" up --abort-on-container-exit

curl -fsS -X POST "${URL}/logs-fluentbit/_refresh" >/dev/null
curl -fsS -X POST "${URL}/logs-logstash/_refresh" >/dev/null

fb_count=$(curl -fsS "${URL}/logs-fluentbit/_count" | python3 -c 'import json,sys; print(json.load(sys.stdin)["count"])')
ls_count=$(curl -fsS "${URL}/logs-logstash/_count" | python3 -c 'import json,sys; print(json.load(sys.stdin)["count"])')

echo "Fluent Bit ingested: ${fb_count}/200"
echo "Logstash ingested:   ${ls_count}/200"
test "${fb_count}" -eq 200
test "${ls_count}" -eq 200
echo "All Docker log-shipper E2E suites passed with 0 dropped records."
