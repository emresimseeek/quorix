#!/usr/bin/env bash
# Representative PGO + BOLT training driver for Quorix.
#
# Starts a temporary instrumented `quorix` node, then exercises:
#   - `big5` bulk ingest + text/term/range/date_histogram/composite/query_string queries
#   - `http_logs` bulk ingest + status/range/date_histogram/terms/match_phrase queries
#   - `vectorsearch` 768D k-NN bulk ingest + cosine k-NN queries
#   - Painless `script_score` queries over numeric doc values
#
# The node receives SIGTERM and is allowed to drain before the script exits so that
# profile data (`.profraw` for PGO, `.fdata` for BOLT) is flushed to disk.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG_FILE="${REPO_ROOT}/config/quorix.yml.example"

QUORIX_BIN="${QUORIX_BIN:-}"
WORK_DIR="${REPO_ROOT}/target/pgo-bolt/training"
PROFILE_DIR=""
PORT="${QUORIX_TRAIN_PORT:-19200}"
DOCS="${QUORIX_TRAIN_DOCS:-2000}"
VECTOR_DOCS="${QUORIX_TRAIN_VECTOR_DOCS:-256}"
ITERATIONS="${QUORIX_TRAIN_ITERATIONS:-25}"
NODE_PID=""
LOG_FILE=""

usage() {
  cat <<'EOF'
Usage: scripts/release/pgo-training-workload.sh --quorix-bin <PATH> [options]

Options:
  --quorix-bin <PATH>   Instrumented quorix binary to train (required)
  --work-dir <DIR>      Temporary node data/log directory
                        (default: target/pgo-bolt/training)
  --profile-dir <DIR>   Directory for LLVM_PROFILE_FILE .profraw output (optional)
  --port <PORT>         HTTP port for the temporary node (default: 19200)
  --docs <N>            Documents for big5/http_logs workloads (default: 2000)
  --iterations <N>      Query repetitions per workload step (default: 25)
  -h, --help            Show this help

Environment:
  QUORIX_TRAIN_DOCS, QUORIX_TRAIN_VECTOR_DOCS, QUORIX_TRAIN_ITERATIONS,
  QUORIX_TRAIN_PORT, LLVM_PROFILE_FILE
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

log() {
  echo "[pgo-train] $*"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --quorix-bin)
      [[ $# -ge 2 ]] || die "missing value for --quorix-bin"
      QUORIX_BIN="$2"
      shift 2
      ;;
    --quorix-bin=*)
      QUORIX_BIN="${1#*=}"
      shift
      ;;
    --work-dir)
      [[ $# -ge 2 ]] || die "missing value for --work-dir"
      WORK_DIR="$2"
      shift 2
      ;;
    --work-dir=*)
      WORK_DIR="${1#*=}"
      shift
      ;;
    --profile-dir)
      [[ $# -ge 2 ]] || die "missing value for --profile-dir"
      PROFILE_DIR="$2"
      shift 2
      ;;
    --profile-dir=*)
      PROFILE_DIR="${1#*=}"
      shift
      ;;
    --port)
      [[ $# -ge 2 ]] || die "missing value for --port"
      PORT="$2"
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      shift
      ;;
    --docs)
      [[ $# -ge 2 ]] || die "missing value for --docs"
      DOCS="$2"
      shift 2
      ;;
    --docs=*)
      DOCS="${1#*=}"
      shift
      ;;
    --iterations)
      [[ $# -ge 2 ]] || die "missing value for --iterations"
      ITERATIONS="$2"
      shift 2
      ;;
    --iterations=*)
      ITERATIONS="${1#*=}"
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument '$1' (run with --help for usage)"
      ;;
  esac
done

[[ -n "${QUORIX_BIN}" ]] || die "--quorix-bin is required"
[[ -x "${QUORIX_BIN}" ]] || die "quorix binary is not executable: ${QUORIX_BIN}"
[[ -f "${CONFIG_FILE}" ]] || die "missing config template: ${CONFIG_FILE}"
command -v python3 >/dev/null 2>&1 || die "python3 is required"
command -v curl >/dev/null 2>&1 || die "curl is required"
[[ "${DOCS}" =~ ^[0-9]+$ ]] && [[ "${DOCS}" -ge 1 ]] || die "--docs must be a positive integer"
[[ "${VECTOR_DOCS}" =~ ^[0-9]+$ ]] && [[ "${VECTOR_DOCS}" -ge 1 ]] || die "QUORIX_TRAIN_VECTOR_DOCS must be a positive integer"
[[ "${ITERATIONS}" =~ ^[0-9]+$ ]] && [[ "${ITERATIONS}" -ge 1 ]] || die "--iterations must be a positive integer"

if [[ -n "${PROFILE_DIR}" ]]; then
  mkdir -p "${PROFILE_DIR}"
  if [[ -z "${LLVM_PROFILE_FILE:-}" ]]; then
    export LLVM_PROFILE_FILE="${PROFILE_DIR}/quorix-%m-%p.profraw"
  fi
fi

TRANSPORT_PORT=$((PORT + 1000))
CONTROL_PORT=$((PORT + 1001))
rm -rf "${WORK_DIR}/data"
mkdir -p "${WORK_DIR}/data" "${WORK_DIR}/logs"
LOG_FILE="${WORK_DIR}/quorix-node.log"

cleanup() {
  local status=$?
  trap - EXIT INT TERM
  if [[ -n "${NODE_PID}" ]] && kill -0 "${NODE_PID}" 2>/dev/null; then
    # Graceful SIGTERM drain flushes PGO/BOLT profiles on exit.
    kill -TERM "${NODE_PID}" 2>/dev/null || true
    local waited=0
    while kill -0 "${NODE_PID}" 2>/dev/null && [[ "${waited}" -lt 300 ]]; do
      sleep 0.1
      waited=$((waited + 1))
    done
    if kill -0 "${NODE_PID}" 2>/dev/null; then
      kill -KILL "${NODE_PID}" 2>/dev/null || true
    fi
    wait "${NODE_PID}" 2>/dev/null || true
  fi
  if [[ "${status}" -ne 0 && -f "${LOG_FILE}" ]]; then
    echo "--- quorix training node log (tail) ---" >&2
    tail -n 80 "${LOG_FILE}" >&2 || true
  fi
  exit "${status}"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

log "starting temporary node on 127.0.0.1:${PORT} (binary=${QUORIX_BIN})"
(
  cd "${WORK_DIR}"
  exec "${QUORIX_BIN}" \
    --config "${CONFIG_FILE}" \
    -E "network.host=127.0.0.1" \
    -E "http.port=${PORT}" \
    -E "transport.port=${TRANSPORT_PORT}" \
    -E "transport.control_port=${CONTROL_PORT}" \
    -E "path.data=${WORK_DIR}/data" \
    -E "path.logs=${WORK_DIR}/logs" \
    -E "node.name=pgo-train-node" \
    -E "cluster.name=pgo-train-cluster"
) >"${LOG_FILE}" 2>&1 &
NODE_PID=$!

ready=0
for _ in $(seq 1 300); do
  if ! kill -0 "${NODE_PID}" 2>/dev/null; then
    die "quorix node exited before becoming ready"
  fi
  if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 0.2
done
[[ "${ready}" -eq 1 ]] || die "timed out waiting for quorix node on port ${PORT}"
log "node ready"

export QUORIX_URL="http://127.0.0.1:${PORT}"
export QUORIX_TRAIN_DOCS="${DOCS}"
export QUORIX_TRAIN_VECTOR_DOCS="${VECTOR_DOCS}"
export QUORIX_TRAIN_ITERATIONS="${ITERATIONS}"

python3 - <<'PY'
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request

URL = os.environ["QUORIX_URL"].rstrip("/")
DOCS = int(os.environ["QUORIX_TRAIN_DOCS"])
VECTOR_DOCS = int(os.environ["QUORIX_TRAIN_VECTOR_DOCS"])
ITERATIONS = int(os.environ["QUORIX_TRAIN_ITERATIONS"])
DIM = 768


def request(method, path, body=None, ndjson=False):
    data = None
    headers = {}
    if body is not None:
        if isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/x-ndjson" if ndjson else "application/json"
    req = urllib.request.Request(URL + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = resp.read()
            if not (200 <= resp.status < 300):
                raise RuntimeError(f"{method} {path} returned HTTP {resp.status}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"{method} {path} returned HTTP {exc.code}: {detail}") from None
    return json.loads(raw) if raw else {}


def send_bulk(index, lines):
    chunk_size = 500
    for start in range(0, len(lines), chunk_size):
        chunk = lines[start : start + chunk_size]
        payload = "\n".join(chunk) + "\n"
        is_last = start + chunk_size >= len(lines)
        path = "/_bulk?refresh=true" if is_last else "/_bulk"
        resp = request("POST", path, payload, ndjson=True)
        if resp.get("errors"):
            raise RuntimeError(f"bulk reported errors for {index}: {str(resp)[:500]}")


def bulk_pair(index, doc_id, doc):
    meta = json.dumps({"index": {"_index": index, "_id": str(doc_id)}}, separators=(",", ":"))
    return [meta, json.dumps(doc, separators=(",", ":"))]


def run_searches(index, label, queries, expected_min_hits):
    started = time.time()
    for _ in range(ITERATIONS):
        for name, body in queries:
            resp = request("POST", f"/{index}/_search", body)
            hits = resp.get("hits", {}).get("hits", [])
            total = resp.get("hits", {}).get("total", {}).get("value", 0)
            if expected_min_hits and total < expected_min_hits and not hits:
                raise RuntimeError(f"{label}/{name} returned no hits: {str(resp)[:300]}")
    elapsed_ms = (time.time() - started) * 1000.0
    print(f"[pgo-train] {label}: {len(queries)} queries x {ITERATIONS} iterations in {elapsed_ms:.1f} ms", flush=True)


# ---------------------------------------------------------------------------
# 1. big5 log/telemetry workload
# ---------------------------------------------------------------------------
request(
    "PUT",
    "/big5",
    {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "@timestamp": {"type": "date"},
                "message": {"type": "text"},
                "cloud": {"properties": {"region": {"type": "keyword"}}},
                "metrics": {"properties": {"size": {"type": "long"}}},
                "process": {"properties": {"name": {"type": "keyword"}}},
            }
        },
    },
)

REGIONS = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"]
PROCESSES = ["nginx", "sshd", "systemd", "quorix", "fluentbit"]
MESSAGES = [
    "INFO request processed successfully in 12ms",
    "WARN upstream connection pool nearing capacity",
    "ERROR timeout waiting for backend response",
    "INFO scheduled compaction cycle completed",
    "DEBUG cache refresh hit ratio healthy",
]

big5_lines = []
for i in range(DOCS):
    day = 1 + ((i // 1440) % 28)
    hour = (i // 60) % 24
    minute = i % 60
    second = (i * 7) % 60
    doc = {
        "@timestamp": f"2026-06-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}Z",
        "message": MESSAGES[i % len(MESSAGES)],
        "cloud": {"region": REGIONS[i % len(REGIONS)]},
        "metrics": {"size": 128 + (i % 50) * 256},
        "process": {"name": PROCESSES[i % len(PROCESSES)]},
    }
    big5_lines.extend(bulk_pair("big5", i, doc))
send_bulk("big5", big5_lines)

big5_queries = [
    ("default_match_all", {"size": 0, "query": {"match_all": {}}}),
    ("term_cloud_region", {"size": 10, "query": {"term": {"cloud.region": "us-east-1"}}}),
    ("range_metrics_size", {"size": 10, "query": {"range": {"metrics.size": {"gte": 6400}}}}),
    (
        "date_histogram",
        {
            "size": 0,
            "aggs": {"over_time": {"date_histogram": {"field": "@timestamp", "fixed_interval": "1h"}}},
        },
    ),
    (
        "composite_and_terms",
        {
            "size": 0,
            "aggs": {
                "by_process": {"terms": {"field": "process.name", "size": 10}},
                "comp": {
                    "composite": {
                        "size": 20,
                        "sources": [
                            {"region": {"terms": {"field": "cloud.region"}}},
                            {"process": {"terms": {"field": "process.name"}}},
                        ],
                    }
                },
            },
        },
    ),
    (
        "query_string_error",
        {"size": 10, "query": {"query_string": {"query": "ERROR", "default_field": "message"}}},
    ),
    ("sort_timestamp", {"size": 5, "sort": [{"@timestamp": "desc"}]}),
]
run_searches("big5", "big5", big5_queries, 0)

# ---------------------------------------------------------------------------
# 2. http_logs workload
# ---------------------------------------------------------------------------
request(
    "PUT",
    "/http_logs",
    {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "@timestamp": {"type": "date"},
                "clientip": {"type": "ip"},
                "request": {"type": "text"},
                "status": {"type": "long"},
                "size": {"type": "long"},
                "method": {"type": "keyword"},
            }
        },
    },
)

REQUESTS = [
    "/index.html",
    "/api/v1/search",
    "/assets/app.js",
    "/api/v1/vector/_search",
    "/health",
]
METHODS = ["GET", "POST", "HEAD", "PUT"]
STATUSES = [200, 200, 200, 404, 500, 503]

http_lines = []
for i in range(DOCS):
    hour = (i // 120) % 24
    minute = i % 60
    second = (i * 11) % 60
    subnet = "10" if i % 2 == 0 else "192"
    doc = {
        "@timestamp": f"2026-06-01T{hour:02d}:{minute:02d}:{second:02d}Z",
        "clientip": f"{subnet}.0.{i % 250}.{(i * 3) % 250}",
        "request": REQUESTS[i % len(REQUESTS)],
        "status": STATUSES[i % len(STATUSES)],
        "size": 128 + (i % 200) * 17,
        "method": METHODS[i % len(METHODS)],
    }
    http_lines.extend(bulk_pair("http_logs", i, doc))
send_bulk("http_logs", http_lines)

http_queries = [
    ("term_status_200", {"size": 10, "query": {"term": {"status": 200}}}),
    ("range_status_5xx", {"size": 10, "query": {"range": {"status": {"gte": 500}}}}),
    (
        "date_histogram",
        {
            "size": 0,
            "aggs": {"hourly": {"date_histogram": {"field": "@timestamp", "fixed_interval": "1h"}}},
        },
    ),
    (
        "terms_status_method",
        {
            "size": 0,
            "aggs": {
                "by_status": {"terms": {"field": "status", "size": 10}},
                "by_method": {"terms": {"field": "method", "size": 10}},
            },
        },
    ),
    (
        "match_phrase_request",
        {"size": 10, "query": {"match_phrase": {"request": "api vector search"}}},
    ),
    ("match_request_vector", {"size": 10, "query": {"match": {"request": "vector"}}}),
]
run_searches("http_logs", "http_logs", http_queries, 0)

# ---------------------------------------------------------------------------
# 3. vectorsearch 768D k-NN workload
# ---------------------------------------------------------------------------
request(
    "PUT",
    "/vectorsearch",
    {
        "settings": {
            "index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}
        },
        "mappings": {
            "properties": {
                "cluster_id": {"type": "integer"},
                "b1": {"type": "boolean"},
                "b10": {"type": "boolean"},
                "b50": {"type": "boolean"},
                "title": {"type": "text"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": DIM,
                    "space_type": "cosinesimil",
                },
            }
        },
    },
)


def make_vector(seed):
    cluster = seed % 8
    vec = []
    for d in range(DIM):
        value = math.sin((seed + 1) * 0.017 + (d + 1) * 0.013)
        if d % 16 == cluster:
            value += 1.25
        vec.append(round(value, 6))
    return vec


vector_lines = []
for i in range(VECTOR_DOCS):
    cluster = i % 8
    doc = {
        "cluster_id": cluster,
        "b1": i % 100 == 0,
        "b10": i % 10 == 0,
        "b50": i % 2 == 0,
        "title": (
            f"neural search cohere vector doc {i}"
            if cluster % 2 == 0
            else f"distributed storage raft index doc {i}"
        ),
        "embedding": make_vector(i),
    }
    vector_lines.extend(bulk_pair("vectorsearch", i, doc))
send_bulk("vectorsearch", vector_lines)

knn_queries = []
for qi in range(4):
    knn_queries.append(
        (
            f"knn_{qi}",
            {
                "size": 10,
                "query": {
                    "knn": {
                        "embedding": {
                            "vector": make_vector(VECTOR_DOCS + qi),
                            "k": 10,
                        }
                    }
                },
            },
        )
    )
run_searches("vectorsearch", "vectorsearch", knn_queries, 0)

# ---------------------------------------------------------------------------
# 4. Painless script_score workload (doc values + Tier-1 Cranelift JIT warmup)
# ---------------------------------------------------------------------------
request(
    "PUT",
    "/pgo_painless",
    {
        "settings": {"number_of_shards": 1, "number_of_replicas": 0},
        "mappings": {
            "properties": {
                "price": {"type": "double"},
                "weight": {"type": "double"},
                "qty": {"type": "integer"},
                "message": {"type": "text"},
            }
        },
    },
)

PAINLESS_DOCS = max(1000, min(DOCS, 4000))
painless_lines = []
for i in range(PAINLESS_DOCS):
    doc = {
        "price": 10.0 + (i % 50) * 1.25,
        "weight": 0.25 + (i % 7) * 0.1,
        "qty": 1 + (i % 5),
        "message": f"painless training document {i} {MESSAGES[i % len(MESSAGES)]}",
    }
    painless_lines.extend(bulk_pair("pgo_painless", i, doc))
send_bulk("pgo_painless", painless_lines)

script_score_query = {
    "size": 10,
    "query": {
        "script_score": {
            "query": {"match_all": {}},
            "script": {
                "source": "return _score * (doc['price'].value / 100.0 + doc['weight'].value);"
            },
        }
    },
}
second_script_score_query = {
    "size": 10,
    "query": {
        "script_score": {
            "query": {"range": {"price": {"gte": 10.0}}},
            "script": {
                "source": "return doc['price'].value * (double)doc['qty'].value + doc['weight'].value;"
            },
        }
    },
}
run_searches(
    "pgo_painless",
    "painless script_score",
    [
        ("script_score", script_score_query),
        ("script_score_range", second_script_score_query),
    ],
    1,
)

print(
    f"[pgo-train] completed big5/http_logs docs={DOCS} vectorsearch_docs={VECTOR_DOCS} "
    f"painless_docs={PAINLESS_DOCS} iterations={ITERATIONS}",
    flush=True,
)
PY

log "workload complete; shutting down node gracefully to flush profiles"
