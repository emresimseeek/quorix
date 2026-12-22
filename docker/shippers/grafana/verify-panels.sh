#!/usr/bin/env sh
set -eu

QUORIX_URL="${QUORIX_URL:-https://quorix:9200}"
QUORIX_USER="${QUORIX_USER:-admin}"
QUORIX_PASSWORD="${QUORIX_PASSWORD:-QuorixTest!123}"
GRAFANA_URL="${GRAFANA_URL:-http://grafana:3000}"

auth_opts="-sk -u ${QUORIX_USER}:${QUORIX_PASSWORD}"

echo "[grafana-verify] Checking Quorix root handshake..."
curl ${auth_opts} "${QUORIX_URL}/" | grep -q '"number":"3.10.1"'

echo "[grafana-verify] Checking /_cat/indices?format=json..."
curl ${auth_opts} "${QUORIX_URL}/_cat/indices?format=json" >/dev/null

echo "[grafana-verify] Checking Lucene query_string panel..."
curl ${auth_opts} -X POST -H "Content-Type: application/json" \
  "${QUORIX_URL}/logstash-events-*/_search" \
  -d '{"size":5,"query":{"query_string":{"query":"level:ERROR OR status_code:>=500"}}}' >/dev/null

echo "[grafana-verify] Checking PPL query panel..."
curl ${auth_opts} -X POST -H "Content-Type: application/json" \
  "${QUORIX_URL}/_plugins/_ppl" \
  -d '{"query":"source = `logstash-events-*` | stats count() as total by service"}' >/dev/null

echo "[grafana-verify] Checking date_histogram aggregation panel..."
curl ${auth_opts} -X POST -H "Content-Type: application/json" \
  "${QUORIX_URL}/logs-fb-app/_search" \
  -d '{"size":0,"aggs":{"over_time":{"date_histogram":{"field":"@timestamp","fixed_interval":"1m"}}}}' >/dev/null

echo "[grafana-verify] Checking terms & percentiles aggregation panels..."
curl ${auth_opts} -X POST -H "Content-Type: application/json" \
  "${QUORIX_URL}/otel-v1-apm-span-*/_search" \
  -d '{"size":0,"aggs":{"top_services":{"terms":{"field":"serviceName","size":5}},"latency_pct":{"percentiles":{"field":"durationInNanos","percents":[50,95,99]}}}}' >/dev/null

echo "[grafana-verify] Checking Grafana health endpoint..."
curl -sf "${GRAFANA_URL}/api/health" >/dev/null

echo "[grafana-verify] All Grafana OpenSearch datasource checks passed."
