# OpenSearch Dashboards 3.10.0 E2E Harness

This directory provides a Docker Compose stack and Playwright E2E suite for running **unmodified** `opensearchproject/opensearch-dashboards:3.10.0` solely against a single Quorix node.

## Files

- `docker-compose.dashboards-310.yml` — single Quorix node (`quorix-node-1`) + unmodified OpenSearch Dashboards `3.10.0` (`opensearch.hosts: ["https://quorix-node-1:9200"]`).
- `opensearch_dashboards.yml` — Dashboards configuration with multi-tenancy (`Private`, `Global`) enabled.
- `e2e/package.json` — Playwright test runner dependencies.
- `e2e/dashboards.spec.ts` — End-to-end UI tests covering:
  1. Login & backend status
  2. Multi-tenancy switch (`Global` <-> `Private`)
  3. Index pattern creation (`_field_caps`)
  4. Discover (query, hits, highlights, date histogram)
  5. Visualize
  6. Dev Tools console
  7. Plugin UIs (ISM, Alerting, Anomaly Detection, Observability PPL)

## Running the Rust Wire-Protocol Suite (No Docker Required)

```sh
cargo nextest run -p quorix-conformance --test it dashboards_e2e::
```

## Running Against Unmodified Dashboards 3.10.0

```sh
# 1. Start Quorix + Dashboards 3.10.0 (image built with docker build -f docker/Dockerfile -t quorix:1.0.7 .)
QUORIX_ADMIN_PASSWORD='choose-a-password' QUORIX_IMAGE=quorix:1.0.7 docker compose -f docker/dashboards/docker-compose.dashboards-310.yml up -d

# 2. Run Playwright E2E tests
cd docker/dashboards/e2e
npm install
npx playwright install chromium
DASHBOARDS_URL=http://127.0.0.1:5601 QUORIX_URL=https://127.0.0.1:9200 npm test

# 3. Tear down
docker compose -f docker/dashboards/docker-compose.dashboards-310.yml down -v
```
