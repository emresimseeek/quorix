# OpenSearch Benchmark (`OSB`) Head-to-Head Campaign

Reproducible scripts and configs to run the official `opensearch-benchmark` (`OSB`)
tracks (`big5`, `nyc_taxis`, `http_logs`) head-to-head against **OpenSearch 3.10.1**
and **Quorix** on matched NVMe hardware, then compare KPI gates:

- Query QPS speedup: `>= 2.0x` (target `2-3x`)
- Bulk ingest speedup: `>= 2.0x` (target `2-3x`)
- Peak RSS ratio: `<= 0.333x` (`<= 1/3` of OpenSearch 3.10.1)
- Query p99 latency ratio: `<= 0.50x` (`<= 1/2` of OpenSearch 3.10.1)

## Quick Start

1. Build the image (`docker build -f docker/Dockerfile -t quorix:1.0.3 .`), then start OpenSearch 3.10.1 and
   Quorix with the same memory limit (`OSB_MEM_LIMIT`, default `8g`):

```bash
docker compose -f benches/osb/docker-compose.osb.yml up -d
```

2. Run all 3 tracks against both targets and generate comparative Markdown + JSON reports:

```bash
benches/osb/run_osb_campaign.sh \
  --os-host http://127.0.0.1:9201 \
  --quorix-host http://127.0.0.1:9200 \
  --out-dir target/osb-reports
```

3. Re-render a comparison report from existing OSB JSON result files:

```bash
python3 benches/osb/compare_osb_reports.py \
  --baseline target/osb-reports/opensearch_summary.json \
  --candidate target/osb-reports/quorix_summary.json \
  --out-md target/osb-reports/comparison.md \
  --out-json target/osb-reports/comparison.json
```

## Files

- `docker-compose.osb.yml` — Matched single-node OpenSearch 3.10.1 (`:9201`) and Quorix (`:9200`) services.
- `run_osb_campaign.sh` — Runs `big5`, `nyc_taxis`, and `http_logs` via `opensearch-benchmark` and invokes the comparator.
- `compare_osb_reports.py` — Parses OSB results and emits KPI-gated Markdown + JSON reports.
- `workloads/big5.json`, `workloads/nyc_taxis.json`, `workloads/http_logs.json` — Track metadata, index mappings, and canonical operation lists.
