# OSB `vectorsearch` Cohere-1M & 10M Head-to-Head Campaign

Reproducible scripts and workload configs to run the official `opensearch-benchmark`
`vectorsearch` suite (Cohere 768D `in_memory` 1M and `on_disk` 10M) head-to-head
against **OpenSearch 3.10.1** and **Quorix** on matched NVMe hardware.

## KPI Targets

- `recall@10`: `>= 0.95`
- Query QPS speedup: `>= 2.0x` vs OpenSearch 3.10.1
- Peak RSS ratio: `<= 0.333x` (`<= 1/3` of OpenSearch 3.10.1)
- Query p99 latency ratio: `<= 0.50x` (`<= 1/2` of OpenSearch 3.10.1)

## Quick Start

1. Start matched OpenSearch 3.10.1 (`:9201`) and Quorix (`:9200`) nodes on NVMe storage.
2. Run the Cohere vectorsearch campaign:

```bash
benches/osb_vector/run_vector_campaign.sh \
  --os-host http://127.0.0.1:9201 \
  --quorix-host http://127.0.0.1:9200 \
  --out-dir target/osb-vector-reports
```

3. Re-render a comparison report from existing JSON outputs:

```bash
python3 benches/osb_vector/compare_vector_reports.py \
  --reports-dir target/osb-vector-reports \
  --out-md target/osb-vector-reports/comparison.md \
  --out-json target/osb-vector-reports/comparison.json
```

## Files

- `run_vector_campaign.sh` — Executes `opensearch-benchmark` `vectorsearch` workloads for `cohere_1m_in_memory` and `cohere_10m_on_disk` and calls the comparator.
- `compare_vector_reports.py` — Parses Quorix or OSB JSON outputs and emits KPI-gated Markdown + JSON reports.
- `workloads/cohere_1m_in_memory.json` — Cohere-1M 768D `in_memory` HNSW + RaBitQ/OSQ workload parameters (unfiltered `k=10`/`k=100`, 10% filtered, hybrid RRF/min-max).
- `workloads/cohere_10m_on_disk.json` — Cohere-10M 768D `on_disk` `.qvec` DiskANN workload parameters (beam width, `ef_search`, prefetch, unfiltered/filtered/hybrid).
