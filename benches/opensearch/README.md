# OpenSearch 3.10.1 vs Quorix

This directory contains a repeatable comparison between `opensearchproject/opensearch:3.10.1` and `ghcr.io/emresimseeek/quorix:1.2.1` running single-node inside Docker with identical CPU and memory limits.

## Results

Median of 3 alternating runs (`os`, `qx`, `os`, `qx`, `os`, `qx`). Every run must pass 100/100 search answer equality against OpenSearch before a table is written. All metrics are listed, including rows where Quorix is behind.

Measured on 2026-12-29 with the published images. Nothing else was built or measured on the machine during a run.

Quorix is behind in eight rows: the median of sorted range searches and of single documents by id under the mixed load, the slowest one percent of writes and of `get_text_by_id` under the higher load, and `_delete_by_query`. The median of `high: log_range_sort` differs a lot between the runs of OpenSearch (2.75, 3.30 and 4.85 ms) and little between those of Quorix (7.57 to 7.62 ms).

<!-- results:start -->
| | OpenSearch | Quorix | |
|---|---|---|---|
| load logs MB/s | 17.77 | 29.03 | 1.63x ahead |
| load texts MB/s | 36.40 | 46.20 | 1.27x ahead |
| load: requests refused with 429, all runs | 5 | 0 | |
| load + merges s | 265 | 149 | 1.77x ahead |
| merges after load s | 41.09 | 6.19 | 6.64x ahead |
| CPU load+merges s | 722 | 260 | 2.78x ahead |
| RAM own peak load MiB | 1,455 | 698 | 2.08x ahead |
| RAM own at rest MiB | 1,454 | 272 | 5.34x ahead |
| RAM own after restart MiB | 1,407 | 38.80 | 36.26x ahead |
| CPU at rest s/min | 1.02 | 0.21 | 4.86x ahead |
| restart to search s | 7.37 | 0.39 | 18.90x ahead |
| disk after load MiB | 6,044 | 3,200 | 1.89x ahead |
| low: p50 ms | 18.81 | 13.68 | 1.38x ahead |
| low: p95 ms | 56.14 | 23.96 | 2.34x ahead |
| low: p99 ms | 70.70 | 28.65 | 2.47x ahead |
| low: write p99 ms | 14.89 | 9.47 | 1.57x ahead |
| low: CPU cores | 0.52 | 0.14 | 3.71x ahead |
| low: RAM own peak MiB | 1,478 | 361 | 4.09x ahead |
| low: errors | 0 | 0 |  |
| low: full_text_hl p50 | 24.74 | 13.56 | 1.82x ahead |
| low: full_text_hl p99 | 90.83 | 21.63 | 4.20x ahead |
| low: phrase p50 | 13.66 | 6.07 | 2.25x ahead |
| low: phrase p99 | 41.18 | 13.55 | 3.04x ahead |
| low: log_range_sort p50 | 9.02 | 9.96 | 0.91x behind |
| low: log_range_sort p99 | 62.74 | 28.86 | 2.17x ahead |
| low: log_terms_histo p50 | 25.17 | 6.89 | 3.65x ahead |
| low: log_terms_histo p99 | 59.27 | 14.07 | 4.21x ahead |
| low: log_status_count p50 | 24.83 | 5.77 | 4.30x ahead |
| low: log_status_count p99 | 55.73 | 9.86 | 5.65x ahead |
| low: get_text_by_id p50 | 3.11 | 3.40 | 0.91x behind |
| low: get_text_by_id p99 | 8.89 | 5.74 | 1.55x ahead |
| low: get_log_by_id p50 | 5.62 | 3.39 | 1.66x ahead |
| low: get_log_by_id p99 | 17.19 | 5.50 | 3.13x ahead |
| high: p50 ms | 12.13 | 11.44 | 1.06x ahead |
| high: p95 ms | 41.51 | 20.55 | 2.02x ahead |
| high: p99 ms | 54.56 | 25.83 | 2.11x ahead |
| high: write p99 ms | 9.00 | 9.85 | 0.91x behind |
| high: CPU cores | 0.88 | 0.31 | 2.84x ahead |
| high: RAM own peak MiB | 1,479 | 379 | 3.90x ahead |
| high: errors | 0 | 0 |  |
| high: full_text_hl p50 | 14.79 | 9.98 | 1.48x ahead |
| high: full_text_hl p99 | 85.08 | 18.54 | 4.59x ahead |
| high: phrase p50 | 6.57 | 3.77 | 1.74x ahead |
| high: phrase p99 | 20.90 | 8.98 | 2.33x ahead |
| high: log_range_sort p50 | 3.30 | 7.61 | 0.43x behind |
| high: log_range_sort p99 | 43.20 | 28.26 | 1.53x ahead |
| high: log_terms_histo p50 | 16.22 | 5.26 | 3.08x ahead |
| high: log_terms_histo p99 | 44.24 | 13.16 | 3.36x ahead |
| high: log_status_count p50 | 16.15 | 4.21 | 3.84x ahead |
| high: log_status_count p99 | 42.71 | 8.05 | 5.31x ahead |
| high: get_text_by_id p50 | 1.35 | 2.09 | 0.65x behind |
| high: get_text_by_id p99 | 4.46 | 5.07 | 0.88x behind |
| high: get_log_by_id p50 | 1.56 | 2.01 | 0.78x behind |
| high: get_log_by_id p99 | 8.20 | 4.68 | 1.75x ahead |
| alone full_text_hl qps | 218 | 983 | 4.51x ahead |
| alone full_text_hl p99 | 82.83 | 7.64 | 10.84x ahead |
| alone phrase qps | 1,221 | 2,280 | 1.87x ahead |
| alone phrase p99 | 10.10 | 5.19 | 1.95x ahead |
| alone log_range_sort qps | 365 | 636 | 1.74x ahead |
| alone log_range_sort p99 | 92.67 | 39.57 | 2.34x ahead |
| alone log_terms_histo qps | 61.20 | 1,590 | 25.99x ahead |
| alone log_terms_histo p99 | 174 | 9.06 | 19.20x ahead |
| alone log_status_count qps | 62.00 | 2,272 | 36.64x ahead |
| alone log_status_count p99 | 169 | 7.09 | 23.87x ahead |
| alone get_text_by_id qps | 3,571 | 4,168 | 1.17x ahead |
| alone get_text_by_id p99 | 6.47 | 5.68 | 1.14x ahead |
| alone get_log_by_id qps | 5,355 | 6,786 | 1.27x ahead |
| alone get_log_by_id p99 | 1.36 | 0.92 | 1.48x ahead |
| force merge s | 31.23 | 16.90 | 1.85x ahead |
| force merge RAM peak MiB | 1,489 | 722 | 2.06x ahead |
| force merge CPU s | 31.20 | 20.34 | 1.53x ahead |
| disk after force merge MiB | 3,750 | 3,140 | 1.19x ahead |

| Operation | OpenSearch s | Quorix s | |
|---|---|---|---|
| _update_by_query | 1.84 | 1.82 | 1.01x equal |
| _reindex | 1.11 | 1.07 | 1.04x ahead |
| _delete_by_query | 1.19 | 1.26 | 0.94x behind |
<!-- results:end -->

## Setup

- **Machine:** Apple M4, 10 CPUs, 32 GiB RAM, macOS (arm64); Docker Desktop 29.10.2 (aarch64 Linux VM, 10 CPUs, ~7.75 GiB RAM allocated to Docker).
- **Container limits:** 4 CPUs, 2 GiB memory (`--memory 2g --memory-swap 2g`), `memlock=-1`, `nofile=65536`.
- **OpenSearch JVM heap:** `-Xms1g -Xmx1g` (half of the container memory limit).
- **Runs:** 3 alternating rounds per product (`run-1`, `run-2`, `run-3`), plus 3 alternating rounds of `byquery.py`.
- **Containers and volumes:** dedicated names `quorix-compare-*`, removed at the end of `run.py`. Other containers and volumes on the host are not touched.

## Data

The dataset is not stored in this repository. `compare.py --steps prepare` downloads and generates it into `benches/opensearch/data/` (git-ignored):

1. **Web server logs (half of `--total-gb`, 2.5 GB uncompressed by default):** generated deterministically (`seed=42`) in parallel as `.json.zst` files with Zipf-distributed clients (100,000 IPv4 addresses) and URLs (50,000), realistic status code shares, long-tail response sizes, and diurnal timestamps ordered in time across 30 days. A separate held-out `logs-daily.json.zst` file (1,000,000 documents in full mode, 25,000 in trial mode) feeds the mixed read/write phase.
2. **Academic papers (half of `--total-gb`, 2.5 GB uncompressed by default):** a byte-range prefix of the public CC-BY 2.0 PMC corpus (`https://dbyiw3u3rf9yr.cloudfront.net/corpora/pmc/documents.json.bz2`) from `opensearch-project/opensearch-benchmark-workloads`.

`run.py` calls this step first. It keeps files that belong to the given options and replaces the others.

Index layout:
- `logs` data stream: 3 shards, 0 replicas, `refresh_interval=30s` during load and `1s` afterwards.
- `texts` index: 1 shard, 0 replicas, `refresh_interval=30s` during load and `1s` afterwards.
- Both have `index.queries.cache.enabled=false` and `index.requests.cache.enable=false`.

## Workload

1. **Load (`load`):** 4 parallel keep-alive HTTP clients stream `logs` (batch 5,000 docs) and `texts` (batch 100 docs) via `/_bulk`, restore `refresh_interval=1s`, refresh, and wait until background merges stop. A request that is refused with `429` because the node is short of memory is sent again after a short wait; the wait counts as load time, and the table has the number of these requests.
2. **Rest (`rest`):** wait for merges to settle, sit idle for 60 s, measure disk usage, then restart the container and time how long until `/logs,texts/_search` returns HTTP 200.
3. **Mixed reads and writes (`daily`):** two offered-rate stages, each with 60 s unrecorded warm-up followed by 300 s measured load and a merge drain:
   - `low`: 12 searches/s + 150 log writes/s (batch 30)
   - `high`: 40 searches/s + 500 log writes/s (batch 100)
   - 7 request types evenly scheduled with `?request_cache=false`: `full_text_hl` (match + highlight), `phrase` (`match_phrase`), `log_range_sort`, `log_terms_histo`, `log_status_count`, `get_text_by_id`, `get_log_by_id`. 30% of log range queries target the newest write frontier.
   - Followed by peak QPS per query type alone (no writes, 4 clients, 20 s each, 20 warm-up requests).
4. **Force merge (`forcemerge`):** `POST /logs,texts/_forcemerge?max_num_segments=1`, refresh, measure duration, CPU, RAM peak, and disk usage.
5. **Correctness (`correctness`):** 100 deterministic queries (20 each of `full_text_hl`, `phrase`, `log_range_sort`, `log_terms_histo`, `log_status_count`). Checks matching document counts, query schedule hash, HTTP 200 status, total hit counts, top hit ID/score/sort (allowing ties within `2e-3`), and exact aggregation buckets.
6. **By-query (`byquery.py`):** separate single-node container (`2g`, `4` CPUs, `1g` heap for OpenSearch), seeds 200,000 documents into `src`, then runs `_update_by_query`, `_reindex`, and `_delete_by_query` with `refresh=true`.

## Requirements

- Python 3.9+ (standard library only)
- Docker with cgroup v2 (used to inspect `memory.stat`, `memory.peak`, `cpu.stat`, and `memory.events` via `alpine:3.25`)
- `zstd` CLI (for compressing and streaming synthetic logs)
- `curl` (for downloading the PMC corpus prefix)

## How to reproduce

From a fresh clone:

```bash
python3 benches/opensearch/run.py --update-readme
```

To use an existing data directory or output directory:

```bash
python3 benches/opensearch/run.py \
  --runs 3 \
  --total-gb 5 \
  --quorix-image ghcr.io/emresimseeek/quorix:1.2.1 \
  --data-dir /path/to/data \
  --out-dir /path/to/results \
  --update-readme
```

To re-render the table from saved results without re-running containers:

```bash
python3 benches/opensearch/table.py /path/to/results --update-readme
```

For a short smoke test (small generated dataset, short durations, 1 round):

```bash
python3 benches/opensearch/run.py --mode trial --runs 1 --quorix-image ghcr.io/emresimseeek/quorix:1.2.1
```

## Runtime and disk

- **Runtime (estimated for 5 GB, 3 runs):** around 2 hours for all 3 alternating rounds of the main suite plus 3 rounds of `byquery.py` (about 19–20 minutes per product per main run). Fresh data preparation adds ~20–30 s for synthetic log generation plus the download time for the ~662 MiB PMC prefix.
- **Disk:** ~1.0 GiB for prepared 5 GB compressed data, ~2.6 GiB for container images, and up to ~10 GiB for Docker data volumes while both products are measured. The script requires `--min-free-gb 40` free host disk by default.

## How to read the figures

- **Ratio and verdict:** ratios compare Quorix against OpenSearch (`os / qx` when lower is better, `qx / os` when higher is better). Values above `1.03x` are marked `ahead`, below `0.97x` are marked `behind`, and within 3% are marked `equal`.
- **Memory (`RAM own`):** reports cgroup v2 `anon` memory and excludes the kernel page cache (`file`). Both engines rely on the page cache for segment reads; including `file` in a memory-capped container mostly shows how close the container sits to the 2 GiB cgroup limit rather than each process's own allocation.
- **Latency (`p50`/`p95`/`p99`):** open-loop total latency including client queue wait under the offered request rate, except `alone * p99` which is closed-loop service time with 4 clients.
- **By-query (`s`):** server-reported `took` time converted to seconds.
- **Limits:** these results cover one machine, one container size (`4` CPUs, `2g` RAM), single-node without replication, and one mix of synthetic web logs and English academic papers. They do not represent multi-node clusters, larger memory budgets, vector search, or other schemas and query mixes.
