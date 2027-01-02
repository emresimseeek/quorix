# Moving from OpenSearch

Quorix uses its own segment format: it cannot open OpenSearch data directories or restore OpenSearch snapshots directly. Use the `quorix migrate` subcommands to move data from OpenSearch 2.19 or 3.x clusters.

## Four-step cutover workflow

1. Start dual-writing live application writes to both OpenSearch and Quorix.
2. Run `preflight`, `clone-meta`, and `reindex` (or `snapshot-import` if you only have a snapshot repository).
3. Replay production queries with `shadow-diff` to check hit counts, rankings, and latency.
4. Run `verify`, switch readers to Quorix, and stop dual-writing.

## Check compatibility with preflight

Inspect an OpenSearch cluster for unsupported settings, plugins, or mappings. Exit code `0` means no blockers; exit code `2` means blockers were found.

```bash
quorix migrate preflight \
  --from https://opensearch.example.com:9200 \
  --user admin:password \
  --ca-cert certs/ca.crt \
  --json
```

## Copy mappings, settings, and templates

Copy index settings, mappings, aliases, and templates from OpenSearch to Quorix. Use `--dry-run` first to preview changes.

```bash
quorix migrate clone-meta \
  --from https://opensearch.example.com:9200 \
  --to https://quorix.example.com:9200 \
  --from-user admin:source-pass \
  --to-user admin:target-pass \
  --ca-cert certs/ca.crt \
  --include-ism \
  --dry-run
```

Pass `--include-security` to copy security definitions, `--include-dashboards` for dashboard indices, `--indices a,b` to limit indices, or `--skip-data-streams` if data streams are excluded on purpose.

## Copy documents with reindex

Copy documents with their `_id` and routing using parallel sliced scrolls. By default, documents that already exist on the target are left untouched so newer dual writes are not overwritten.

```bash
quorix migrate reindex \
  --source https://opensearch.example.com:9200 \
  --target https://quorix.example.com:9200 \
  --source-user admin:source-pass \
  --target-user admin:target-pass \
  --ca-cert certs/ca.crt \
  --slices 4 \
  --batch-size 1000 \
  --indices books,logs
```

Pass `--overwrite` to replace existing documents on the target when re-running without dual writes.

## Import from an OpenSearch snapshot

When no running OpenSearch cluster is available, import documents, mappings, settings, and aliases directly from an OpenSearch 2.19 or 3.10.1 filesystem snapshot repository. The repository is read-only.

```bash
quorix migrate snapshot-import \
  --repo /mnt/opensearch-snapshots \
  --snapshot nightly-2026-12-30 \
  --target http://127.0.0.1:9200 \
  --work-dir /tmp/quorix-import \
  --state /tmp/quorix-import.state \
  --dry-run
```

Remove `--dry-run` to run the import. `--state` lets an interrupted import resume after its last finished segment. `--work-dir` needs enough free disk space for the largest segment. `_version` and `_seq_no` are not carried over.

## Replay search traffic with shadow-diff

Replay a sample (`0.01` to `1.0`) of production queries from an NDJSON file against both clusters concurrently and compare hit counts, top-10 matches, and Kendall tau ranking correlation.

```bash
quorix migrate shadow-diff \
  --source https://opensearch.example.com:9200 \
  --target https://quorix.example.com:9200 \
  --queries queries.ndjson \
  --sample-rate 0.1 \
  --concurrency 8 \
  --ca-cert certs/ca.crt \
  --json
```

## Verify parity before cutover

Compare document parity by `_id` and routing across both clusters, plus optional query ranking parity.

```bash
quorix migrate verify \
  --source https://opensearch.example.com:9200 \
  --target https://quorix.example.com:9200 \
  --source-user admin:source-pass \
  --target-user admin:target-pass \
  --ca-cert certs/ca.crt \
  --queries queries.ndjson \
  --json
```

Exit code `0` means parity passed; exit code `2` lists mismatches.
