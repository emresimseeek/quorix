# Operation

This page covers configuration, memory and disk watermarks, snapshots, upgrades and rollbacks, and monitoring in Quorix 1.3.

## Configure settings

Quorix uses OpenSearch setting names. Values from `--config <file>` (`quorix.yml` or `opensearch.yml`) are overridden by environment variables with the same name (`node.name=a`) and then by repeatable `-E key=value` flags. Unknown keys are ignored; run `quorix --config opensearch.yml --check-config` to see which keys are supported, mapped, or ignored.

```yaml
cluster.name: quorix-cluster
node.name: node-1
network.host: 127.0.0.1
http.port: 9200
path.data: /var/lib/quorix/data
path.repo:
  - /var/lib/quorix/snapshots
plugins.security.disabled: true
```

Always write `plugins.security.disabled` explicitly (`true` for loopback-only use, `false` with TLS and `QUORIX_INITIAL_ADMIN_PASSWORD`).

## Check memory and disk usage

Inspect node stats and disk allocation across volumes.

```bash
curl -s 'http://127.0.0.1:9200/_cat/allocation?v'
```

Inspect detailed JVM-free filesystem and index statistics.

```bash
curl -s 'http://127.0.0.1:9200/_nodes/stats/fs'
```

Response:

```json
{
  "_nodes": {
    "failed": 0
  }
}
```

## Understand disk watermarks

Disk watermarks default to `85%` (`low`), `90%` (`high`), and `95%` (`flood_stage`):

- Above `85%`, no new replicas or existing-index moves are placed on the node.
- Above `90%`, a cluster evacuates copies toward nodes that stay below `85%`, and if all data nodes reach `90%`, index creation is blocked.
- At `95%`, indices with a copy on the node become `read_only_allow_delete` (`429` on writes; `DELETE` still works) until usage drops below `90%`.

Update cluster watermark settings dynamically via `_cluster/settings`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/_cluster/settings' \
  -H 'Content-Type: application/json' \
  -d '{
    "persistent": {
      "cluster.routing.allocation.disk.watermark.low": "85%",
      "cluster.routing.allocation.disk.watermark.high": "90%",
      "cluster.routing.allocation.disk.watermark.flood_stage": "95%"
    }
  }'
```

Response:

```json
{
  "acknowledged": true
}
```

The write-buffer budget defaults to `1/24` of the node memory limit (between `4 MiB` and `256 MiB`). Leave container memory headroom above peak indexing usage for the OS page cache serving segments and doc values.

## Check built-in plugins

List the plugins included in this build.

```bash
curl -s 'http://127.0.0.1:9200/_cat/plugins?format=json'
```

Response:

```json
[
  {"name": "quorix-node-1", "component": "opensearch-alerting", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "opensearch-anomaly-detection", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "opensearch-flow-framework", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "opensearch-geospatial", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "opensearch-index-management", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "opensearch-ltr", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "opensearch-notifications", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "opensearch-observability", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "opensearch-rollup", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "opensearch-search-relevance", "version": "3.10.1"},
  {"name": "quorix-node-1", "component": "quorix-wasm-host", "version": "3.10.1"}
]
```

## Take and restore snapshots

Do not copy a running node's data directory as a backup. Configure `path.repo` on every node pointing at a shared writable directory (owned by uid `65532:65532` for the container image), register an `fs` repository, take a snapshot, and restore it when needed.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/books' \
  -H 'Content-Type: application/json' \
  -d '{"settings": {"number_of_shards": 1, "number_of_replicas": 0}}'
```

Response:

```json
{
  "acknowledged": true
}
```

```bash
curl -s -X PUT 'http://127.0.0.1:9200/books/_doc/1?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"title": "Backup Example"}'
```

Response:

```json
{
  "result": "created"
}
```

```bash
curl -s -X PUT 'http://127.0.0.1:9200/_snapshot/backup' \
  -H 'Content-Type: application/json' \
  -d '{"type": "fs", "settings": {"location": "/var/lib/quorix/snapshots/main"}}'
```

Response:

```json
{
  "acknowledged": true
}
```

```bash
curl -s -X PUT 'http://127.0.0.1:9200/_snapshot/backup/snap-1?wait_for_completion=true'
```

Response:

```json
{
  "snapshot": {
    "snapshot": "snap-1",
    "state": "SUCCESS"
  }
}
```

```bash
curl -s -X POST 'http://127.0.0.1:9200/_snapshot/backup/snap-1/_restore' \
  -H 'Content-Type: application/json' \
  -d '{"indices": "books", "rename_pattern": "(.+)", "rename_replacement": "restored-$1"}'
```

Response:

```json
{
  "accepted": true
}
```

Verify a repository on every node because `_snapshot/backup/_verify` checks only the answering node.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_snapshot/backup/_verify'
```

## Update and roll back

Take a snapshot before upgrading. In a cluster, upgrade one node at a time, wait for `green` health after each node rejoins, and never stop a second node before the first returns.

```bash
curl -s 'http://127.0.0.1:9200/_cluster/health?wait_for_status=green&timeout=120s'
```

When a cluster moves to a higher placement version after all nodes upgrade (for example upgrading from `1.2.1` to `1.3`), older nodes cannot rejoin and rollback requires restoring a pre-upgrade snapshot into empty data directories. See [deploy/README.md](../deploy/README.md#rolling-restart-and-upgrade) for version-specific rollback rules.

## Scrape Prometheus metrics

Scrape `/_prometheus/metrics` for circuit breakers, TLS certificate expiry (`quorix_tls_cert_expiry_seconds`), cluster health, and request metrics.

```bash
curl -s 'http://127.0.0.1:9200/_prometheus/metrics'
```

Check liveness and readiness probes directly (unauthenticated, empty body):

- `GET /_quorix/live` returns `200` while the HTTP listener serves.
- `GET /_quorix/ready` returns `200` after joining the cluster manager and catching up on initial shard copies, otherwise `503`.

```bash
curl -s -o /dev/null -w '%{http_code}' 'http://127.0.0.1:9200/_quorix/ready'
```
