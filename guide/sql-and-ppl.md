# SQL and PPL

Quorix 1.3 runs OpenSearch SQL and Piped Processing Language (PPL) queries on Apache DataFusion through `/_plugins/_sql` and `/_plugins/_ppl`.

## Create sample data

Create a `logs` index with one shard and zero replicas and load three documents.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/logs' \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
    "mappings": {
      "properties": {
        "service": {"type": "keyword"},
        "status": {"type": "integer"},
        "latency_ms": {"type": "integer"}
      }
    }
  }'
```

Response:

```json
{
  "acknowledged": true,
  "index": "logs"
}
```

Load three log entries with `_bulk?refresh=true`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_bulk?refresh=true' \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary $'{"index":{"_index":"logs","_id":"1"}}\n{"service":"api","status":200,"latency_ms":12}\n{"index":{"_index":"logs","_id":"2"}}\n{"service":"api","status":500,"latency_ms":85}\n{"index":{"_index":"logs","_id":"3"}}\n{"service":"web","status":200,"latency_ms":20}\n'
```

Response:

```json
{
  "errors": false
}
```

## Query with SQL

Send a SQL `SELECT` statement to `/_plugins/_sql`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_plugins/_sql' \
  -H 'Content-Type: application/json' \
  -d '{"query": "SELECT service, latency_ms FROM logs WHERE status = 200 ORDER BY latency_ms ASC"}'
```

Response:

```json
{
  "schema": [
    {"name": "service", "type": "keyword"},
    {"name": "latency_ms", "type": "integer"}
  ],
  "datarows": [
    ["api", 12],
    ["web", 20]
  ],
  "total": 2,
  "size": 2
}
```

## Aggregate with SQL

Use `GROUP BY` and aggregate functions in SQL.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_plugins/_sql' \
  -H 'Content-Type: application/json' \
  -d '{"query": "SELECT service, COUNT(*) AS cnt FROM logs GROUP BY service ORDER BY service ASC"}'
```

Response:

```json
{
  "schema": [
    {"name": "service", "type": "keyword"},
    {"alias": "cnt", "name": "COUNT(*)", "type": "long"}
  ],
  "datarows": [
    ["api", 2],
    ["web", 1]
  ],
  "total": 2
}
```

## Query with PPL

Send a piped query to `/_plugins/_ppl`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_plugins/_ppl' \
  -H 'Content-Type: application/json' \
  -d '{"query": "source=logs | where status = 200 | fields service, latency_ms | sort latency_ms"}'
```

Response:

```json
{
  "schema": [
    {"name": "service", "type": "string"},
    {"name": "latency_ms", "type": "int"}
  ],
  "datarows": [
    ["api", 12],
    ["web", 20]
  ],
  "total": 2,
  "size": 2
}
```

## Aggregate with PPL

Use `stats` to count rows per service.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_plugins/_ppl' \
  -H 'Content-Type: application/json' \
  -d '{"query": "source=logs | stats count() as cnt by service | sort service"}'
```

Response:

```json
{
  "schema": [
    {"name": "cnt", "type": "bigint"},
    {"name": "service", "type": "string"}
  ],
  "datarows": [
    [2, "api"],
    [1, "web"]
  ],
  "total": 2
}
```

## Inspect a query plan with _explain

Post a SQL or PPL query to `_explain` to see the translated execution plan without running it against data.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_plugins/_sql/_explain' \
  -H 'Content-Type: application/json' \
  -d '{"query": "SELECT service FROM logs WHERE status = 200"}'
```

Note that PPL rejects unknown or subsystem-specific functions (such as `match`, `match_phrase`, `multi_match`, `json_append`, `json_delete`, `json_extend`, and `json_set`) with HTTP `400` `SemanticCheckException` instead of returning `null`.
