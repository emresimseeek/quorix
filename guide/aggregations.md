# Aggregations

This page covers metric, bucket, sub-aggregation, date histogram, percentile, and pipeline aggregations in Quorix 1.3.

## Create sample data

Create a `sales` index with one shard and zero replicas and load five documents.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/sales' \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
    "mappings": {
      "properties": {
        "region": {"type": "keyword"},
        "amount": {"type": "double"},
        "ts": {"type": "date"}
      }
    }
  }'
```

Response:

```json
{
  "acknowledged": true,
  "index": "sales"
}
```

Load five sales records with `_bulk?refresh=true`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_bulk?refresh=true' \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary $'{"index":{"_index":"sales","_id":"1"}}\n{"region":"eu","amount":100,"ts":"2026-01-01T10:00:00Z"}\n{"index":{"_index":"sales","_id":"2"}}\n{"region":"eu","amount":200,"ts":"2026-01-01T11:00:00Z"}\n{"index":{"_index":"sales","_id":"3"}}\n{"region":"us","amount":150,"ts":"2026-01-02T10:00:00Z"}\n{"index":{"_index":"sales","_id":"4"}}\n{"region":"us","amount":250,"ts":"2026-01-02T12:00:00Z"}\n{"index":{"_index":"sales","_id":"5"}}\n{"region":"eu","amount":300,"ts":"2026-01-03T10:00:00Z"}\n'
```

Response:

```json
{
  "errors": false
}
```

## Compute metric aggregations

Set `size: 0` when you only want aggregation results. Use `stats` to compute count, min, max, avg, and sum in one pass.

```bash
curl -s -X POST 'http://127.0.0.1:9200/sales/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 0,
    "aggs": {
      "amount_stats": {
        "stats": {"field": "amount"}
      }
    }
  }'
```

Response:

```json
{
  "aggregations": {
    "amount_stats": {
      "count": 5,
      "min": 100.0,
      "max": 300.0,
      "avg": 200.0,
      "sum": 1000.0
    }
  }
}
```

## Group by field with terms and sub-aggregations

Bucket by `region` and compute the average and sum of `amount` inside each bucket.

```bash
curl -s -X POST 'http://127.0.0.1:9200/sales/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 0,
    "aggs": {
      "by_region": {
        "terms": {"field": "region", "size": 10},
        "aggs": {
          "avg_amount": {"avg": {"field": "amount"}},
          "sum_amount": {"sum": {"field": "amount"}}
        }
      }
    }
  }'
```

Response:

```json
{
  "aggregations": {
    "by_region": {
      "buckets": [
        {
          "key": "eu",
          "doc_count": 3,
          "avg_amount": {"value": 200.0},
          "sum_amount": {"value": 600.0}
        },
        {
          "key": "us",
          "doc_count": 2,
          "avg_amount": {"value": 200.0},
          "sum_amount": {"value": 400.0}
        }
      ]
    }
  }
}
```

## Bucket over time with date_histogram

Group documents into one-day buckets with `calendar_interval: "day"`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/sales/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 0,
    "aggs": {
      "daily": {
        "date_histogram": {
          "field": "ts",
          "calendar_interval": "day"
        },
        "aggs": {
          "daily_sum": {"sum": {"field": "amount"}}
        }
      }
    }
  }'
```

Response:

```json
{
  "aggregations": {
    "daily": {
      "buckets": [
        {"key_as_string": "2026-01-01T00:00:00.000Z", "doc_count": 2, "daily_sum": {"value": 300.0}},
        {"key_as_string": "2026-01-02T00:00:00.000Z", "doc_count": 2, "daily_sum": {"value": 400.0}},
        {"key_as_string": "2026-01-03T00:00:00.000Z", "doc_count": 1, "daily_sum": {"value": 300.0}}
      ]
    }
  }
}
```

## Compute percentiles

Estimate latency or amount percentiles with `percentiles`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/sales/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 0,
    "aggs": {
      "pct": {
        "percentiles": {
          "field": "amount",
          "percents": [50, 95]
        }
      }
    }
  }'
```

Response:

```json
{
  "aggregations": {
    "pct": {
      "values": {
        "50.0": 200.0
      }
    }
  }
}
```

## Sort or limit buckets with a pipeline aggregation

Use `bucket_sort` to sort `terms` buckets by a sub-aggregation metric and return only the top bucket.

```bash
curl -s -X POST 'http://127.0.0.1:9200/sales/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 0,
    "aggs": {
      "by_region": {
        "terms": {"field": "region", "size": 10},
        "aggs": {
          "total": {"sum": {"field": "amount"}},
          "top_region": {
            "bucket_sort": {
              "sort": [{"total": {"order": "desc"}}],
              "size": 1
            }
          }
        }
      }
    }
  }'
```

Response:

```json
{
  "aggregations": {
    "by_region": {
      "buckets": [
        {
          "key": "eu",
          "doc_count": 3,
          "total": {"value": 600.0}
        }
      ]
    }
  }
}
```
