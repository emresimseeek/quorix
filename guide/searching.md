# Searching

This page covers full-text search, filters, sorting, pagination with `search_after` and point in time, highlighting, suggestions, and document counts in Quorix 1.3.0.

## Create sample data

Create an `articles` index with one shard and zero replicas, then load four documents.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/articles' \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {"number_of_shards": 1, "number_of_replicas": 0},
    "mappings": {
      "properties": {
        "title": {"type": "text"},
        "body": {"type": "text"},
        "category": {"type": "keyword"},
        "year": {"type": "integer"},
        "published": {"type": "boolean"}
      }
    }
  }'
```

Response:

```json
{
  "acknowledged": true,
  "index": "articles"
}
```

Load four documents with `_bulk?refresh=true`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_bulk?refresh=true' \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary $'{"index":{"_index":"articles","_id":"1"}}\n{"title":"Rust search engine","body":"Fast full text search written in Rust.","category":"search","year":2024,"published":true}\n{"index":{"_index":"articles","_id":"2"}}\n{"title":"Vector indexing guide","body":"Quantized HNSW vectors for semantic search.","category":"vector","year":2025,"published":true}\n{"index":{"_index":"articles","_id":"3"}}\n{"title":"Cluster replication notes","body":"Raft metadata and shard recovery in clusters.","category":"ops","year":2025,"published":true}\n{"index":{"_index":"articles","_id":"4"}}\n{"title":"Draft search benchmark","body":"Internal draft notes about search speed.","category":"search","year":2026,"published":false}\n'
```

Response:

```json
{
  "errors": false
}
```

## Full-text search with match

Find documents whose analyzed `title` matches `rust` or `engine`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"match": {"title": "rust engine"}}}'
```

Response:

```json
{
  "hits": {
    "total": {"value": 1, "relation": "eq"},
    "hits": [
      {"_id": "1", "_source": {"title": "Rust search engine"}}
    ]
  }
}
```

## Search across multiple fields

Use `multi_match` to search `title` and `body`, giving `title` twice the weight.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "query": {
      "multi_match": {
        "query": "search",
        "fields": ["title^2", "body"]
      }
    }
  }'
```

Response:

```json
{
  "hits": {
    "total": {"value": 3, "relation": "eq"}
  }
}
```

## Match an exact phrase

Match words in the exact order they appear using `match_phrase`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"match_phrase": {"body": "full text search"}}}'
```

Response:

```json
{
  "hits": {
    "total": {"value": 1, "relation": "eq"},
    "hits": [{"_id": "1"}]
  }
}
```

## Combine queries and filters with bool

Use `must` for scored matches, `filter` for exact non-scoring matches, and `must_not` to exclude documents.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "query": {
      "bool": {
        "must": [{"match": {"body": "search"}}],
        "filter": [{"term": {"published": true}}],
        "must_not": [{"term": {"category": "vector"}}]
      }
    }
  }'
```

Response:

```json
{
  "hits": {
    "total": {"value": 1, "relation": "eq"},
    "hits": [{"_id": "1"}]
  }
}
```

## Filter by range

Select documents with `year` between `2025` and `2026` inclusive.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "query": {
      "bool": {
        "filter": [
          {"range": {"year": {"gte": 2025, "lte": 2026}}},
          {"term": {"published": true}}
        ]
      }
    },
    "sort": [{"year": "asc"}, {"_id": "asc"}]
  }'
```

Response:

```json
{
  "hits": {
    "total": {"value": 2, "relation": "eq"},
    "hits": [{"_id": "2"}, {"_id": "3"}]
  }
}
```

## Sort results

Sort by `year` descending, breaking ties by `category` ascending.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 2,
    "_source": ["title", "year", "category"],
    "sort": [
      {"year": {"order": "desc"}},
      {"category": {"order": "asc"}}
    ]
  }'
```

Response:

```json
{
  "hits": {
    "hits": [
      {"_id": "4", "sort": [2026, "search"]},
      {"_id": "3", "sort": [2025, "ops"]}
    ]
  }
}
```

## Paginate small result sets with from and size

Skip the first two hits and return the next two.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "from": 2,
    "size": 2,
    "sort": [{"year": "asc"}, {"category": "asc"}],
    "_source": ["title"]
  }'
```

Response:

```json
{
  "hits": {
    "hits": [{"_id": "2"}, {"_id": "4"}]
  }
}
```

## Paginate deeply with point in time and search_after

Open a point in time (PIT) so pages come from a consistent snapshot, even while documents are written.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search/point_in_time?keep_alive=1m'
```

Response:

```json
{
  "pit_id": "..."
}
```

Fetch the first page sorted by `year` and `_shard_doc` (the tie-breaker appended for PIT searches).

```bash
curl -s -X POST 'http://127.0.0.1:9200/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 2,
    "pit": {"id": "'"$PIT_ID"'", "keep_alive": "1m"},
    "sort": [{"year": "asc"}, {"_shard_doc": "asc"}],
    "_source": ["title", "year"]
  }'
```

Response:

```json
{
  "hits": {
    "hits": [{"_id": "1"}, {"_id": "2"}]
  }
}
```

Pass the last hit's `sort` array as `search_after` to read the next page.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 2,
    "pit": {"id": "'"$PIT_ID"'", "keep_alive": "1m"},
    "sort": [{"year": "asc"}, {"_shard_doc": "asc"}],
    "search_after": [2025, 1],
    "_source": ["title", "year"]
  }'
```

Response:

```json
{
  "hits": {
    "hits": [{"_id": "3"}, {"_id": "4"}]
  }
}
```

Close the point in time when finished to free resources.

```bash
curl -s -X DELETE 'http://127.0.0.1:9200/_search/point_in_time' \
  -H 'Content-Type: application/json' \
  -d '{"pit_id": ["'"$PIT_ID"'"]}'
```

Response:

```json
{
  "pits": [
    {
      "pit_id": "...",
      "successful": true
    }
  ]
}
```

## Highlight matching terms

Return snippets with matching terms wrapped in `<em>` tags.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "query": {"match": {"body": "quantized"}},
    "highlight": {
      "fields": {"body": {}}
    }
  }'
```

Response:

```json
{
  "hits": {
    "hits": [
      {
        "_id": "2",
        "highlight": {
          "body": ["<em>Quantized</em> HNSW vectors for semantic search."]
        }
      }
    ]
  }
}
```

## Suggest spelling corrections

Use the term suggester to find close terms for a misspelled word.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 0,
    "suggest": {
      "title-suggest": {
        "text": "serch",
        "term": {"field": "title"}
      }
    }
  }'
```

Response:

```json
{
  "suggest": {
    "title-suggest": [
      {
        "text": "serch",
        "options": [
          {"text": "search"}
        ]
      }
    ]
  }
}
```

## Count matching documents

Use `_count` when you only need the number of matching documents.

```bash
curl -s -X POST 'http://127.0.0.1:9200/articles/_count' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"term": {"published": true}}}'
```

Response:

```json
{
  "count": 3
}
```
