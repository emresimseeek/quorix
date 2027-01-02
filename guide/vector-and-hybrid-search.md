# Vector and Hybrid Search

This page covers `knn_vector` mappings, compression levels, filtered k-NN search, and hybrid BM25 + vector search pipelines in Quorix 1.3.

## Create a k-NN index

Enable `index.knn: true` and define a `knn_vector` field. For compression, use `compression_level` (`1x` to `32x`); `method.parameters.encoder` (`sq`, `pq`, `binary`) is rejected with HTTP `400`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/items' \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {
      "number_of_shards": 1,
      "number_of_replicas": 0,
      "index.knn": true
    },
    "mappings": {
      "properties": {
        "title": {"type": "text"},
        "category": {"type": "keyword"},
        "embedding": {
          "type": "knn_vector",
          "dimension": 3,
          "method": {
            "name": "hnsw",
            "space_type": "l2",
            "engine": "lucene",
            "parameters": {
              "m": 16,
              "ef_construction": 100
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
  "acknowledged": true,
  "index": "items"
}
```

## Index vector documents

Load three documents with 3-dimensional vectors.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_bulk?refresh=true' \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary $'{"index":{"_index":"items","_id":"1"}}\n{"title":"Red running shoe","category":"shoes","embedding":[1.0,0.0,0.0]}\n{"index":{"_index":"items","_id":"2"}}\n{"title":"Blue trail shoe","category":"shoes","embedding":[0.9,0.1,0.0]}\n{"index":{"_index":"items","_id":"3"}}\n{"title":"Canvas backpack","category":"bags","embedding":[0.0,0.0,1.0]}\n'
```

Response:

```json
{
  "errors": false
}
```

## Run a k-NN query

Find the two closest vectors to `[1.0, 0.0, 0.0]`. Quorix returns at most `k` hits per shard.

```bash
curl -s -X POST 'http://127.0.0.1:9200/items/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 2,
    "_source": ["title", "category"],
    "query": {
      "knn": {
        "embedding": {
          "vector": [1.0, 0.0, 0.0],
          "k": 2
        }
      }
    }
  }'
```

Response:

```json
{
  "hits": {
    "hits": [
      {"_id": "1"},
      {"_id": "2"}
    ]
  }
}
```

## Filter a k-NN query

Add a `filter` clause inside `knn` to restrict nearest neighbors to matching documents.

```bash
curl -s -X POST 'http://127.0.0.1:9200/items/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 1,
    "_source": ["title", "category"],
    "query": {
      "knn": {
        "embedding": {
          "vector": [1.0, 0.0, 0.0],
          "k": 1,
          "filter": {
            "term": {"category": "bags"}
          }
        }
      }
    }
  }'
```

Response:

```json
{
  "hits": {
    "hits": [
      {"_id": "3"}
    ]
  }
}
```

## Combine BM25 and vector search with a hybrid pipeline

Create a search pipeline using `normalization-processor` with `min_max` normalization and `arithmetic_mean` combination.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/_search/pipeline/hybrid-pipe' \
  -H 'Content-Type: application/json' \
  -d '{
    "description": "Min-max hybrid fusion",
    "phase_results_processors": [
      {
        "normalization-processor": {
          "normalization": {
            "technique": "min_max"
          },
          "combination": {
            "technique": "arithmetic_mean",
            "parameters": {
              "weights": [0.4, 0.6]
            }
          }
        }
      }
    ]
  }'
```

Response:

```json
{
  "acknowledged": true
}
```

Run a `hybrid` query with `?search_pipeline=hybrid-pipe` combining a `match` clause and a `knn` clause.

```bash
curl -s -X POST 'http://127.0.0.1:9200/items/_search?search_pipeline=hybrid-pipe' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 2,
    "_source": ["title"],
    "query": {
      "hybrid": {
        "queries": [
          {"match": {"title": "trail shoe"}},
          {"knn": {"embedding": {"vector": [0.9, 0.1, 0.0], "k": 2}}}
        ]
      }
    }
  }'
```

Response:

```json
{
  "hits": {
    "hits": [
      {"_id": "2"},
      {"_id": "1"}
    ]
  }
}
```

## Fuse results with reciprocal rank fusion (RRF)

Create a search pipeline with `score-ranker-processor` and `rrf` to combine rankings without relying on raw score scales.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/_search/pipeline/rrf-pipe' \
  -H 'Content-Type: application/json' \
  -d '{
    "phase_results_processors": [
      {
        "score-ranker-processor": {
          "combination": {
            "technique": "rrf",
            "rank_constant": 60
          }
        }
      }
    ]
  }'
```

Response:

```json
{
  "acknowledged": true
}
```

Run the `hybrid` query with `?search_pipeline=rrf-pipe`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/items/_search?search_pipeline=rrf-pipe' \
  -H 'Content-Type: application/json' \
  -d '{
    "size": 2,
    "_source": ["title"],
    "query": {
      "hybrid": {
        "queries": [
          {"match": {"title": "shoe"}},
          {"knn": {"embedding": {"vector": [1.0, 0.0, 0.0], "k": 2}}}
        ]
      }
    }
  }'
```

Response:

```json
{
  "hits": {
    "hits": [
      {"_id": "1"},
      {"_id": "2"}
    ]
  }
}
```
