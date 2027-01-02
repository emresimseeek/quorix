# Analysis and Turkish Text

This page covers testing analyzers, configuring custom analyzers, and analyzing Turkish text in Quorix 1.3.

## Test an analyzer with _analyze

Run `_analyze` to inspect the tokens produced by the built-in `standard` analyzer.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_analyze' \
  -H 'Content-Type: application/json' \
  -d '{"analyzer": "standard", "text": "Fast Rust Search 1.3!"}'
```

Response:

```json
{
  "tokens": [
    {"token": "fast", "position": 0},
    {"token": "rust", "position": 1},
    {"token": "search", "position": 2},
    {"token": "1.3", "position": 3}
  ]
}
```

## Analyze Turkish text

Use the built-in `turkish` analyzer to apply Turkish casing (`İ` to `i`, `I` to `ı`), Turkish stopwords, and Snowball Turkish stemming.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_analyze' \
  -H 'Content-Type: application/json' \
  -d '{"analyzer": "turkish", "text": "İstanbul Iğdır kitaplar"}'
```

Response:

```json
{
  "tokens": [
    {"token": "istanbul", "position": 0},
    {"token": "ık", "position": 1},
    {"token": "kitap", "position": 2}
  ]
}
```

## Create an index with a custom Turkish analyzer

Combine the `standard` tokenizer with a `lowercase` filter using `"language": "turkish"` and optional `asciifolding` when you want Turkish casing without stemming.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/tr-docs' \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {
      "number_of_shards": 1,
      "number_of_replicas": 0,
      "analysis": {
        "filter": {
          "tr_lower": {
            "type": "lowercase",
            "language": "turkish"
          }
        },
        "analyzer": {
          "tr_custom": {
            "type": "custom",
            "tokenizer": "standard",
            "filter": ["tr_lower"]
          }
        }
      }
    },
    "mappings": {
      "properties": {
        "title": {
          "type": "text",
          "analyzer": "turkish"
        },
        "city": {
          "type": "text",
          "analyzer": "tr_custom"
        }
      }
    }
  }'
```

Response:

```json
{
  "acknowledged": true,
  "index": "tr-docs"
}
```

## Match Turkish uppercase dotted and dotless I

Index a document and query it with uppercase `İSTANBUL` and `IĞDIR` using `match`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/tr-docs/_doc/1?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"title": "İstanbul Iğdır", "city": "İstanbul Iğdır"}'
```

Response:

```json
{
  "_index": "tr-docs",
  "_id": "1",
  "result": "created"
}
```

Search with `match` on `title` for `İSTANBUL`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/tr-docs/_search' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"match": {"title": "İSTANBUL"}}}'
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

Search with `match` on `title` for `IĞDIR`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/tr-docs/_search' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"match": {"title": "IĞDIR"}}}'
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

Search with `match` on the unstemmed `city` field for `IĞDIR`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/tr-docs/_search' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"match": {"city": "IĞDIR"}}}'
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

## Define synonyms with a synonym filter

Create an index with an inline `synonym` filter so searching for `search` also matches `find`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/syn-docs' \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {
      "number_of_shards": 1,
      "number_of_replicas": 0,
      "analysis": {
        "filter": {
          "my_syn": {
            "type": "synonym",
            "synonyms": ["search, find"]
          }
        },
        "analyzer": {
          "syn_analyzer": {
            "tokenizer": "standard",
            "filter": ["lowercase", "my_syn"]
          }
        }
      }
    },
    "mappings": {
      "properties": {
        "body": {
          "type": "text",
          "analyzer": "syn_analyzer"
        }
      }
    }
  }'
```

Response:

```json
{
  "acknowledged": true
}
```

Index a document with `find` and search for `search`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/syn-docs/_doc/1?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"body": "Quick way to find documents"}'
```

Response:

```json
{
  "result": "created"
}
```

```bash
curl -s -X POST 'http://127.0.0.1:9200/syn-docs/_search' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"match": {"body": "search"}}}'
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
