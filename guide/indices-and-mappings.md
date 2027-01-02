# Indices and Mappings

This page shows how to create indices, define mappings and multi-fields, query nested objects, manage aliases, create templates, and use data streams in Quorix 1.3.0.

## Create an index with settings and mappings

Set `number_of_shards: 1` and `number_of_replicas: 0` on a single node so cluster health is `green`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/products' \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {
      "number_of_shards": 1,
      "number_of_replicas": 0
    },
    "mappings": {
      "properties": {
        "name": {
          "type": "text",
          "fields": {
            "raw": {"type": "keyword"}
          }
        },
        "price": {"type": "double"},
        "variants": {
          "type": "nested",
          "properties": {
            "color": {"type": "keyword"},
            "stock": {"type": "integer"}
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
  "shards_acknowledged": true,
  "index": "products"
}
```

## Read index settings and mappings

Inspect the current mapping and settings of `products`.

```bash
curl -s 'http://127.0.0.1:9200/products/_mapping'
```

Response:

```json
{
  "products": {
    "mappings": {
      "properties": {
        "price": {"type": "double"}
      }
    }
  }
}
```

## Add a field to an existing mapping

Add a `category` keyword field without reindexing. Existing field types cannot be changed in place.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/products/_mapping' \
  -H 'Content-Type: application/json' \
  -d '{
    "properties": {
      "category": {"type": "keyword"}
    }
  }'
```

Response:

```json
{
  "acknowledged": true
}
```

## Query multi-fields and nested objects

Index a product with two variants so the `color` and `stock` fields stay paired inside each object.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/products/_doc/1?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "Trail Shoe",
    "price": 120.5,
    "category": "shoes",
    "variants": [
      {"color": "red", "stock": 0},
      {"color": "blue", "stock": 10}
    ]
  }'
```

Response:

```json
{
  "_index": "products",
  "_id": "1",
  "result": "created"
}
```

Match only products that have a single variant which is both `blue` and in stock.

```bash
curl -s -X POST 'http://127.0.0.1:9200/products/_search' \
  -H 'Content-Type: application/json' \
  -d '{
    "query": {
      "nested": {
        "path": "variants",
        "query": {
          "bool": {
            "filter": [
              {"term": {"variants.color": "blue"}},
              {"range": {"variants.stock": {"gt": 0}}}
            ]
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
    "total": {"value": 1, "relation": "eq"}
  }
}
```

Use the `name.raw` keyword multi-field for exact sorting or exact matches.

```bash
curl -s -X POST 'http://127.0.0.1:9200/products/_search' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"term": {"name.raw": "Trail Shoe"}}}'
```

Response:

```json
{
  "hits": {
    "total": {"value": 1, "relation": "eq"}
  }
}
```

## Create and swap aliases

Attach a filtered alias `shoes` pointing to `products`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_aliases' \
  -H 'Content-Type: application/json' \
  -d '{
    "actions": [
      {
        "add": {
          "index": "products",
          "alias": "shoes",
          "filter": {"term": {"category": "shoes"}}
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

Query through the `shoes` alias.

```bash
curl -s 'http://127.0.0.1:9200/shoes/_count'
```

Response:

```json
{
  "count": 1
}
```

## Create an index template

Define a composable template that applies settings and mappings to any new index matching `events-*`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/_index_template/events-template' \
  -H 'Content-Type: application/json' \
  -d '{
    "index_patterns": ["events-*"],
    "template": {
      "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0
      },
      "mappings": {
        "properties": {
          "@timestamp": {"type": "date"},
          "service": {"type": "keyword"},
          "message": {"type": "text"}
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

## Create and write to a data stream

Create an index template with `data_stream: {}` matching `app-logs*`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/_index_template/app-logs-template' \
  -H 'Content-Type: application/json' \
  -d '{
    "index_patterns": ["app-logs*"],
    "data_stream": {},
    "template": {
      "settings": {
        "number_of_shards": 1,
        "number_of_replicas": 0
      },
      "mappings": {
        "properties": {
          "@timestamp": {"type": "date"},
          "level": {"type": "keyword"},
          "message": {"type": "text"}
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

Create the data stream and append a document with `@timestamp`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/_data_stream/app-logs'
```

Response:

```json
{
  "acknowledged": true
}
```

Append an event to the data stream using `POST` (data streams require `create` operations with `@timestamp`).

```bash
curl -s -X POST 'http://127.0.0.1:9200/app-logs/_doc?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"@timestamp": "2026-06-01T12:00:00Z", "level": "info", "message": "started"}'
```

Response:

```json
{
  "result": "created"
}
```

## Delete an index

Remove the `products` index and its alias.

```bash
curl -s -X DELETE 'http://127.0.0.1:9200/products'
```

Response:

```json
{
  "acknowledged": true
}
```
