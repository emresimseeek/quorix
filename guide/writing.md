# Writing Documents

This page covers creating, updating, versioning, refreshing, transforming, and deleting documents in Quorix 1.3.0.

## Create an index for examples

Create a `books` index with one shard and zero replicas so health stays `green` on a single node.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/books' \
  -H 'Content-Type: application/json' \
  -d '{
    "settings": {
      "number_of_shards": 1,
      "number_of_replicas": 0
    },
    "mappings": {
      "properties": {
        "title": {"type": "text"},
        "author": {"type": "keyword"},
        "year": {"type": "integer"},
        "tags": {"type": "keyword"},
        "in_stock": {"type": "boolean"}
      }
    }
  }'
```

Response:

```json
{
  "acknowledged": true,
  "index": "books"
}
```

## Index a document with an explicit ID

Store a document with ID `1` and make it searchable immediately with `refresh=true`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/books/_doc/1?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"title": "Systems Programming", "author": "ada", "year": 2024, "tags": ["rust"], "in_stock": true}'
```

Response:

```json
{
  "_index": "books",
  "_id": "1",
  "_version": 1,
  "result": "created"
}
```

## Index a document with a generated ID

Send a `POST` request without an ID to let Quorix generate one.

```bash
curl -s -X POST 'http://127.0.0.1:9200/books/_doc?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"title": "Search Internals", "author": "grace", "year": 2025, "tags": ["search"], "in_stock": true}'
```

Response:

```json
{
  "_index": "books",
  "_version": 1,
  "result": "created"
}
```

## Read a document by ID

Fetch document `1` and its stored `_source`.

```bash
curl -s 'http://127.0.0.1:9200/books/_doc/1'
```

Response:

```json
{
  "_index": "books",
  "_id": "1",
  "found": true,
  "_source": {
    "title": "Systems Programming",
    "author": "ada",
    "year": 2024,
    "tags": ["rust"],
    "in_stock": true
  }
}
```

## Write multiple documents with bulk

Use `_bulk` with NDJSON (one JSON object per line, trailing newline required) to index, create, update, and delete documents in one request.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_bulk?refresh=true' \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary $'{"index":{"_index":"books","_id":"2"}}\n{"title":"Distributed Systems","author":"leslie","year":2023,"tags":["cluster"],"in_stock":true}\n{"create":{"_index":"books","_id":"3"}}\n{"title":"Database Design","author":"edgar","year":2022,"tags":["storage"],"in_stock":false}\n{"update":{"_index":"books","_id":"2"}}\n{"doc":{"year":2024}}\n'
```

Response:

```json
{
  "errors": false,
  "items": [
    {"index": {"_index": "books", "_id": "2", "status": 201, "result": "created"}},
    {"create": {"_index": "books", "_id": "3", "status": 201, "result": "created"}},
    {"update": {"_index": "books", "_id": "2", "status": 200, "result": "updated"}}
  ]
}
```

## Update part of a document

Merge new fields into an existing document without resending the whole `_source`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/books/_update/1?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"doc": {"in_stock": false}}'
```

Response:

```json
{
  "_index": "books",
  "_id": "1",
  "_version": 2,
  "result": "updated"
}
```

## Update or insert with doc_as_upsert

Create the document from `doc` when the ID does not exist yet.

```bash
curl -s -X POST 'http://127.0.0.1:9200/books/_update/10?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{
    "doc": {"title": "Indexing Guide", "author": "lin", "year": 2026, "in_stock": true},
    "doc_as_upsert": true
  }'
```

Response:

```json
{
  "_index": "books",
  "_id": "10",
  "_version": 1,
  "result": "created"
}
```

## Guard updates with optimistic concurrency

Pass `if_seq_no` and `if_primary_term` from a previous read or write so stale updates fail with HTTP `409`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/books/_doc/1?if_seq_no=0&if_primary_term=1' \
  -H 'Content-Type: application/json' \
  -d '{"title": "Stale Write"}'
```

Response:

```json
{
  "status": 409,
  "error": {
    "type": "version_conflict_engine_exception"
  }
}
```

## Use external versioning

Accept a write only when the supplied `version` is strictly greater than the stored version.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/books/_doc/20?version=5&version_type=external&refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"title": "External v5", "author": "sam", "year": 2026, "in_stock": true}'
```

Response:

```json
{
  "_index": "books",
  "_id": "20",
  "_version": 5,
  "result": "created"
}
```

## Refresh an index explicitly

Avoid passing `refresh=true` on every production write. Call `_refresh` once after a batch when you need writes to become searchable immediately.

```bash
curl -s -X POST 'http://127.0.0.1:9200/books/_refresh'
```

Response:

```json
{
  "_shards": {
    "total": 1,
    "successful": 1,
    "failed": 0
  }
}
```

## Create and test an ingest pipeline

Create a pipeline that lowercases `author` and sets a default `source` field.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/_ingest/pipeline/normalize' \
  -H 'Content-Type: application/json' \
  -d '{
    "description": "Normalize author and add source",
    "processors": [
      {"lowercase": {"field": "author"}},
      {"set": {"field": "origin", "value": "import"}}
    ]
  }'
```

Response:

```json
{
  "acknowledged": true
}
```

Test the pipeline with `_simulate` without writing to an index.

```bash
curl -s -X POST 'http://127.0.0.1:9200/_ingest/pipeline/normalize/_simulate' \
  -H 'Content-Type: application/json' \
  -d '{"docs": [{"_source": {"title": "New Book", "author": "ADA"}}]}'
```

Response:

```json
{
  "docs": [
    {
      "doc": {
        "_source": {
          "title": "New Book",
          "author": "ada",
          "origin": "import"
        }
      }
    }
  ]
}
```

Write a document through the pipeline using `?pipeline=normalize`.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/books/_doc/30?pipeline=normalize&refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"title": "Pipeline Book", "author": "ALAN", "year": 2025, "in_stock": true}'
```

Response:

```json
{
  "_index": "books",
  "_id": "30",
  "result": "created"
}
```

## Update documents by query

Update every matching document using a Painless script.

```bash
curl -s -X POST 'http://127.0.0.1:9200/books/_update_by_query?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{
    "script": {
      "source": "ctx._source.in_stock = true",
      "lang": "painless"
    },
    "query": {
      "term": {"in_stock": false}
    }
  }'
```

Response:

```json
{
  "updated": 2,
  "version_conflicts": 0,
  "failures": []
}
```

## Delete documents by query

Delete all documents matching a query.

```bash
curl -s -X POST 'http://127.0.0.1:9200/books/_delete_by_query?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"term": {"author": "sam"}}}'
```

Response:

```json
{
  "deleted": 1,
  "version_conflicts": 0,
  "failures": []
}
```

## Delete a single document

Remove document `30` by ID.

```bash
curl -s -X DELETE 'http://127.0.0.1:9200/books/_doc/30?refresh=true'
```

Response:

```json
{
  "_index": "books",
  "_id": "30",
  "result": "deleted"
}
```
