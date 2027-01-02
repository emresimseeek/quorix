# Getting Started with Docker

This page shows how to start Quorix 1.3 in Docker, send your first requests, and stop it cleanly.

## Start a single node

Always write the security choice explicitly: pass `plugins.security.disabled=true` for a local node without login, and publish port `9200` on loopback (`127.0.0.1`) only.

```bash
docker run -d --name quorix \
  -p 127.0.0.1:9200:9200 \
  -e plugins.security.disabled=true \
  -v quorix-data:/var/lib/quorix/data \
  ghcr.io/emresimseeek/quorix:1.3
```

To require login and TLS instead, set `plugins.security.disabled=false`, provide `http.tls.cert` and `http.tls.key`, and set `QUORIX_INITIAL_ADMIN_PASSWORD`. See [Security](security.md).

## Check that the node is running

Query the root endpoint to verify the server responds and reports OpenSearch 3.10.1 compatibility.

```bash
curl -s http://127.0.0.1:9200/
```

Response:

```json
{
  "version": {
    "distribution": "opensearch",
    "number": "3.10.1",
    "lucene_version": "10.6.0"
  },
  "tagline": "The OpenSearch Project: https://opensearch.org/"
}
```

## Check cluster health

Request cluster health to see the node status and shard counts. On a single node, indices with the default `number_of_replicas: 1` stay `yellow`; with no indices, status is `green`.

```bash
curl -s http://127.0.0.1:9200/_cluster/health
```

Response:

```json
{
  "status": "green",
  "number_of_nodes": 1
}
```

## Write and search a document

Create a document in a `books` index with `refresh=true` so it is immediately searchable.

```bash
curl -s -X PUT 'http://127.0.0.1:9200/books/_doc/1?refresh=true' \
  -H 'Content-Type: application/json' \
  -d '{"title": "Rust search engine"}'
```

Response:

```json
{
  "_index": "books",
  "_id": "1",
  "result": "created"
}
```

Search the `books` index for `rust`.

```bash
curl -s -X POST 'http://127.0.0.1:9200/books/_search' \
  -H 'Content-Type: application/json' \
  -d '{"query": {"match": {"title": "rust"}}}'
```

Response:

```json
{
  "hits": {
    "total": {
      "value": 1,
      "relation": "eq"
    },
    "hits": [
      {
        "_index": "books",
        "_id": "1",
        "_source": {
          "title": "Rust search engine"
        }
      }
    ]
  }
}
```

## Run with Docker Compose

From a clone of the repository, start a single node with a 2 GiB memory limit and persistent volume using `docker/compose.yml`.

```bash
docker compose -f docker/compose.yml up -d
```

## Start a three-node cluster

From a clone of the repository, start three nodes on `127.0.0.1:9200`, `9201`, and `9202`.

```bash
docker compose -f docker/compose.cluster.yml up -d --wait
```

See [deploy/README.md](../deploy/README.md) for adding, removing, and securing cluster nodes.

## Stop and remove the container

Stop and remove the container while keeping the `quorix-data` volume.

```bash
docker rm -f quorix
```

Remove the volume as well if you want to delete all stored data.

```bash
docker volume rm quorix-data
```
