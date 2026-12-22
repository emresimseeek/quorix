# Official OpenSearch Client E2E Matrix

Containerized verification matrix running all five unmodified official OpenSearch client
SDKs against a TLS + Security-enabled Quorix `3.10.1` (`Lucene 10.6.0`) node:

| Directory | SDK | Coverage |
|---|---|---|
| `opensearch-rs/` | `opensearch` (Rust) | Handshake, `_nodes/_all/http`, gzip `_bulk`, `_search`, aggs, SQL, PPL, Scroll, PIT, `400`/`401`/`403`/`404`/`409`/`429` |
| `opensearch-py/` | `opensearch-py` (Python) | Handshake, sniffing, `http_compress=True`, `helpers.bulk`, `_search`, aggs, k-NN, SQL, PPL, Scroll, PIT, typed exceptions |
| `opensearch-js/` | `@opensearch-project/opensearch` (Node.js) | Handshake, sniffing, gzip compression, `helpers.bulk`, `_search`, aggs, SQL, PPL, Scroll, PIT, `ResponseError` mapping |
| `opensearch-go/` | `opensearch-go/v4` (Go) | Handshake, `_nodes/_all/http`, `_bulk`, `_search`, aggs, SQL, PPL, Scroll, PIT, error envelope decoding |
| `opensearch-java/` | `opensearch-java` (Java 21) | Strict Jackson deserialization (`FAIL_ON_UNKNOWN_PROPERTIES=true`), handshake, sniffing, `_bulk`, `_search`, aggs, Scroll, PIT, `OpenSearchException` |

## Running

```bash
export QUORIX_IMAGE=quorix:1.0.0   # built with: docker build -f docker/Dockerfile -t quorix:1.0.0 .
export QUORIX_ADMIN_PASSWORD='choose-a-password'   # becomes the password of the first admin (user: admin)
docker compose -f docker/clients/docker-compose.yml up --abort-on-container-exit
```

## Notes

- All client scripts accept `QUORIX_URL` (default `https://quorix:9200`), `QUORIX_USER`, and
  `QUORIX_PASSWORD`.
- Self-signed CI TLS certificates are allowed inside the isolated Docker Compose network.
- For fast local verification without Docker, run:
  ```bash
  cargo nextest run -p quorix-conformance --test it official_clients::
  ```
