# Log Shippers & Grafana E2E CI Harness

Containerized verification stack running four unmodified upstream production
log shippers and visualization tools against a TLS + Security-enabled Quorix
`3.10.1` (`Lucene 10.6.0`) node:

| Component | Upstream Image | Config |
|---|---|---|
| Fluent Bit (`out_opensearch`) | `cr.fluentbit.io/fluent/fluent-bit:3.2` | `fluent-bit/fluent-bit.conf` |
| Logstash (`logstash-output-opensearch`) | `opensearchproject/logstash-oss-with-opensearch-output-plugin:8.9.0` | `logstash/logstash.conf` |
| OpenSearch Data Prepper (`opensearch` sink) | `opensearchproject/data-prepper:2.11.0` | `data-prepper/pipelines.yaml` |
| Grafana OpenSearch Datasource | `grafana/grafana:11.4.0` + `grafana-opensearch-datasource` | `grafana/provisioning/datasources/quorix.yaml`, `grafana/verify-panels.sh` |

## Running with Docker Compose

```bash
export QUORIX_IMAGE=quorix:1.0.0   # built with: docker build -f docker/Dockerfile -t quorix:1.0.0 .
export QUORIX_ADMIN_PASSWORD='choose-a-password'   # becomes the password of the first admin (user: admin)
docker compose -f docker/shippers/docker-compose.yml up --abort-on-container-exit
```

## Notes

- All upstream configs target `https://quorix:9200` with TLS verification relaxed
  only for self-signed certificates inside the isolated CI Docker network.
- Fluent Bit uses `Suppress_Type_Name On`, `Include_Tag_Key On`, and
  `Compress gzip` over `_bulk` NDJSON.
- Logstash performs version sniffing (`GET /`), `_index_template` management,
  and batched `_bulk` ingestion with `@timestamp` and structured metadata.
- Data Prepper exposes OTel trace (`21890`) and log (`2021`) pipelines writing
  to `otel-v1-apm-span-*` and `logs-otel-v1-*`.
- For fast local wire-protocol verification without Docker, run:
  ```bash
  cargo nextest run -p quorix-conformance --test it shippers_e2e::
  ```
