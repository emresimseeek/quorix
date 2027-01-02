<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="Quorix" src="assets/logo.svg" width="340">
  </picture>
</h1>

<p align="center"><strong>A search, vector and analytics server written in Rust, compatible with the OpenSearch 3.10.1 REST API.</strong></p>

<p align="center">
  <a href="https://github.com/emresimseeek/quorix/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/emresimseeek/quorix/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/emresimseeek/quorix/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/emresimseeek/quorix"></a>
  <a href="LICENSE-APACHE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Rust 1.100.1" src="https://img.shields.io/badge/rust-1.100.1-orange">
</p>

> **Latest release: [1.3.0](CHANGELOG.md).** Start with the [user guide](guide/README.md). Quorix runs alone or as a [cluster](deploy/README.md) of several nodes. Read the
> [known differences](guide/known-differences.md) from OpenSearch before you move an application to it.

Quorix is a from-scratch Rust implementation of the OpenSearch 3.10.1 REST API. It runs as one native binary
without a JVM, stores data in its own segment format, and aims to work with existing OpenSearch clients.

- Query DSL with BM25 scoring, aggregations, highlighting, data streams, templates and aliases
- k-NN vector search (HNSW, quantized compression levels with disk rescoring) and hybrid BM25 + vector fusion
- Painless scripting, plus SQL and PPL on Apache DataFusion
- Direct-I/O write-ahead log, immutable segments and low memory use
- Clusters of three or more nodes: every index has replicas on other nodes, a failed node is replaced by a
  copy, and nodes can be added or removed while it runs (Docker Compose, Helm, or plain processes)
- TLS, roles, document/field-level security, audit log, snapshots, Prometheus and OTLP metrics
- `quorix migrate` subcommands for moving data from an existing OpenSearch 3.x cluster

## Quickstart

```bash
docker run -d --name quorix -p 127.0.0.1:9200:9200 -v quorix-data:/var/lib/quorix/data ghcr.io/emresimseeek/quorix:1.3.0

curl -s localhost:9200/
curl -s -XPOST 'localhost:9200/books/_doc/1?refresh=true' -H 'Content-Type: application/json' -d '{"title":"Rust search"}'
curl -s localhost:9200/books/_search -H 'Content-Type: application/json' -d '{"query":{"match":{"title":"rust"}}}'
```

The image is for x86_64 and arm64. Each [release](https://github.com/emresimseeek/quorix/releases) also has Linux
binaries with checksums. To build the image yourself: `docker build -f docker/Dockerfile -t quorix:1.3.0 .`

Security is off by default: publish on `127.0.0.1` only. To require login add `-e plugins.security.disabled=false
-e QUORIX_INITIAL_ADMIN_PASSWORD=<password>` plus TLS (`http.tls.cert`, `http.tls.key`); the first user is `admin`.
From a clone of this repository: `docker compose -f docker/compose.yml up -d`, or `cargo run --release -p quorix-cli -- -E path.data=./data`.
Three nodes: `docker compose -f docker/compose.cluster.yml up -d --wait`; see [deploy/README.md](deploy/README.md).

## Configuration

Settings use OpenSearch names: `--config <file>` (`quorix.yml` or `opensearch.yml`), overridden by environment
variables named like the setting (`node.name=a`, `path.data=/x`) and then by repeatable `-E key=value`. Unknown keys
are ignored; `--check-config` reports which keys of an `opensearch.yml` are supported, mapped or ignored.

| Setting | Default | Meaning |
| --- | --- | --- |
| `cluster.name`, `node.name` | `quorix-cluster`, `quorix-node-1` | identity |
| `network.host`, `http.port` | `127.0.0.1`, `9200` | REST listener (`http.host` overrides the host; the image sets `0.0.0.0`) |
| `path.data`, `path.logs`, `path.repo` | `./data`, unset, unset | data, log and snapshot directories (`path.repo` takes a list) |
| `plugins.security.disabled` | security off | set to `false` to enforce security (TLS keys: `http.tls.*`) |
| `plugins.security.compliance.salt` | built-in salt | 16 characters that salt masked values, the same on all nodes |

Docker: arguments after the image name replace the default ones (see `CMD` in `docker/Dockerfile`); environment
variables such as `-e node.name=a` do not. A node without security refuses to listen beyond loopback unless
`quorix.insecure.allow_remote=true` is set, which the image does; the published port decides who can reach it.

## Compatibility

Answers are compared with a real OpenSearch 3.10.1 node before each release. The main differences; the full list is in the
[changelog](CHANGELOG.md#known-differences):

- indices created before 1.0.6 are not split over nodes until `POST /{index}/_convert_shards` is run in a cluster; on those unsplit indices, each copy is complete, the same `_id` written with two routings is one document, and `_cat/shards` shows the index document count on every shard
- index files are Quorix segments: OpenSearch data directories are not read (`quorix migrate snapshot-import` imports the documents of a snapshot of OpenSearch 2.19 or 3.10.1; only a file system repository was tried, not S3, `quorix migrate reindex` copies the data of a running cluster), and JVM plugins do not load
- Painless leaves out Java classes that scripts rarely need: `Bidi`, `BreakIterator`, `Collator`, `Normalizer`, `AttributedString`,
  `ChoiceFormat`, `MessageFormat`, `Currency`, `Formatter`, `DateTimeFormatterBuilder`, `ZoneRules`, `Spliterator`,
  `Character.UnicodeBlock`, `Character.UnicodeScript`, `StackTraceElement`, and calendars other than ISO; texts of dates and
  numbers know the English names and the signs of common locales
- machine learning models are called over remote connectors; models on the node itself, training, tools and agents are not supported
- PPL rejects unknown or subsystem-specific functions (such as scalar relevance functions, and `json_append`/`json_delete`/`json_extend`/`json_set`) with HTTP `400` `SemanticCheckException` instead of returning `null`; `md5`, `sha1` and `sha2` are supported
- pull-based Kafka ingestion (`index.ingestion_source.*`) and Security Analytics (`/_plugins/_security_analytics/*`, omitted from `_cat/plugins`) are not implemented and return HTTP `501`; `index.derived_source.enabled` is accepted with a `Warning: 299` header while `_source` stays stored normally
- searches over remote clusters (`remote:index`) support `scroll`, point in time (with `search_after` and `_shard_doc`) and `collapse` (including `inner_hits`) over HTTP(S) against Quorix 1.0.4+ and OpenSearch 3.10.1; as in OpenSearch 3.10.1, `GET/DELETE /_search/point_in_time/_all` handles local and mixed contexts only, and an idle remote scroll context can expire if one cluster dominates consecutive pages longer than `scroll` (ask for a longer `scroll` time or use a point in time with `search_after`)

The nightly OpenSearch 3.10.1 YAML REST suite runs `2,293` tests (`core`: `1,474`, `modules`: `819`); `2,268` pass and `25` are listed with reasons in [known_failures.json](scripts/conformance/known_failures.json) (`54` skipped). To run it locally against a throwaway loopback node named `yaml-test-cluster` (it wipes all data on the target and refuses any other host or cluster name):

```sh
python3 scripts/conformance/run_yaml.py --yes-wipe-everything --url http://127.0.0.1:19294 --spec-dir /path/to/opensearch-3.10.1 --suite all --known-failures scripts/conformance/known_failures.json --check-stale
```

Please report differences with the [compatibility label](https://github.com/emresimseeek/quorix/issues?q=label%3Acompatibility).

## Comparison with OpenSearch

[benches/opensearch/README.md](benches/opensearch/README.md) compares single-node Quorix and OpenSearch 3.10.1 under identical CPU and memory limits and includes the scripts to reproduce the table from a fresh clone.

## Contributing

Pick an [open issue](https://github.com/emresimseeek/quorix/issues?q=is%3Aopen+no%3Aassignee) and comment `/claim`; [CONTRIBUTING.md](CONTRIBUTING.md) has
the details. Report security problems [privately](SECURITY.md). Changes are in
[CHANGELOG.md](CHANGELOG.md).

## License

Licensed under [Apache-2.0](LICENSE-APACHE).

OpenSearch is a trademark of LF Projects, LLC and Apache Lucene is a trademark of the Apache Software Foundation.
Quorix is independent and not affiliated with or endorsed by either.
