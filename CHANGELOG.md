# Changelog

All notable changes to Quorix will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - Unreleased

First release of Quorix, a Rust server compatible with the OpenSearch 3.10.1 REST API
(reporting a Lucene 10.6.0 compatibility handshake).

### Added

- REST API: OpenSearch 3.10.1 route set served by a static OpenAPI router on `hyper`, with JSON, CBOR,
  Smile and YAML encodings.
- Storage and indexing: immutable `.qseg` segments, a recycled 64MB direct-I/O write-ahead log
  (`io_uring` on Linux with a fallback, `F_NOCACHE`/`F_FULLFSYNC` on macOS), a `foyer` hybrid cache,
  SIMD-BP128 postings, BKD trees, `star_tree` and block-join documents.
- Search: Lucene 10 BM25 scoring, Block-Max WAND, aggregations (terms, date histogram, HLL++, TDigest/HDR,
  composite, pipeline aggregations), highlighters, suggesters and the percolator.
- Vector search: HNSW, IVF FastScan, on-disk Filtered-DiskANN, RaBitQ/OSQ quantisation, nested k-NN and
  hybrid BM25 + vector fusion.
- Scripting and query languages: Painless register VM with Cranelift JIT, OpenSearch SQL and PPL on
  Apache DataFusion.
- Clusters: nodes find each other with `discovery.seed_hosts` and `cluster.initial_cluster_manager_nodes`;
  metadata is agreed over OpenRaft on a QUIC transport with a TCP+TLS fallback and mutual TLS. Every index has
  replicas (full copies) on other nodes, writes go to the primary and all in-sync copies, a copy takes over when
  its node fails, and nodes can be added, removed or replaced while the cluster runs. An index is not split over
  nodes. A request is forwarded to the node that holds the data; `_search`, `_count`, `_mget` and `_msearch`
  over indices on different nodes are merged. Health, `_cat`, `_cluster/state`, `_nodes`, `_tasks` and
  allocation explain answer from the cluster state on every node. The remote-backed storage building block is
  still a library only.
- Cluster packaging: `docker/compose.cluster.yml` (three nodes, plus `docker/compose.cluster.security.yml` for
  login and TLS), a Helm chart for three or more nodes with `replicaCount`, `quorix health --joined` for
  readiness checks, and a guide in `deploy/README.md`.
- Closer to OpenSearch: more of the aggregation, search, ingest, script, index administration, document API and
  `_cat` behaviour and error answers now match OpenSearch 3.10.1.
- Security: TLS/mTLS with `rustls`, RBAC, document/field-level security and masking, audit logging.
- Plugins and ML: ISM, alerting, anomaly detection, rollups, transforms, WebAssembly plugins on
  `wasmtime`, remote and local ML inference.
- `quorix` CLI: server (`--config`, `-E key=value`, `--check-config`), `keystore` and `migrate`
  (`preflight`, `clone-meta`, `reindex`, `snapshot-import`, `shadow-diff`, `verify`) subcommands.
- Packaging: profile-guided optimised builds for Linux `x86_64` (glibc and static musl) and `aarch64`,
  container images, a Helm chart, SPDX SBOM and `SHA256SUMS`.

[Unreleased]: https://github.com/emresimseeek/quorix/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/emresimseeek/quorix/releases/tag/v1.0.0
