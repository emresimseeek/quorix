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
- Cluster building blocks as libraries, not yet reachable from the server binary: OpenRaft metadata consensus,
  QUIC transport with a TCP+TLS fallback, segment and document replication, remote-backed storage.
- Security: TLS/mTLS with `rustls`, RBAC, document/field-level security and masking, audit logging.
- Plugins and ML: ISM, alerting, anomaly detection, rollups, transforms, WebAssembly plugins on
  `wasmtime`, remote and local ML inference.
- `quorix` CLI: server (`--config`, `-E key=value`, `--check-config`), `keystore` and `migrate`
  (`preflight`, `clone-meta`, `reindex`, `snapshot-import`, `shadow-diff`, `verify`) subcommands.
- Packaging: PGO + BOLT optimised builds for Linux `x86_64` (glibc and static musl), Linux `aarch64` and
  macOS `arm64`, container images, a Helm chart, SPDX SBOM and `SHA256SUMS`.

[Unreleased]: https://github.com/emresimseeek/quorix/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/emresimseeek/quorix/releases/tag/v1.0.0
