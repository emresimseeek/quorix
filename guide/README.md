# Quorix User Guide

Quorix 1.3 is a search, vector, and analytics server written in Rust that implements the OpenSearch 3.10.1 REST API.

Use the official OpenSearch client libraries (not Elasticsearch clients) to talk to Quorix. Each page below covers one topic with standalone commands and expected JSON responses tested against `ghcr.io/emresimseeek/quorix:1.3`.

## Pages

- [Getting started with Docker](getting-started.md): Run a single node or a three-node cluster and verify health.
- [Official OpenSearch clients](clients.md): Connect with Python, JavaScript, Go, Rust, and Java clients.
- [Indices and mappings](indices-and-mappings.md): Create indices, set shard and replica counts, define explicit and nested mappings, manage aliases, templates, and data streams.
- [Analysis and Turkish text](analysis.md): Test analyzers, configure custom Turkish casing and synonyms, and search Turkish text.
- [Writing documents](writing.md): Index single and bulk documents, update fields, use optimistic concurrency and external versions, ingest pipelines, and by-query operations.
- [Searching](searching.md): Run full-text, phrase, and filtered queries, sort, paginate with `search_after` and point in time, highlight matches, and request suggestions.
- [Aggregations](aggregations.md): Compute metric, bucket, date histogram, percentile, and pipeline aggregations.
- [Vector and hybrid search](vector-and-hybrid-search.md): Map `knn_vector` fields, run filtered k-NN queries, and fuse BM25 and vector hits with `hybrid` pipelines and RRF.
- [SQL and PPL](sql-and-ppl.md): Run SQL and PPL queries and inspect execution plans with `_explain`.
- [Security](security.md): Enable TLS and authentication, create internal users and roles, and configure document-level security, field-level security, and masking.
- [Operation](operation.md): Configure settings, understand disk watermarks, manage snapshots, upgrade and roll back, and scrape Prometheus metrics.
- [Kubernetes with Helm](kubernetes.md): Deploy one node or a three-node cluster, enable TLS, configure snapshots and monitoring, and run rolling upgrades.
- [Moving from OpenSearch](migrating-from-opensearch.md): Use `quorix migrate` to check compatibility, copy metadata and documents, import snapshots, replay traffic, and verify parity.
- [Known differences from OpenSearch](known-differences.md): Summary of important differences from OpenSearch 3.10.1, with a link to the full list.

## Additional documentation

- [Cluster operations and deployment](../deploy/README.md): Plain processes, Docker Compose, disk watermarks, node replacement, and upgrade rules.
- [Full known differences list](../CHANGELOG.md#known-differences): Complete list of differences in the changelog.
