# Architecture

This guide describes Quorix's project goals, toolchain policy, workspace layout, dependency rules, and core engineering invariants for contributors.

---

## Project Overview & Target Parity

- **Mission:** From-scratch Rust implementation of OpenSearch `3.10.1` (`Lucene 10.6.0` compatibility handshake) with zero JVM overhead, lower memory footprint, higher throughput, and drop-in REST/client compatibility.
- **License:** `Apache-2.0` ([`LICENSE-APACHE`](LICENSE-APACHE)).

---

## Toolchain & Platform Distribution Policy

- **Compiler & Edition:** Pinned to **Rust `1.100.1`** and **Edition `2024`** via [`rust-toolchain.toml`](rust-toolchain.toml), paired with a pinned `nightly` toolchain for Miri / ASAN / TSAN checks.
- **Platform Targets & Global Allocators:**
  - **Linux `x86_64` (Primary — Dynamic `glibc 2.28`):** Links only system `libc`/`libm`/`libdl`; supports `ort` `load-dynamic` (`dlopen`); uses `mimalloc` (or `tikv-jemallocator` feature for 24/7 RSS stability).
  - **Linux `x86_64` (`musl` static build):** Fully static binary; `ort` must be disabled via `#[cfg(not(target_env = "musl"))]`.
  - **Linux `aarch64`:** `tikv-jemallocator` must align with target page size (`JEMALLOC_SYS_WITH_LG_PAGE=16`); `mimalloc` must be disabled via `#[cfg]` on `aarch64-linux-musl`.
  - **macOS `arm64`:** Single binary linking `libSystem.dylib`; requires the `com.apple.security.cs.allow-jit` codesigning entitlement for Cranelift JIT.

---

## 24-Crate Acyclic Workspace Layout

All 24 workspace crates (23 production/conformance plus `quorix-test-tls` for dev-dependencies) live in a flat layout under `crates/quorix-*`, orchestrated by a pure-Rust `xtask/` crate (`.cargo/config.toml` alias `cargo xtask`).

Supporting top-level directories:
- `proto/` — Shared Protobuf definitions (RPC, OpenRaft, `.qseg`/`.qmeta` metadata).
- `benches/` — Cross-crate and OSB macro benchmarks (per-crate criterion micro-benchmarks stay in `crates/<crate>/benches/`).
- `config/` — Sample `quorix.yml` and node configuration templates.
- `docker/` — Dockerfiles, cluster compose files, and OpenSearch `3.10.1` differential test harnesses.
- `fuzz/` — Isolated sub-workspace listed in root `Cargo.toml` `workspace.exclude` so nightly and sanitizer builds never break workspace tests.

As cross-crate dependencies grow across the workspace, `cargo-hakari` (`workspace-hack`) can be used to avoid cascading feature-unification rebuilds across `tokio`, `serde`, and `prost`.

### Layer 1: Foundation & Storage

- `quorix-common` — Shared IDs/types, `SecurityContext`, `MetadataStore` trait, `OpenSearchErrorEnvelope`, Murmur3, circuit breakers, `pulp` SIMD helpers, `BitsetView`/`ParentBitset`.
- `quorix-storage` — `StorageIo` / `RandomReadWrite`, 4KB `AlignedBuf`, per-core Linux `io_uring` reactor + `EPERM` fallback, macOS `F_NOCACHE`/`F_FULLFSYNC`, recycled `O_DIRECT` WAL (64 MiB library default; 4 MiB in the server CLI) + XXH3, `foyer` S3-FIFO hybrid cache, `object_store`, `SimStorageIo`.

### Layer 2: Analysis, Index & Execution Core

- `quorix-analysis` — Zero-copy `TokenStream` (UTF-8 + UTF-16 offsets), Lucene 10 `StandardTokenizer` DFA port, ICU4X Turkish `İ/ı` folding, Snowball stemmers, FST synonyms.
- `quorix-vector` — 4-bitplane `VPOPCNTDQ` HNSW, Flat/IVF FastScan, Filtered-DiskANN (`.qvec` `O_DIRECT`), Centroid + Block-FHT RaBitQ/OSQ, adaptive ACORN-1, nested k-NN.
- `quorix-index` — `.qseg` binary segments, 2048-stripe `docIdLock`, `_id` SIMD Bloom, `LiveVersionMap`, DWPT, SIMD-BP128, FST+BlockTree, 64B columnar Doc Values, BKD-Tree, `star_tree`, block-join, `.del` + `MergeDeleteQueue`, Tiered Merge.
- `quorix-painless` — Painless lexer/parser/allowlist, 16B `DefValue` + 2-level arena, Tier-0 register VM, Tier-1 Cranelift sealed RX `Arc<CodeSlab>`, UTF-16 indexing, Java-regex fallback, `derived` fields.
- `quorix-query` — Query DSL AST, CBO planner, 1024-doc L1d micro-batch `BulkAccumScorer`, BlockMax WAND / `MaxScoreBulkScorer`, exact Lucene 10 BM25, Hybrid Fusion (RRF/Min-Max/L2), Highlighters, Suggesters, Percolator.
- `quorix-agg` — Local-ordinal SIMD aggregations, Streaming K-Way Merge `terms`, `date_histogram`, HLL++, TDigest/HDR, `composite`, geo grids, Pipeline Aggs.
- `quorix-search` — Single-shard / local search coordinator orchestrating `quorix-query`, `quorix-agg`, `quorix-vector`, and `quorix-painless`.

### Layer 3: Distributed Cluster & Remote Storage

The `quorix` server forms its cluster with `quorix-transport` and `quorix-raft`, and its own cluster module in `quorix-cli` for discovery, shard placement, in-place shard conversion, file splitting, replication, and recovery (see `deploy/README.md`). The replication layer of `quorix-cluster` is not used by the server yet.

- `quorix-transport` — 3-plane QUIC (`quinn`) + TCP+TLS fallback, ALPN, Protobuf + version-pinned `rkyv`, 24B wire header + W3C Trace TLV, `QuorixNetwork` trait.
- `quorix-raft` — `OpenRaftMetadataStore`, `ArcSwap<ClusterState>`, atomic partial-apply `PutMappingDelta`, 64–256 virtual bucket leases.
- `quorix-cluster` — Segment & Document Replication, Primary Segment Pinning Leases, ARS, Tree-Reduce Scatter-Gather, Remote-Backed Storage (`If-Match` CAS), OpenSearch 3.10 pull-based ingestion.

### Layer 4: Security, Query Extensions, Plugins & HTTP Entry

- `quorix-security` — `rustls` mTLS, isolated auth pool, RBAC, `SecurityContext` FGAC (DLS/FLS/Masking + streaming `_source` projector), multi-tenancy, JWT/OIDC/SAML/LDAP/SigV4, Audit.
- `quorix-sql-ppl` — Dedicated OpenSearch SQL/PPL parser & IR + Apache DataFusion `QuorixScanExec` + custom PPL operators.
- `quorix-ml` — Remote ML/LLM connectors + optional `candle` + dynamic `ort` (`load-dynamic`) + 1–5ms micro-batching.
- `quorix-plugins` — `PluginRouter` trait, OpenRaft bucket scheduler, ISM, Alerting/Notifications, pure Rust RCF AD, Rollups, Transforms, LTR, XXH3 Snapshot/Restore, hardened `wasmtime` WIT host.
- `quorix-http-router` — Priority Static OpenAPI DFA router and query-parameter allowlist tables.
- `quorix-http-codec` — Zero-DOM `sonic-rs` SAX streaming, `filter_path`, allocation-light JSON writers, and `XContent` (`JSON`/`CBOR`/`Smile`/`YAML`) codecs.
- `quorix-http-cat` — OpenSearch `_cat` column registries, table formatting, sorting, and `SecurityContext` row/column filtering.
- `quorix-http-proto` — HTTP wire types, response builders, compression, query-parameter parsing, OTLP tracing, and host/request-phase telemetry.
- `quorix-http` — Raw `hyper` 1.x HTTP/1.1 + HTTP/2 server, engine, handlers, and `PluginRouter` dispatch.
- `quorix-cli` — Unified `quorix` server & migration CLI binary.
- `quorix-conformance` — Fast Rust YAML test runner, Docker OpenSearch 3.10.1 differential golden diff, 2-tier DST & chaos harness.

---

## Strict Dependency DAG Rules

- **Zero cycles** are allowed across all 24 workspace crates.
- **`quorix-agg` → `quorix-query` must remain strictly one-way.** `quorix-query` must never depend on `quorix-agg`.
- **`quorix-search`** sits above both `quorix-query` and `quorix-agg` (plus `quorix-vector` and `quorix-painless`) to coordinate search and aggregation execution.
- Validate the dependency DAG on every `Cargo.toml` change via:

```bash
cargo xtask check-dag
```

---

## Engineering Invariants

1. **Memory Safety (`unsafe` Policy)**
   - Workspace lints `[workspace.lints.rust] unsafe_code = "deny"` and `clippy::undocumented_unsafe_blocks = "deny"` apply globally.
   - `#![allow(unsafe_code)]` is permitted only in audited low-level modules (`AlignedBuf`, `io_uring` reactor, `MmapSlice`, `CodeSlab` JIT, SIMD kernels), and every `unsafe` block requires a detailed `// SAFETY:` invariant comment plus Miri/ASAN coverage.

2. **Permissive Licenses Only ([`deny.toml`](deny.toml))**
   - Allowed licenses: `MIT`, `Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense`, `BSL-1.0`, `Unicode-3.0`, `Zlib`.
   - Forbidden: `GPL`, `AGPL`, `LGPL`, `MPL-2.0`. Do not add `imbl` (`MPL-2.0+`); use `Arc<hashbrown::HashMap<IndexId, Arc<IndexMetadata>>>` coarse Copy-on-Write instead.

3. **Zero Hot-Path JSON DOM Allocation**
   - Never allocate `sonic_rs::Value` on hot `_bulk` ingest or query parsing paths. Use streaming `sonic-rs` SAX parsing with per-document arena last-key-wins deduplication and `RawNumber`.

4. **Storage & `mmap` Boundaries**
   - Never `mmap` mutable `.qwal` or `.qvec` files. Mutable WAL and `on_disk` DiskANN files must use 4KB-aligned owned `AlignedBuf` (`O_DIRECT` + `io_uring` on Linux with `EPERM`/`ENOSYS` fallback; `F_NOCACHE` + `F_FULLFSYNC` on macOS).
   - `MmapSlice` (`memmap2::Mmap` / `Arc<[u8]>` in DST) is read-only for immutable `.qseg` sections with `flock`.

5. **Painless JIT Sandbox Boundaries**
   - Never emit hardware Cranelift `trap` instructions (they leak stack frames / Rust panics across FFI).
   - Compile into sealed immutable RX `Arc<CodeSlab>` (`MAP_JIT` + `pthread_jit_write_protect_np` + icache flush on macOS `arm64`; `mprotect(PROT_READ|PROT_EXEC)` on Linux) and enforce loop fuel, `call_depth`, and string length guards explicitly via hidden `*mut ScriptVmCtx`.

6. **Fail-Closed Security (`SecurityContext`)**
   - Never expose raw unscoped segment readers. All `SegmentReader` data accessors must accept `&SecurityContext` and enforce DLS/FLS/Masking at the storage/reader boundary.

7. **Exact Lucene 10 BM25 & Micro-Batching**
   - Compute `idf` and `avgdl` in `f64`, omit the `(k1 + 1)` numerator constant (`score = idf * freq / (freq + k1 * (1 - b + b * dl / avgdl))`), use Lucene `SmallFloat.byte4ToInt` 256-entry `norm_lut` with unrolled scalar loads + SIMD `vdivps` (never `vgatherdps`), and accumulate into 1024-doc L1d micro-batches.

8. **Trait Object Compatibility**
   - Keep `StorageIo` / `RandomReadWrite` static RPITIT (`#[trait_variant::make(Send)]`), while boundary and polymorphic traits (`MetadataStore`, `QuorixNetwork`, `SegmentReader::fetch_stored_sources`) return `BoxFuture` for `Arc<dyn ...>`.
