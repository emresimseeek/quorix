# Release PGO + LLVM BOLT Pipeline

Reproducible release builds for `quorix` using cargo-pgo (profile-guided optimization) and
LLVM BOLT (binary layout optimization), with enforced platform portability contracts.

## Targets

| Target | Portability contract |
| --- | --- |
| `x86_64-unknown-linux-gnu` | glibc 2.28 (`manylinux_2_28`) baseline, `-C target-cpu=x86-64-v2`, only `libc`/`libm`/`libdl`/`libpthread`/`libgcc_s`/`ld-linux`, max `GLIBC_2.28`, no unguarded `zmm` |
| `aarch64-unknown-linux-gnu` | glibc 2.28 (`manylinux_2_28`) baseline, `JEMALLOC_SYS_WITH_LG_PAGE=16`, `neoverse-n1` default CPU (`QUORIX_AARCH64_TARGET_CPU` override) |
| `x86_64-unknown-linux-musl` | 100% static binary, `ort` disabled by `cfg(target_env = "musl")`, `+crt-static` |

## Pipeline Stages

`scripts/release/build-pgo-bolt.sh` runs four reproducible stages:

1. **instrument** — `cargo pgo instrument build` with `-Cprofile-generate` and deterministic
   flags (`SOURCE_DATE_EPOCH`, `--remap-path-prefix`, `-C target-cpu=...`).
2. **train** — `scripts/release/pgo-training-workload.sh` starts a temporary instrumented
   node and exercises `big5`, `http_logs`, `vectorsearch` 768D k-NN, and Painless `script_score`
   workloads, then drains it with `SIGTERM` to flush profiles.
3. **pgo-optimize** — `cargo pgo optimize build` merges `.profraw` and rebuilds with
   `-Cprofile-use`.
4. **llvm-bolt** — `cargo pgo bolt build --with-pgo`, a BOLT training pass using the same
   workload driver, then `cargo pgo bolt optimize --with-pgo`. `--skip-bolt` leaves this stage out; the
   release does so, because the build container has no package with `llvm-bolt`.

Each binary is checked by `scripts/release/verify-portability.sh`, stripped and written as
`dist/release/quorix-<TARGET>` with a sibling `quorix-<TARGET>.sha256`.

## Comparing Binaries

`scripts/release/compare-binaries.py before=<BINARY> after=<BINARY>` runs the same ingest and queries against each binary
in turns and prints the medians of clock and processor time. The workflow `BOLT Trial` uses it on the binaries with
symbols of an earlier pipeline run to show what `llvm-bolt` adds after PGO.

## Prerequisites

- Rust `1.100.1` with the `llvm-tools-preview` component (`llvm-profdata`).
- `cargo-pgo`: `cargo install cargo-pgo --version 0.3.0 --locked`.
- `llvm-bolt` and `merge-fdata` from a recent LLVM build, unless `--skip-bolt` is given.
- `python3` and `curl` for the training workload.
- Linux glibc targets must build inside a glibc 2.28 environment such as
  `quay.io/pypa/manylinux_2_28_x86_64` or `quay.io/pypa/manylinux_2_28_aarch64`.
- Linux `binutils` (`ldd`, `objdump`) and `file` for verification.

## Local Builds

```bash
# x86_64 Linux glibc (run inside manylinux_2_28)
scripts/release/build-pgo-bolt.sh \
  --target x86_64-unknown-linux-gnu \
  --out-dir dist/release

# aarch64 Linux glibc (run inside manylinux_2_28_aarch64)
JEMALLOC_SYS_WITH_LG_PAGE=16 scripts/release/build-pgo-bolt.sh \
  --target aarch64-unknown-linux-gnu \
  --out-dir dist/release

# x86_64 Linux musl static
scripts/release/build-pgo-bolt.sh \
  --target x86_64-unknown-linux-musl \
  --out-dir dist/release

# Dry run to inspect all four stage commands
scripts/release/build-pgo-bolt.sh --target x86_64-unknown-linux-gnu --dry-run
```

Useful environment overrides: `QUORIX_TRAIN_DOCS`, `QUORIX_TRAIN_ITERATIONS`,
`QUORIX_AARCH64_TARGET_CPU` and `SOURCE_DATE_EPOCH` (defaults to the last git commit timestamp).

## Training Workload Only

```bash
scripts/release/pgo-training-workload.sh \
  --quorix-bin target/release/quorix \
  --work-dir target/pgo-training \
  --docs 2000 \
  --iterations 25
```

The driver creates isolated indexes in a temporary node under `--work-dir`, sends `_bulk`
payloads, runs repeated `_search`/aggregation/k-NN/`script_score` queries, and gracefully stops
the node so instrumentation profiles are flushed.

## Portability Verification

```bash
scripts/release/verify-portability.sh \
  --binary dist/release/quorix-x86_64-unknown-linux-gnu \
  --target x86_64-unknown-linux-gnu

cargo xtask verify-release-pipeline
```

`verify-portability.sh` checks:

- **Linux glibc** — `ldd` and `objdump -p`/`objdump -T` allow only `libc.so.6`, `libm.so.6`,
  `libdl.so.2`, `libpthread.so.0`, `libgcc_s.so.1`, `ld-linux*` (plus virtual `linux-vdso.so.1`), enforce max
  `GLIBC_2.28`, and scan `objdump -d` for unguarded `zmm` (AVX-512) instructions in the
  `x86-64-v2` baseline (on a binary with symbols). Runtime-dispatched AVX-512 kernels under `avx512`/`x86::v4` symbols are
  allowed.
- **Linux musl** — `file` must report static linking and `ldd` must show no dynamic
  dependencies.

`cargo xtask verify-release-pipeline` validates the scripts and workflow structure, then runs the
live portability check against a local `quorix` binary when one is present
(`dist/release/quorix-<host>`, `target/<host>/release/quorix`, or `target/release/quorix`).

## CI Workflow

`.github/workflows/release-pgo-bolt.yml` has no automatic triggers: it runs on `workflow_dispatch`
or when called from `release.yml` on a version tag. It fans out across all three targets, builds inside
`manylinux_2_28` containers for glibc targets, runs portability verification, verifies
SHA-256 checksums, and uploads per-target binaries plus a combined `SHA256SUMS` artifact.

Manual dispatch:

```bash
gh workflow run release-pgo-bolt.yml -f train_docs=2000 -f train_iterations=25
```

## Release trial

`.github/workflows/release-trial.yml` runs on `workflow_dispatch` only and exercises a candidate
ref before a release on `ubuntu-24.04` runners:

- `build`: compiles `quorix` in release mode against a Debian 12 (glibc 2.36) baseline and builds
  the container image from the prebuilt binary.
- `failover`: runs a matrix over fault seeds with rolling upgrade from `old_version`, kills,
  pauses, stops, network disconnects, a fourth node, and a full restart, verifying every node
  against a strict acknowledged-write ledger (`acked`, `seq`, `maybe`).
- `old-data`: writes legacy indices, mappings, settings, and templates with the previous release
  image, opens the data directory with the candidate binary, and checks each expected status and
  hit count.
- `compare`: runs the side-by-side suites in `scripts/trial/` against OpenSearch 3.10.1 (1 GB heap,
  security off). Unlisted differences fail the job; listed entries in
  `scripts/trial/expected-differences.json` that now match are printed as notes. Every run uploads
  `compare-results.json` in the same format so the allowlist can be maintained from its output.

```bash
gh workflow run release-trial.yml -f ref=main -f old_version=1.0.2 -f rounds=8 -f seeds='[1,2,3,4]'
```
