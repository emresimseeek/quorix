# Release PGO + LLVM BOLT Pipeline

Reproducible release builds for `quorix` using cargo-pgo (profile-guided optimization) and
LLVM BOLT (binary layout optimization), with enforced platform portability contracts.

## Targets

| Target | Portability contract |
| --- | --- |
| `x86_64-unknown-linux-gnu` | glibc 2.28 (`manylinux_2_28`) baseline, `-C target-cpu=x86-64-v2`, only `libc`/`libm`/`libdl`/`libpthread`/`ld-linux`, max `GLIBC_2.28`, no unguarded `zmm` |
| `aarch64-unknown-linux-gnu` | glibc 2.28 (`manylinux_2_28`) baseline, `JEMALLOC_SYS_WITH_LG_PAGE=16`, `neoverse-n1` default CPU (`QUORIX_AARCH64_TARGET_CPU` override) |
| `x86_64-unknown-linux-musl` | 100% static binary, `ort` disabled by `cfg(target_env = "musl")`, `+crt-static` |
| `aarch64-apple-darwin` | codesigned with `config/entitlements/quorix-macos.entitlements` (`com.apple.security.cs.allow-jit`), linked only against `/usr/lib/libSystem.B.dylib` |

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
   workload driver, then `cargo pgo bolt optimize --with-pgo` (ELF targets). Mach-O skips BOLT
   and applies macOS codesigning with the JIT entitlement.

Each artifact is written as `dist/release/quorix-<TARGET>` with a sibling
`quorix-<TARGET>.sha256`, followed by `scripts/release/verify-portability.sh`.

## Prerequisites

- Rust `1.100.1` with the `llvm-tools-preview` component (`llvm-profdata`).
- `cargo-pgo`: `cargo install cargo-pgo --locked`.
- `llvm-bolt` and `merge-fdata` from a recent LLVM build (ELF BOLT targets only).
- `python3` and `curl` for the training workload.
- Linux glibc targets must build inside a glibc 2.28 environment such as
  `quay.io/pypa/manylinux_2_28_x86_64` or `quay.io/pypa/manylinux_2_28_aarch64`.
- Linux `binutils` (`ldd`, `objdump`) and `file` for verification; `codesign` and `otool` on
  macOS.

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

# macOS arm64 (PGO + codesign with allow-jit entitlement)
scripts/release/build-pgo-bolt.sh \
  --target aarch64-apple-darwin \
  --out-dir dist/release

# Dry run to inspect all four stage commands
scripts/release/build-pgo-bolt.sh --target x86_64-unknown-linux-gnu --dry-run
```

Useful environment overrides: `QUORIX_TRAIN_DOCS`, `QUORIX_TRAIN_ITERATIONS`,
`QUORIX_CODESIGN_IDENTITY`, `QUORIX_AARCH64_TARGET_CPU`, `QUORIX_AARCH64_APPLE_TARGET_CPU`,
and `SOURCE_DATE_EPOCH` (defaults to the last git commit timestamp).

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
  `libdl.so.2`, `libpthread.so.0`, `ld-linux*` (plus virtual `linux-vdso.so.1`), enforce max
  `GLIBC_2.28`, and scan `objdump -d` for unguarded `zmm` (AVX-512) instructions in the
  `x86-64-v2` baseline. Runtime-dispatched AVX-512 kernels under `avx512`/`x86::v4` symbols are
  allowed.
- **Linux musl** — `file` must report static linking and `ldd` must show no dynamic
  dependencies.
- **macOS arm64** — `otool -L` allows only `/usr/lib/libSystem.B.dylib` (and standard
  `/System/Library/Frameworks/*` paths); `codesign -d --entitlements -` must report
  `com.apple.security.cs.allow-jit` set to `true`.

`cargo xtask verify-release-pipeline` validates the scripts, workflow structure, and
entitlement plist, then runs the live portability check against a local `quorix` binary when
one is present (`dist/release/quorix-<host>`, `target/<host>/release/quorix`, or
`target/release/quorix`).

## CI Workflow

`.github/workflows/release-pgo-bolt.yml` has no automatic triggers: it runs on `workflow_dispatch`
or when called from `release.yml` on a version tag. It fans out across all four targets, builds inside
`manylinux_2_28` containers for glibc targets, runs portability verification, verifies
SHA-256 checksums, and uploads per-target binaries plus a combined `SHA256SUMS` artifact.

Manual dispatch:

```bash
gh workflow run release-pgo-bolt.yml -f train_docs=2000 -f train_iterations=25
```
