#!/usr/bin/env bash
# Reproducible PGO + LLVM BOLT release build pipeline for Quorix.
#
# Four stages:
#   1. instrument   cargo-pgo builds a profile-instrumented `quorix`
#   2. train        scripts/release/pgo-training-workload.sh drives representative workloads
#   3. pgo-optimize cargo-pgo merges .profraw and rebuilds with -Cprofile-use
#   4. llvm-bolt    cargo-pgo instruments, trains, and BOLT-optimizes the PGO binary
#                   (Mach-O targets skip BOLT and are codesigned with the JIT entitlement)
#
# Supported targets:
#   x86_64-unknown-linux-gnu    glibc 2.28 / manylinux_2_28 baseline, -C target-cpu=x86-64-v2
#   aarch64-unknown-linux-gnu   glibc 2.28 / manylinux_2_28 baseline, JEMALLOC_SYS_WITH_LG_PAGE=16
#   x86_64-unknown-linux-musl   100% static binary, `ort` disabled at compile time
#   aarch64-apple-darwin        signed with config/entitlements/quorix-macos.entitlements
#
# The glibc targets must be built inside a glibc 2.28 environment (manylinux_2_28) to
# guarantee the GLIBC_2.28 symbol ceiling verified by verify-portability.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENTITLEMENTS="${REPO_ROOT}/config/entitlements/quorix-macos.entitlements"
TRAIN_SCRIPT="${SCRIPT_DIR}/pgo-training-workload.sh"
VERIFY_SCRIPT="${SCRIPT_DIR}/verify-portability.sh"

TARGET=""
OUT_DIR="${REPO_ROOT}/dist/release"
WORK_DIR="${REPO_ROOT}/target/pgo-bolt"
SKIP_BOLT=0
SKIP_VERIFY=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/release/build-pgo-bolt.sh --target <TRIPLE> [options]

Options:
  --target <TRIPLE>   Target triple (required):
                        x86_64-unknown-linux-gnu
                        aarch64-unknown-linux-gnu
                        x86_64-unknown-linux-musl
                        aarch64-apple-darwin
  --out-dir <DIR>     Output directory for quorix-<TRIPLE> and its .sha256
                      (default: dist/release)
  --work-dir <DIR>    Working directory for cargo target, profiles, and training data
                      (default: target/pgo-bolt)
  --skip-bolt         Skip the llvm-bolt stage (PGO-only fallback)
  --skip-verify       Skip verify-portability.sh after producing the artifact
  --dry-run           Print planned commands without executing them
  -h, --help          Show this help

Environment:
  QUORIX_TRAIN_DOCS         Documents per workload (training default: 2000)
  QUORIX_TRAIN_ITERATIONS   Query repetitions per workload step (default: 25)
  QUORIX_CODESIGN_IDENTITY  macOS codesign identity (default: "-", ad-hoc)
  QUORIX_AARCH64_TARGET_CPU aarch64 Linux CPU baseline (default: neoverse-n1)
  SOURCE_DATE_EPOCH         Reproducible timestamp (default: last git commit timestamp)

Prerequisites:
  cargo-pgo (`cargo install cargo-pgo --locked`), llvm-tools-preview component,
  llvm-bolt and merge-fdata in PATH for ELF targets, python3 + curl for training,
  and codesign on macOS.
EOF
}

die() {
  echo "error: $*" >&2
  exit 1
}

log() {
  echo "[build-pgo-bolt] $*"
}

run() {
  printf '+'
  local arg
  for arg in "$@"; do
    printf ' %q' "$arg"
  done
  printf '\n'
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    return 0
  fi
  "$@"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      [[ $# -ge 2 ]] || die "missing value for --target"
      TARGET="$2"
      shift 2
      ;;
    --target=*)
      TARGET="${1#*=}"
      shift
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || die "missing value for --out-dir"
      OUT_DIR="$2"
      shift 2
      ;;
    --out-dir=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    --work-dir)
      [[ $# -ge 2 ]] || die "missing value for --work-dir"
      WORK_DIR="$2"
      shift 2
      ;;
    --work-dir=*)
      WORK_DIR="${1#*=}"
      shift
      ;;
    --skip-bolt)
      SKIP_BOLT=1
      shift
      ;;
    --skip-verify)
      SKIP_VERIFY=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      die "unknown argument '$1' (run with --help for usage)"
      ;;
  esac
done

[[ -n "${TARGET}" ]] || die "--target is required"

TARGET_CPU=""
BOLT_SUPPORTED=1
USE_STATIC_MUSL=0
CARGO_EXTRA_ARGS=()
LINK_FLAGS=()

case "${TARGET}" in
  x86_64-unknown-linux-gnu)
    TARGET_CPU="x86-64-v2"
    # Static libgcc keeps ldd limited to glibc/libm/libdl/libpthread; --build-id=sha1 is deterministic.
    LINK_FLAGS=("-C link-arg=-Wl,--build-id=sha1" "-C link-arg=-static-libgcc")
    ;;
  aarch64-unknown-linux-gnu)
    export JEMALLOC_SYS_WITH_LG_PAGE="${JEMALLOC_SYS_WITH_LG_PAGE:-16}"
    TARGET_CPU="${QUORIX_AARCH64_TARGET_CPU:-neoverse-n1}"
    LINK_FLAGS=("-C link-arg=-Wl,--build-id=sha1" "-C link-arg=-static-libgcc")
    ;;
  x86_64-unknown-linux-musl)
    TARGET_CPU="x86-64-v2"
    USE_STATIC_MUSL=1
    # `ort` is already cfg-gated off for musl; explicitly keep the default feature set off `onnx`.
    CARGO_EXTRA_ARGS=(--no-default-features --features allocator-mimalloc,all-plugins)
    LINK_FLAGS=("-C target-feature=+crt-static" "-C link-arg=-static" "-C link-arg=-Wl,--build-id=sha1")
    ;;
  aarch64-apple-darwin)
    TARGET_CPU="${QUORIX_AARCH64_APPLE_TARGET_CPU:-apple-m1}"
    # LLVM BOLT does not support Mach-O; the PGO-optimized binary is signed instead.
    BOLT_SUPPORTED=0
    LINK_FLAGS=("-C link-arg=-Wl,-dead_strip" "-C link-arg=-Wl,-no_uuid")
    ;;
  *)
    die "unsupported target '${TARGET}'"
    ;;
esac

if [[ -z "${SOURCE_DATE_EPOCH:-}" ]]; then
  if git -C "${REPO_ROOT}" rev-parse --git-dir >/dev/null 2>&1; then
    SOURCE_DATE_EPOCH="$(git -C "${REPO_ROOT}" log -1 --format=%ct 2>/dev/null || echo 1700000000)"
  else
    SOURCE_DATE_EPOCH=1700000000
  fi
fi

export SOURCE_DATE_EPOCH
export TZ=UTC
export LC_ALL=C
export ZERO_AR_DATE=1
export CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
export CARGO_PROFILE_RELEASE_LTO=fat
export CARGO_TARGET_DIR="${WORK_DIR}/cargo-target"

BIN_DIR="${CARGO_TARGET_DIR}/${TARGET}/release"
BIN_PATH="${BIN_DIR}/quorix"
PGO_PROFILE_DIR="${CARGO_TARGET_DIR}/pgo-profiles"
BOLT_PROFILE_DIR="${CARGO_TARGET_DIR}/bolt-profiles"

BASE_RUSTFLAGS="-C target-cpu=${TARGET_CPU} --remap-path-prefix=${REPO_ROOT}=/usr/src/quorix"
for flag in "${LINK_FLAGS[@]}"; do
  BASE_RUSTFLAGS="${BASE_RUSTFLAGS} ${flag}"
done

if [[ "${DRY_RUN}" -eq 0 ]]; then
  command -v cargo >/dev/null 2>&1 || die "cargo not found in PATH"
  if ! command -v cargo-pgo >/dev/null 2>&1; then
    die "cargo-pgo not found in PATH; install it with: cargo install cargo-pgo --locked"
  fi
  [[ -x "${TRAIN_SCRIPT}" ]] || die "missing executable training script: ${TRAIN_SCRIPT}"
  [[ -x "${VERIFY_SCRIPT}" ]] || die "missing executable portability verifier: ${VERIFY_SCRIPT}"
  command -v python3 >/dev/null 2>&1 || die "python3 is required for the PGO/BOLT training workload"
  command -v curl >/dev/null 2>&1 || die "curl is required for training node readiness checks"
  if [[ "${TARGET}" == "aarch64-apple-darwin" ]]; then
    [[ -f "${ENTITLEMENTS}" ]] || die "missing macOS entitlements: ${ENTITLEMENTS}"
    command -v codesign >/dev/null 2>&1 || die "codesign is required on macOS"
  fi
fi

stage_instrument() {
  log "stage 1/4: instrument (profile-generate) target=${TARGET} cpu=${TARGET_CPU}"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    mkdir -p "${WORK_DIR}" "${OUT_DIR}"
    rm -rf "${PGO_PROFILE_DIR}" "${BOLT_PROFILE_DIR}"
    run env RUSTFLAGS="${BASE_RUSTFLAGS}" SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH}" \
      cargo pgo instrument build -- --locked --target "${TARGET}" -p quorix-cli --bin quorix \
      ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"}
    [[ -x "${BIN_PATH}" ]] || die "instrumented binary not found at ${BIN_PATH}"
  else
    run env RUSTFLAGS="${BASE_RUSTFLAGS}" SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH}" \
      cargo pgo instrument build -- --locked --target "${TARGET}" -p quorix-cli --bin quorix \
      ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"}
  fi
}

stage_train() {
  log "stage 2/4: train (big5, http_logs, vectorsearch k-NN, Painless script_score)"
  local train_work="${WORK_DIR}/training-pgo"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run env LLVM_PROFILE_FILE="${PGO_PROFILE_DIR}/quorix-%m-%p.profraw" \
      "${TRAIN_SCRIPT}" --quorix-bin "${BIN_PATH}" --work-dir "${train_work}" \
      --profile-dir "${PGO_PROFILE_DIR}"
    return 0
  fi
  mkdir -p "${PGO_PROFILE_DIR}"
  LLVM_PROFILE_FILE="${PGO_PROFILE_DIR}/quorix-%m-%p.profraw" \
    "${TRAIN_SCRIPT}" --quorix-bin "${BIN_PATH}" --work-dir "${train_work}" \
    --profile-dir "${PGO_PROFILE_DIR}"
  if ! compgen -G "${PGO_PROFILE_DIR}/*.profraw" >/dev/null; then
    die "no PGO .profraw files were produced in ${PGO_PROFILE_DIR}"
  fi
}

stage_pgo_optimize() {
  log "stage 3/4: pgo-optimize (merge .profraw + -Cprofile-use)"
  run env RUSTFLAGS="${BASE_RUSTFLAGS}" SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH}" \
    cargo pgo optimize build -- --locked --target "${TARGET}" -p quorix-cli --bin quorix \
    ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"}
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    [[ -x "${BIN_PATH}" ]] || die "PGO-optimized binary not found at ${BIN_PATH}"
    run cp "${BIN_PATH}" "${WORK_DIR}/quorix-pgo"
  fi
}

stage_llvm_bolt() {
  log "stage 4/4: llvm-bolt target=${TARGET}"
  local final="${OUT_DIR}/quorix-${TARGET}"
  local source_bin="${WORK_DIR}/quorix-pgo"

  if [[ "${BOLT_SUPPORTED}" -eq 0 ]]; then
    log "LLVM BOLT is unavailable for Mach-O (${TARGET}); promoting the PGO-optimized binary."
  elif [[ "${SKIP_BOLT}" -eq 1 ]]; then
    log "BOLT skipped by --skip-bolt; promoting the PGO-optimized binary."
  else
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      command -v llvm-bolt >/dev/null 2>&1 || die "llvm-bolt not found in PATH"
      command -v merge-fdata >/dev/null 2>&1 || die "merge-fdata not found in PATH"
    fi
    # Build a PGO-optimized, BOLT-instrumented binary.
    run env RUSTFLAGS="${BASE_RUSTFLAGS}" SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH}" \
      cargo pgo bolt build --with-pgo -- --locked --target "${TARGET}" \
      -p quorix-cli --bin quorix ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"}

    local bolt_instrumented="${BIN_DIR}/quorix-bolt-instrumented"
    local bolt_work="${WORK_DIR}/training-bolt"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
      [[ -x "${bolt_instrumented}" ]] || die "BOLT-instrumented binary not found at ${bolt_instrumented}"
      mkdir -p "${bolt_work}"
      "${TRAIN_SCRIPT}" --quorix-bin "${bolt_instrumented}" --work-dir "${bolt_work}"
      if ! find "${BOLT_PROFILE_DIR}" -name '*.fdata' -type f 2>/dev/null | grep -q .; then
        die "no BOLT .fdata profiles were produced in ${BOLT_PROFILE_DIR}"
      fi
    else
      run "${TRAIN_SCRIPT}" --quorix-bin "${bolt_instrumented}" --work-dir "${bolt_work}"
    fi

    # Optimize the PGO-optimized binary using the collected BOLT profiles.
    run env RUSTFLAGS="${BASE_RUSTFLAGS}" SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH}" \
      cargo pgo bolt optimize --with-pgo -- --locked --target "${TARGET}" \
      -p quorix-cli --bin quorix ${CARGO_EXTRA_ARGS[@]+"${CARGO_EXTRA_ARGS[@]}"}
    source_bin="${BIN_DIR}/quorix-bolt-optimized"
  fi

  run mkdir -p "${OUT_DIR}"
  run cp "${source_bin}" "${final}"
  run chmod 755 "${final}"

  if [[ "${TARGET}" == "aarch64-apple-darwin" ]]; then
    local identity="${QUORIX_CODESIGN_IDENTITY:--}"
    # Sign with hardened runtime + allow-jit entitlement for Cranelift Painless JIT.
    run codesign --force --sign "${identity}" --options runtime --timestamp=none \
      --entitlements "${ENTITLEMENTS}" "${final}"
  fi

  if [[ "${DRY_RUN}" -eq 0 ]]; then
    local dir base hash
    dir="$(dirname "${final}")"
    base="$(basename "${final}")"
    if command -v sha256sum >/dev/null 2>&1; then
      hash="$(sha256sum "${final}" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
      hash="$(shasum -a 256 "${final}" | awk '{print $1}')"
    else
      die "neither sha256sum nor shasum is available"
    fi
    printf '%s  %s\n' "${hash}" "${base}" > "${dir}/${base}.sha256"
    log "wrote ${final} (sha256 ${hash})"
  fi

  if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
    run "${VERIFY_SCRIPT}" --binary "${final}" --target "${TARGET}"
  fi
}

# cargo-pgo resolves the workspace from the current directory.
cd "${REPO_ROOT}"

log "target=${TARGET} cpu=${TARGET_CPU} out=${OUT_DIR} work=${WORK_DIR}"
log "reproducible env SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH} CARGO_INCREMENTAL=0"
stage_instrument
stage_train
stage_pgo_optimize
stage_llvm_bolt
log "done: ${OUT_DIR}/quorix-${TARGET}"
