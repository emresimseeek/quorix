#!/usr/bin/env bash
# Reproducible GA security audit runner for Quorix.
#
# Runs:
#   1. Continuous cargo-fuzz campaign across all 7 targets (default: 24h total)
#   2. Pinned-nightly Miri Strict Provenance suite on core low-level crates
#   3. AddressSanitizer (ASAN) & ThreadSanitizer (TSAN) workspace test passes
#   4. cargo-deny license/advisory check + automated unsafe inventory audit
#
# Usage:
#   scripts/security/run-ga-security-audit.sh [all|fuzz|miri|asan|tsan|deny|audit]
#
# Environment overrides:
#   NIGHTLY_TOOLCHAIN       (default: nightly)
#   FUZZ_TOTAL_SECONDS      (default: 86400  — 24 hours across 7 targets)
#   FUZZ_PER_TARGET_SECONDS (default: FUZZ_TOTAL_SECONDS / 7)
#   FUZZ_JOBS               (default: 1)
#   FUZZ_ARTIFACT_DIR       (default: fuzz/artifacts)
#   ASAN_TARGETS            (default: -p quorix-common -p quorix-storage -p quorix-index -p quorix-painless)
#   TSAN_TARGETS            (default: -p quorix-common -p quorix-storage -p quorix-transport -p quorix-raft)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

MODE="${1:-all}"
NIGHTLY_TOOLCHAIN="${NIGHTLY_TOOLCHAIN:-nightly}"
FUZZ_TOTAL_SECONDS="${FUZZ_TOTAL_SECONDS:-86400}"
FUZZ_JOBS="${FUZZ_JOBS:-1}"
FUZZ_ARTIFACT_DIR="${FUZZ_ARTIFACT_DIR:-fuzz/artifacts}"

FUZZ_TARGETS=(
  fuzz_sax_ndjson
  fuzz_codecs
  fuzz_dfa_router
  fuzz_painless
  fuzz_qseg_qwal
  fuzz_quic_rkyv
  fuzz_wasm_host
)

DEFAULT_PER_TARGET="$(( FUZZ_TOTAL_SECONDS / ${#FUZZ_TARGETS[@]} ))"
FUZZ_PER_TARGET_SECONDS="${FUZZ_PER_TARGET_SECONDS:-${DEFAULT_PER_TARGET}}"

ASAN_TARGETS="${ASAN_TARGETS:--p quorix-common -p quorix-storage -p quorix-index -p quorix-painless}"
TSAN_TARGETS="${TSAN_TARGETS:--p quorix-common -p quorix-storage -p quorix-transport -p quorix-raft}"

run_fuzz() {
  if ! command -v cargo-fuzz >/dev/null 2>&1; then
    echo "ERROR: cargo-fuzz not found. Install with: cargo install cargo-fuzz" >&2
    exit 1
  fi

  mkdir -p "${FUZZ_ARTIFACT_DIR}"
  echo "==> Running cargo-fuzz campaign (${#FUZZ_TARGETS[@]} targets, ${FUZZ_PER_TARGET_SECONDS}s each)"

  for target in "${FUZZ_TARGETS[@]}"; do
    local corpus_dir="fuzz/corpus/${target}"
    local artifact_dir="${FUZZ_ARTIFACT_DIR}/${target}"
    mkdir -p "${corpus_dir}" "${artifact_dir}"
    echo "--- fuzz target: ${target} (${FUZZ_PER_TARGET_SECONDS}s, jobs=${FUZZ_JOBS})"
    cargo "+${NIGHTLY_TOOLCHAIN}" fuzz run "${target}" "${corpus_dir}" \
      --fuzz-dir fuzz \
      --jobs "${FUZZ_JOBS}" \
      -- \
      -max_total_time="${FUZZ_PER_TARGET_SECONDS}" \
      -artifact_prefix="${artifact_dir}/"
  done
}

run_miri() {
  echo "==> Running Miri Strict Provenance (${NIGHTLY_TOOLCHAIN})"
  export MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-symbolic-alignment-check"
  cargo "+${NIGHTLY_TOOLCHAIN}" miri nextest run \
    -p quorix-common \
    -p quorix-storage \
    -p quorix-query \
    -p quorix-painless
}

run_asan() {
  local target_triple
  target_triple="$(rustc "+${NIGHTLY_TOOLCHAIN}" -vV | awk '/host:/ {print $2}')"
  echo "==> Running ASAN tests on ${target_triple} (${ASAN_TARGETS})"
  # shellcheck disable=SC2086
  RUSTFLAGS="-Zsanitizer=address" \
    ASAN_OPTIONS="detect_leaks=0:halt_on_error=1:abort_on_error=1" \
    cargo "+${NIGHTLY_TOOLCHAIN}" test --target "${target_triple}" ${ASAN_TARGETS}
}

run_tsan() {
  local target_triple
  target_triple="$(rustc "+${NIGHTLY_TOOLCHAIN}" -vV | awk '/host:/ {print $2}')"
  echo "==> Running TSAN tests on ${target_triple} (${TSAN_TARGETS})"
  # shellcheck disable=SC2086
  RUSTFLAGS="-Zsanitizer=thread" \
    TSAN_OPTIONS="halt_on_error=1:second_deadlock_stack=1" \
    cargo "+${NIGHTLY_TOOLCHAIN}" test --target "${target_triple}" ${TSAN_TARGETS}
}

run_deny() {
  echo "==> Running cargo deny check"
  cargo deny check
}

run_audit() {
  echo "==> Running automated unsafe inventory + in-process fuzz smoke suite"
  cargo nextest run -p quorix-conformance --test it security_audit::
}

case "${MODE}" in
  all)
    run_deny
    run_audit
    run_miri
    run_asan
    run_tsan
    run_fuzz
    ;;
  fuzz)
    run_fuzz
    ;;
  miri)
    run_miri
    ;;
  asan)
    run_asan
    ;;
  tsan)
    run_tsan
    ;;
  deny)
    run_deny
    ;;
  audit)
    run_audit
    ;;
  -h|--help)
    sed -n '2,21p' "${BASH_SOURCE[0]}"
    ;;
  *)
    echo "ERROR: unknown mode '${MODE}'. Expected: all|fuzz|miri|asan|tsan|deny|audit" >&2
    exit 2
    ;;
esac

echo "==> GA security audit (${MODE}) completed successfully."
