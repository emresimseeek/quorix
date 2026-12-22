#!/usr/bin/env bash
# Automated portability & symbol contract verifier for Quorix release binaries.
#
# Verifies:
#   - Linux glibc: ldd + objdump -T allow only libc/libm/libdl/libpthread/ld-linux,
#     enforce a max GLIBC_2.28 symbol version, and reject unguarded static AVX-512
#     (zmm) instructions in the baseline x86-64-v2 build.
#   - Linux musl: file + ldd confirm 100% static linking with no dynamic libc.
#   - macOS arm64: otool -L allows only /usr/lib/libSystem.B.dylib (plus standard
#     /System/Library/Frameworks/*), and codesign -d --entitlements - confirms
#     com.apple.security.cs.allow-jit for Cranelift Painless JIT.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENTITLEMENTS="${REPO_ROOT}/config/entitlements/quorix-macos.entitlements"

BINARY=""
TARGET=""
EXPECTED_GLIBC="${EXPECTED_GLIBC:-2.28}"

usage() {
  cat <<'EOF'
Usage: scripts/release/verify-portability.sh --binary <PATH> --target <TRIPLE> [options]

Options:
  --binary <PATH>          Binary to verify (required)
  --target <TRIPLE>        Target triple (required):
                             x86_64-unknown-linux-gnu
                             aarch64-unknown-linux-gnu
                             x86_64-unknown-linux-musl
                             aarch64-apple-darwin
  --expected-glibc <VER>   Max allowed GLIBC symbol version (default: 2.28)
  -h, --help               Show this help
EOF
}

fail() {
  echo "[verify-portability] FAIL (${TARGET:-unknown}): $*" >&2
  exit 1
}

require_tool() {
  command -v "$1" >/dev/null 2>&1 || fail "required tool '$1' not found in PATH"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --binary)
      [[ $# -ge 2 ]] || fail "missing value for --binary"
      BINARY="$2"
      shift 2
      ;;
    --binary=*)
      BINARY="${1#*=}"
      shift
      ;;
    --target)
      [[ $# -ge 2 ]] || fail "missing value for --target"
      TARGET="$2"
      shift 2
      ;;
    --target=*)
      TARGET="${1#*=}"
      shift
      ;;
    --expected-glibc)
      [[ $# -ge 2 ]] || fail "missing value for --expected-glibc"
      EXPECTED_GLIBC="$2"
      shift 2
      ;;
    --expected-glibc=*)
      EXPECTED_GLIBC="${1#*=}"
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      fail "unknown argument '$1' (run with --help for usage)"
      ;;
  esac
done

[[ -n "${BINARY}" ]] || fail "--binary is required"
[[ -n "${TARGET}" ]] || fail "--target is required"
[[ -f "${BINARY}" ]] || fail "binary not found: ${BINARY}"
[[ -x "${BINARY}" ]] || fail "binary is not executable: ${BINARY}"
[[ "${EXPECTED_GLIBC}" =~ ^[0-9]+\.[0-9]+$ ]] || fail "invalid --expected-glibc '${EXPECTED_GLIBC}' (expected MAJOR.MINOR)"

verify_linux_glibc() {
  require_tool ldd
  require_tool objdump

  local ldd_output
  if ! ldd_output="$(ldd "${BINARY}" 2>&1)"; then
    fail "ldd failed: ${ldd_output}"
  fi

  local line trimmed lib base saw_libc=0
  while IFS= read -r line; do
    [[ -n "${line}" ]] || continue
    [[ "${line}" =~ [^[:space:]] ]] || continue
    if [[ "${line}" == *"not a dynamic executable"* || "${line}" == *"statically linked"* ]]; then
      fail "expected dynamic glibc binary, ldd reported: ${line}"
    fi
    if [[ "${line}" == *"not found"* ]]; then
      fail "unresolved shared library dependency: ${line}"
    fi
    trimmed="$(printf '%s' "${line}" | sed 's/^[[:space:]]*//')"
    lib="${trimmed%%[[:space:]]*}"
    base="${lib##*/}"
    case "${base}" in
      libc.so.6)
        saw_libc=1
        ;;
      libm.so.6 | libdl.so.2 | libpthread.so.0 | linux-vdso.so.1)
        ;;
      ld-linux*)
        ;;
      *)
        fail "unexpected shared library dependency: ${line}"
        ;;
    esac
  done <<< "${ldd_output}"
  [[ "${saw_libc}" -eq 1 ]] || fail "ldd output did not list libc.so.6"

  # Direct DT_NEEDED entries must also match the strict allowlist.
  local needed
  needed="$(objdump -p "${BINARY}" 2>/dev/null | awk '/^[[:space:]]*NEEDED/ {print $2}')"
  [[ -n "${needed}" ]] || fail "objdump -p found no NEEDED libraries"
  while IFS= read -r lib; do
    [[ -n "${lib}" ]] || continue
    case "${lib}" in
      libc.so.6 | libm.so.6 | libdl.so.2 | libpthread.so.0) ;;
      *) fail "unexpected DT_NEEDED library: ${lib}" ;;
    esac
  done <<< "${needed}"

  local dynsym versions version ver major minor
  dynsym="$(objdump -T "${BINARY}" 2>&1)" || fail "objdump -T failed: ${dynsym}"
  if printf '%s\n' "${dynsym}" | grep -qE 'GLIBC_(PRIVATE|ABI_)'; then
    fail "found disallowed GLIBC_PRIVATE/GLIBC_ABI symbol version"
  fi
  versions="$(printf '%s\n' "${dynsym}" | grep -oE 'GLIBC_[0-9]+(\.[0-9]+)*' | sort -u || true)"
  [[ -n "${versions}" ]] || fail "objdump -T found no GLIBC_* symbol versions"

  local expected_major="${EXPECTED_GLIBC%%.*}"
  local expected_minor="${EXPECTED_GLIBC#*.}"
  while IFS= read -r version; do
    [[ -n "${version}" ]] || continue
    ver="${version#GLIBC_}"
    major="${ver%%.*}"
    minor="${ver#*.}"
    minor="${minor%%.*}"
    if [[ "${major}" -gt "${expected_major}" ]] ||
      { [[ "${major}" -eq "${expected_major}" ]] && [[ "${minor}" -gt "${expected_minor}" ]]; }; then
      fail "symbol version ${version} exceeds allowed GLIBC_${EXPECTED_GLIBC}"
    fi
  done <<< "${versions}"
}

verify_no_unguarded_avx512() {
  require_tool objdump
  local disasm_file
  disasm_file="$(mktemp "${TMPDIR:-/tmp}/quorix-objdump.XXXXXX")" || fail "mktemp failed"
  if ! objdump -d --no-show-raw-insn "${BINARY}" > "${disasm_file}" 2>&1; then
    rm -f "${disasm_file}"
    fail "objdump -d failed"
  fi

  local current_sym="" line lower_sym bad=0
  local sym_re='^[0-9a-fA-F]+ <(.+)>:$'
  local zmm_re='zmm[0-9]+'
  while IFS= read -r line; do
    if [[ "${line}" =~ ${sym_re} ]]; then
      current_sym="${BASH_REMATCH[1]}"
      continue
    fi
    if [[ "${line}" =~ ${zmm_re} ]]; then
      lower_sym="$(printf '%s' "${current_sym}" | tr '[:upper:]' '[:lower:]')"
      case "${lower_sym}" in
        *avx512* | *avx_512* | *x86::v4* | *x86_64::v4*)
          # Runtime feature-gated AVX-512 kernel; guarded by is_x86_feature_detected!.
          ;;
        *)
          bad=$((bad + 1))
          echo "[verify-portability] unguarded AVX-512 instruction in <${current_sym}>: ${line}" >&2
          ;;
      esac
    fi
  done < "${disasm_file}"
  rm -f "${disasm_file}"
  [[ "${bad}" -eq 0 ]] || fail "detected ${bad} unguarded AVX-512 (zmm) instruction(s) in x86-64-v2 baseline build"
}

verify_linux_musl() {
  require_tool file
  local file_out
  file_out="$(file -b "${BINARY}" 2>&1)" || fail "file failed: ${file_out}"
  if [[ "${file_out}" == *"dynamically linked"* ]]; then
    fail "musl binary is dynamically linked: ${file_out}"
  fi
  if [[ "${file_out}" != *"statically linked"* && "${file_out}" != *"static-pie linked"* ]]; then
    fail "musl binary is not reported as statically linked: ${file_out}"
  fi

  if command -v ldd >/dev/null 2>&1; then
    local ldd_output ldd_status=0
    ldd_output="$(ldd "${BINARY}" 2>&1)" || ldd_status=$?
    if printf '%s\n' "${ldd_output}" | grep -qE '=>|libc\.so\.6'; then
      fail "ldd reported dynamic dependencies for musl binary: ${ldd_output}"
    fi
    if [[ "${ldd_status}" -eq 0 ]] &&
      ! printf '%s\n' "${ldd_output}" | grep -qiE 'not a dynamic executable|statically linked|not a valid dynamic program|not a dynamic'; then
      fail "ldd did not confirm a static executable: ${ldd_output}"
    fi
  fi

  if command -v objdump >/dev/null 2>&1; then
    if objdump -p "${BINARY}" 2>/dev/null | grep -qE '^[[:space:]]*NEEDED'; then
      fail "musl binary contains DT_NEEDED dynamic dependencies"
    fi
  fi
}

verify_macos() {
  [[ "$(uname -s)" == "Darwin" ]] || fail "macOS verification must run on a Darwin host"
  require_tool otool
  require_tool codesign
  require_tool file

  local file_out
  file_out="$(file -b "${BINARY}" 2>&1)" || fail "file failed: ${file_out}"
  [[ "${file_out}" == *"arm64"* ]] || fail "expected arm64 Mach-O binary, file reported: ${file_out}"

  local otool_output
  if ! otool_output="$(otool -L "${BINARY}" 2>&1)"; then
    fail "otool -L failed: ${otool_output}"
  fi

  local line trimmed lib saw_libsystem=0
  while IFS= read -r line; do
    [[ -n "${line}" ]] || continue
    [[ "${line}" =~ [^[:space:]] ]] || continue
    # Header line (path:) has no leading whitespace; library lines are indented.
    if [[ "${line}" != [[:space:]]* ]]; then
      continue
    fi
    trimmed="$(printf '%s' "${line}" | sed 's/^[[:space:]]*//')"
    lib="${trimmed%%[[:space:]]*}"
    case "${lib}" in
      /usr/lib/libSystem.B.dylib)
        saw_libsystem=$((saw_libsystem + 1))
        ;;
      /System/Library/Frameworks/*)
        # Standard Apple system frameworks are permitted.
        ;;
      *)
        fail "unexpected macOS dylib dependency: ${line}"
        ;;
    esac
  done <<< "${otool_output}"
  [[ "${saw_libsystem}" -ge 1 ]] || fail "otool -L did not list /usr/lib/libSystem.B.dylib"

  if ! codesign --verify --strict --verbose=2 "${BINARY}" >/dev/null 2>&1; then
    fail "codesign --verify --strict failed for ${BINARY}"
  fi

  local entitlements_out
  entitlements_out="$(codesign -d --entitlements - --xml "${BINARY}" 2>&1 ||
    codesign -d --entitlements - "${BINARY}" 2>&1 || true)"
  if ! printf '%s' "${entitlements_out}" | grep -q 'com.apple.security.cs.allow-jit'; then
    fail "missing com.apple.security.cs.allow-jit entitlement"
  fi
  if ! printf '%s' "${entitlements_out}" | tr '\n' ' ' |
    grep -qE '<key>com\.apple\.security\.cs\.allow-jit</key>[[:space:]]*<true[[:space:]]*/?>'; then
    fail "com.apple.security.cs.allow-jit entitlement is not granted (true)"
  fi

  if [[ -f "${ENTITLEMENTS}" ]]; then
    grep -q '<key>com.apple.security.cs.allow-jit</key>' "${ENTITLEMENTS}" ||
      fail "repository entitlement plist is missing com.apple.security.cs.allow-jit"
  else
    fail "repository entitlement plist not found: ${ENTITLEMENTS}"
  fi
}

case "${TARGET}" in
  x86_64-unknown-linux-gnu)
    verify_linux_glibc
    verify_no_unguarded_avx512
    ;;
  aarch64-unknown-linux-gnu)
    verify_linux_glibc
    ;;
  x86_64-unknown-linux-musl)
    verify_linux_musl
    ;;
  aarch64-apple-darwin)
    verify_macos
    ;;
  *)
    fail "unsupported target '${TARGET}'"
    ;;
esac

echo "[verify-portability] PASS target=${TARGET} binary=${BINARY}"
