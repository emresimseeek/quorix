#!/usr/bin/env bash
# Verify production Quorix Docker images against size, dynamic linkage,
# and seccomp io_uring EPERM fallback contracts.
#
# Usage:
#   docker/verify-images.sh [GLIBC_IMAGE] [STATIC_IMAGE]
#
# Environment variables:
#   MAX_GLIBC_MB    (default: 350)
#   MAX_STATIC_MB   (default: 300)
#   SECCOMP_PROFILE (optional path to seccomp profile denying io_uring_setup)

set -euo pipefail

GLIBC_IMAGE="${1:-ghcr.io/emresimseeek/quorix:1.0.2}"
STATIC_IMAGE="${2:-ghcr.io/emresimseeek/quorix:1.0.2-static}"
MAX_GLIBC_MB="${MAX_GLIBC_MB:-350}"
MAX_STATIC_MB="${MAX_STATIC_MB:-300}"
MAX_GLIBC_BYTES=$((MAX_GLIBC_MB * 1024 * 1024))
MAX_STATIC_BYTES=$((MAX_STATIC_MB * 1024 * 1024))

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "ERROR: required command '$1' not found" >&2
        exit 1
    }
}

check_image_size() {
    local image="$1"
    local max_bytes="$2"
    local label="$3"

    local size_bytes
    size_bytes="$(docker image inspect --format='{{.Size}}' "${image}")"
    local size_mb
    size_mb="$(awk "BEGIN { printf \"%.2f\", ${size_bytes} / (1024 * 1024) }")"
    local limit_mb
    limit_mb="$(awk "BEGIN { printf \"%.2f\", ${max_bytes} / (1024 * 1024) }")"

    echo "[verify-images] ${label} image ${image}: ${size_mb} MB (limit < ${limit_mb} MB)"
    if [ "${size_bytes}" -ge "${max_bytes}" ]; then
        echo "ERROR: ${label} image exceeds size budget (${size_bytes} >= ${max_bytes} bytes)" >&2
        exit 1
    fi
}

check_non_root_user() {
    local image="$1"
    local user
    user="$(docker image inspect --format='{{.Config.User}}' "${image}")"
    echo "[verify-images] ${image} USER=${user}"
    if [ -z "${user}" ] || [ "${user}" = "0" ] || [ "${user}" = "0:0" ] || [ "${user}" = "root" ]; then
        echo "ERROR: ${image} must run as a non-root user (got '${user}')" >&2
        exit 1
    fi
}

check_glibc_ldd_contract() {
    local image="$1"
    local container_id
    container_id="$(docker create "${image}" --version)"
    trap 'docker rm -f "${container_id}" >/dev/null 2>&1 || true' RETURN

    local tmp_bin
    tmp_bin="$(mktemp)"
    docker cp "${container_id}:/usr/local/bin/quorix" "${tmp_bin}"

    echo "[verify-images] Checking dynamic symbol contract (glibc) on ${image}"
    if command -v ldd >/dev/null 2>&1; then
        local ldd_out
        ldd_out="$(ldd "${tmp_bin}" 2>&1 || true)"
        echo "${ldd_out}"
        # Reject heavy or forbidden dynamic dependencies; allow only libc/libm/libdl/libpthread/libgcc_s/ld-linux/linux-vdso.
        if echo "${ldd_out}" | grep -E '=>\s+/' | grep -vqE '(libc\.so|libm\.so|libdl\.so|libpthread\.so|librt\.so|libgcc_s\.so|ld-linux)'; then
            echo "ERROR: unexpected shared library linked into ${image}" >&2
            rm -f "${tmp_bin}"
            exit 1
        fi
    elif command -v readelf >/dev/null 2>&1; then
        local needed
        needed="$(readelf -d "${tmp_bin}" | grep NEEDED || true)"
        echo "${needed}"
        if echo "${needed}" | grep -vqE '(libc\.so|libm\.so|libdl\.so|libpthread\.so|librt\.so|libgcc_s\.so|ld-linux)'; then
            echo "ERROR: unexpected DT_NEEDED library in ${image}" >&2
            rm -f "${tmp_bin}"
            exit 1
        fi
    else
        echo "WARN: neither ldd nor readelf installed; skipping local symbol dump"
    fi

    rm -f "${tmp_bin}"
}

check_static_binary_contract() {
    local image="$1"
    local container_id
    container_id="$(docker create "${image}" --version)"
    trap 'docker rm -f "${container_id}" >/dev/null 2>&1 || true' RETURN

    local tmp_bin
    tmp_bin="$(mktemp)"
    docker cp "${container_id}:/quorix" "${tmp_bin}"

    echo "[verify-images] Checking static musl contract on ${image}"
    if command -v file >/dev/null 2>&1; then
        local file_out
        file_out="$(file "${tmp_bin}")"
        echo "${file_out}"
        if ! echo "${file_out}" | grep -qi 'statically linked'; then
            echo "ERROR: ${image} binary is not statically linked" >&2
            rm -f "${tmp_bin}"
            exit 1
        fi
    fi

    rm -f "${tmp_bin}"
}

check_seccomp_fallback() {
    local image="$1"
    local label="$2"
    local seccomp_arg=()

    if [ -n "${SECCOMP_PROFILE:-}" ] && [ -f "${SECCOMP_PROFILE}" ]; then
        seccomp_arg=(--security-opt "seccomp=${SECCOMP_PROFILE}")
    else
        local tmp_profile
        tmp_profile="$(mktemp)"
        cat >"${tmp_profile}" <<'EOF'
{
  "defaultAction": "SCMP_ACT_ALLOW",
  "syscalls": [
    {
      "names": ["io_uring_setup", "io_uring_enter", "io_uring_register"],
      "action": "SCMP_ACT_ERRNO",
      "errnoRet": 1
    }
  ]
}
EOF
        seccomp_arg=(--security-opt "seccomp=${tmp_profile}")
        trap 'rm -f "'"${tmp_profile}"'"' RETURN
    fi

    echo "[verify-images] Running seccomp io_uring EPERM fallback smoke check on ${label} (${image})"
    docker run --rm "${seccomp_arg[@]}" --read-only "${image}" --version
}

require_cmd docker

check_image_size "${GLIBC_IMAGE}" "${MAX_GLIBC_BYTES}" "glibc-slim"
check_non_root_user "${GLIBC_IMAGE}"
check_glibc_ldd_contract "${GLIBC_IMAGE}"
check_seccomp_fallback "${GLIBC_IMAGE}" "glibc-slim"

check_image_size "${STATIC_IMAGE}" "${MAX_STATIC_BYTES}" "static-musl"
check_non_root_user "${STATIC_IMAGE}"
check_static_binary_contract "${STATIC_IMAGE}"
check_seccomp_fallback "${STATIC_IMAGE}" "static-musl"

echo "[verify-images] All image checks PASSED."
