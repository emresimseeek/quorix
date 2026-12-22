#!/bin/sh
# Smoke-test entrypoint for the quorix-ml CUDA/glibc container image.
set -eu

export ORT_DYLIB_PATH="${ORT_DYLIB_PATH:-/opt/onnxruntime/lib/libonnxruntime.so}"
ORT_LIB_DIR="$(dirname "$ORT_DYLIB_PATH")"
export LD_LIBRARY_PATH="${ORT_LIB_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

smoke_test() {
    if ! command -v quorix >/dev/null 2>&1; then
        echo "quorix binary not found in PATH" >&2
        exit 1
    fi
    if [ ! -r "$ORT_DYLIB_PATH" ]; then
        echo "ORT_DYLIB_PATH is not readable: $ORT_DYLIB_PATH" >&2
        exit 1
    fi
    for lib in \
        libonnxruntime.so \
        libonnxruntime_providers_cuda.so \
        libonnxruntime_providers_tensorrt.so \
        libonnxruntime_providers_shared.so
    do
        if [ ! -r "$ORT_LIB_DIR/$lib" ]; then
            echo "missing ONNX Runtime shared library: $ORT_LIB_DIR/$lib" >&2
            exit 1
        fi
    done

    quorix --version >/dev/null
    quorix --help >/dev/null
    echo "quorix-ml CUDA smoke test passed (ORT_DYLIB_PATH=$ORT_DYLIB_PATH)"
}

case "${1:-}" in
    smoke-test)
        smoke_test
        ;;
    healthcheck)
        # Liveness probe: the node must answer on HTTP (200, or 401 when security is enabled).
        exec quorix health
        ;;
    quorix)
        shift
        smoke_test
        exec quorix "$@"
        ;;
    "")
        smoke_test
        exec quorix -E network.host=0.0.0.0 -E quorix.insecure.allow_remote=true -E path.data=/var/lib/quorix/data
        ;;
    *)
        smoke_test
        exec "$@"
        ;;
esac
