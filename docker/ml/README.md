# `quorix-ml` CUDA / glibc runtime image

`docker/Dockerfile.quorix-ml-cuda` builds the multi-stage `quorix-ml` GPU inference
runtime (`ghcr.io/emresimseeek/quorix-ml:<version>-cuda`).

Stages:

1. `ort-gpu` downloads the official ONNX Runtime GPU release matching `ORT_VERSION`
   and validates `libonnxruntime.so`, `libonnxruntime_providers_cuda.so`,
   `libonnxruntime_providers_tensorrt.so`, and `libonnxruntime_providers_shared.so`.
2. `quorix-onnx-build` compiles `quorix-ml` with `--features onnx` (dynamic `ort` /
   `dlopen`) together with the `quorix` CLI release binary, then runs a
   `quorix --version` / `quorix --help` smoke check.
3. `quorix-ml-runtime` is based on `nvidia/cuda:12.6.3-runtime-ubuntu24.04`
   (glibc 2.39, compatible with the Debian 12 glibc 2.36 `quorix` binary), bundles the
   ONNX Runtime GPU shared libraries under `/opt/onnxruntime/lib`, sets
   `ORT_DYLIB_PATH=/opt/onnxruntime/lib/libonnxruntime.so`, runs as the non-root
   `quorix` user, and installs a `HEALTHCHECK` plus `smoke-test` entrypoint command.

```sh
docker build -f docker/Dockerfile.quorix-ml-cuda \
  -t ghcr.io/emresimseeek/quorix-ml:1.0.1-cuda .

docker run --rm --gpus all ghcr.io/emresimseeek/quorix-ml:1.0.1-cuda smoke-test
docker run --rm --gpus all -v "$PWD/config:/etc/quorix:ro" \
  ghcr.io/emresimseeek/quorix-ml:1.0.1-cuda quorix --config /etc/quorix/quorix.yml
```
