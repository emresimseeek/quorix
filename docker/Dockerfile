# syntax=docker/dockerfile:1.7
#
# Production multi-arch glibc image for `ghcr.io/emresimseeek/quorix:<version>`.
#
# Targets:
#   - linux/amd64 (x86_64-unknown-linux-gnu, portable glibc 2.28 floor)
#   - linux/arm64 (aarch64-unknown-linux-gnu, portable glibc 2.28 floor)
#
# Dynamic linkage contract: ONLY libc, libm, libdl, libpthread/libgcc_s/ld-linux (no OpenSSL/libstdc++/libonnxruntime).
# Seccomp compatibility: io_uring EPERM/ENOSYS automatically falls back to thread-pool pread/pwrite.
#
# Quickstart (security is off by default, so publish on loopback only):
#   docker run -d -p 127.0.0.1:9200:9200 -v quorix-data:/var/lib/quorix/data quorix:1.0.0

ARG RUST_VERSION=1.100.1
ARG RUSTUP_VERSION=1.29.3
ARG QUORIX_VERSION=1.0.0
# Where the binary comes from: `builder` compiles it here, `prebuilt` takes image-bin/<arch>/quorix from the
# build context (the release does this, so that the images hold the optimised release binaries).
ARG QUORIX_BINARY=builder

# ---------------------------------------------------------------------------------------
# Stage 1: portable glibc 2.28 build stage
# ---------------------------------------------------------------------------------------
FROM almalinux:8.10-20261114@sha256:768bedc30fe0a536adb0a65d2eddb7caad364e514fbddd0ae9e026975f590342 AS builder

ARG RUST_VERSION
ARG RUSTUP_VERSION
ARG QUORIX_VERSION
ARG CARGO_FEATURES=""
ARG TARGETARCH=amd64

# AlmaLinux 8 ships glibc 2.28, which sets the symbol floor of the binary.
RUN dnf install -y --setopt=install_weak_deps=False ca-certificates gcc gcc-c++ make binutils pkgconf-pkg-config \
    && dnf clean all

ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:$PATH
RUN set -eux; \
    arch="$(uname -m)"; \
    case "${arch}" in \
        x86_64) sum=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55 ;; \
        aarch64) sum=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282 ;; \
        *) echo "unsupported architecture: ${arch}" >&2; exit 1 ;; \
    esac; \
    curl -fsSLo /tmp/rustup-init "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/${arch}-unknown-linux-gnu/rustup-init"; \
    echo "${sum}  /tmp/rustup-init" | sha256sum -c -; \
    chmod +x /tmp/rustup-init; \
    /tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain "${RUST_VERSION}"; \
    rm /tmp/rustup-init

WORKDIR /src

COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
COPY xtask ./xtask
COPY proto ./proto
COPY config ./config
COPY benches ./benches

# Build stripped release binary targeting glibc 2.28 compatibility (AlmaLinux 8 baseline).
# If CARGO_FEATURES is non-empty, pass it through; default builds the lean core server.
RUN set -eux; \
    if [ -n "${CARGO_FEATURES}" ]; then \
        cargo build --release --locked -p quorix-cli --bin quorix --features "${CARGO_FEATURES}"; \
    else \
        cargo build --release --locked -p quorix-cli --bin quorix; \
    fi; \
    strip --strip-unneeded /src/target/release/quorix; \
    /src/target/release/quorix --version

# Validate dynamic linkage contract at build time (only core glibc system libs).
RUN set -eux; \
    ldd /src/target/release/quorix | tee /tmp/quorix.ldd; \
    if grep -E 'libssl\.so|libcrypto\.so|libonnxruntime\.so|libstdc\+\+\.so' /tmp/quorix.ldd; then \
        echo "ERROR: forbidden dynamic library linked into quorix glibc binary" >&2; \
        exit 1; \
    fi

# Empty data directory, copied with the runtime user's ownership.
RUN mkdir -p /out/quorix-data

# ---------------------------------------------------------------------------------------
# Stage 1b: a binary that was built before, laid out like the result of stage 1
# ---------------------------------------------------------------------------------------
FROM scratch AS prebuilt

ARG TARGETARCH
COPY image-bin/${TARGETARCH}/quorix /src/target/release/quorix
COPY image-bin/data /out/quorix-data

FROM ${QUORIX_BINARY} AS binary

# ---------------------------------------------------------------------------------------
# Stage 2: minimal non-root runtime image (distroless cc-debian12)
# ---------------------------------------------------------------------------------------
FROM gcr.io/distroless/cc-debian12:nonroot@sha256:9dac0a79194e45a7da0158a9c6da57b217585af0786db3845d1f0ec1a0dd182f AS runtime

ARG QUORIX_VERSION

LABEL org.opencontainers.image.title="quorix" \
      org.opencontainers.image.description="Quorix — zero-JVM Rust search engine (OpenSearch 3.10.1 / Lucene 10.6.0 compatible)" \
      org.opencontainers.image.version="${QUORIX_VERSION}" \
      org.opencontainers.image.ref.name="ghcr.io/emresimseeek/quorix:${QUORIX_VERSION}" \
      org.opencontainers.image.source="https://github.com/emresimseeek/quorix" \
      org.opencontainers.image.licenses="MIT OR Apache-2.0" \
      io.quorix.runtime.libc="glibc-2.28" \
      io.quorix.runtime.seccomp="io_uring-fallback-safe"

COPY --from=binary --chown=65532:65532 /src/target/release/quorix /usr/local/bin/quorix

COPY --from=binary --chown=65532:65532 /out/quorix-data /var/lib/quorix/data

# Distroless nonroot UID/GID is 65532 (override via podSecurityContext in K8s as needed).
USER 65532:65532
WORKDIR /var/lib/quorix

VOLUME /var/lib/quorix/data
EXPOSE 9200 9300 9301

# The runtime image has no shell or curl; the binary probes itself (200 or 401 means up).
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["/usr/local/bin/quorix", "health"]

ENTRYPOINT ["/usr/local/bin/quorix"]
# Listen on the container interface; publish the port to choose who can reach it.
CMD ["-E", "network.host=0.0.0.0", "-E", "quorix.insecure.allow_remote=true", "-E", "path.data=/var/lib/quorix/data"]
