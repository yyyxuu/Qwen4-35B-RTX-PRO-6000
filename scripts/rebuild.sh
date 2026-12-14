#!/usr/bin/env bash
# Build or incrementally rebuild tensorfold:source for RTX PRO 6000 (sm_120, x86_64).
# Automatically creates tensorfold:builder (CUDA 13.0.2 devel + Zig 0.17.0) on first run.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
cd "$ROOT_DIR"

has_image() { docker image inspect "$1" >/dev/null 2>&1; }

if ! has_image tensorfold:builder; then
  echo "[rebuild] tensorfold:builder not found; building CUDA 13.0.2 + Zig 0.17.0 builder image..."
  docker build -t tensorfold:builder -f - "$ROOT_DIR" <<'DOCKERFILE'
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04
ARG ZIG_VERSION=0.17.0
RUN sed -i -E "s|//archive.ubuntu.com|//mirrors.tuna.tsinghua.edu.cn|g; s|//security.ubuntu.com|//mirrors.tuna.tsinghua.edu.cn|g" /etc/apt/sources.list.d/ubuntu.sources \
  && apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils git build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/zig.tar.xz "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" \
    && mkdir -p /opt/zig \
    && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
    && rm /tmp/zig.tar.xz \
    && /opt/zig/zig version
DOCKERFILE
fi

t0=$(date +%s)
echo "[rebuild] Building tensorfold-native for sm_120 with persistent .zig-cache..."
docker run --rm \
  -u "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v "$ROOT_DIR/TensorFold:/tensorfold" \
  -w /tensorfold \
  tensorfold:builder \
  /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120 -Doptimize=fast --cache-dir /tensorfold/.zig-cache --prefix /tensorfold/zig-out native

t1=$(date +%s)
echo "[rebuild] Compile finished in $((t1 - t0))s. Packaging tensorfold:source..."
docker build -q -f "$ROOT_DIR/Dockerfile.source" -t tensorfold:source "$ROOT_DIR"

t2=$(date +%s)
echo "[rebuild] Packaged tensorfold:source in $((t2 - t1))s (total $((t2 - t0))s)."
