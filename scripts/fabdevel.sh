#!/usr/bin/env bash
# Fabricate the CUDA devel toolchain image without pulling the 11.4GB upstream
# `nvidia/cuda:13.0.2-devel-ubuntu24.04`: registry mirrors stall on its largest
# layer. Build the equivalent from the 562MB base image + NVIDIA pip wheels
# (nvcc, CUDA runtime headers + static libs, CCCL) + gcc, then commit under the
# canonical tag that `scripts/rebuild.sh` expects.
#
# Env overrides:
#   TAG       target tag            (default nvidia/cuda:13.0.2-devel-ubuntu24.04)
#   MIRROR    registry mirror       (default docker.m.daocloud.io)
#   UV_INDEX  pip index for wheels  (default pypi.org; tuna works too)
# Idempotent: skipped when the target tag already passes the smoke test.
set -euo pipefail

TAG="${TAG:-nvidia/cuda:13.0.2-devel-ubuntu24.04}"
MIRROR="${MIRROR:-docker.m.daocloud.io}"
UV_INDEX="${UV_INDEX:-https://pypi.org/simple}"
BASE="nvidia/cuda:13.0.2-base-ubuntu24.04"
NAME="tf-fabdevel"
SMOKE_SRC='#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
__global__ void k(){}
int main(){return 0;}'

smoke() { # $1 = image
  docker run --rm "$1" bash -c "printf '%s\n' '$SMOKE_SRC' > /tmp/t.cu; cd /tmp && /usr/local/cuda/bin/nvcc /tmp/t.cu -o /tmp/t.bin" >/dev/null 2>&1
}

if smoke "$TAG"; then echo "[fabdevel] $TAG already functional; skip"; exit 0; fi

# 1) base image via mirror (small layers pull fine), retag to canonical name
if ! docker image inspect "$BASE" >/dev/null 2>&1; then
  docker pull -q "$MIRROR/$BASE" && docker tag "$MIRROR/$BASE" "$BASE"
fi

# 2) uv on host (wheels are installed inside the container)
UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"
if [ ! -x "$UV_BIN" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
  UV_BIN="$HOME/.local/bin/uv"
fi

# 3) assemble the toolkit tree inside a throwaway container
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" "$BASE" sleep infinity >/dev/null
docker cp "$UV_BIN" "$NAME:/usr/local/bin/uv"
docker exec "$NAME" bash -c "
set -e
chmod +x /usr/local/bin/uv
/usr/local/bin/uv venv /opt/nvcc-venv >/dev/null
/usr/local/bin/uv pip install -q --python /opt/nvcc-venv/bin/python --index-url '$UV_INDEX' nvidia-cuda-nvcc==13.5.79 nvidia-cuda-runtime==13.5.76 nvidia-cuda-cccl==13.3.5.0.6
SP=\$(find /opt/nvcc-venv/lib -maxdepth 3 -type d -path '*site-packages')
C=\$SP/nvidia/cu13
rm -rf /usr/local/cuda
mkdir -p /usr/local/cuda/{bin,include,lib64,nvvm}
cp -a \$C/bin/.   /usr/local/cuda/bin/
cp -a \$C/include/. /usr/local/cuda/include/
cp -a \$C/nvvm/.  /usr/local/cuda/nvvm/ 2>/dev/null || true
cp -a \$C/lib/.   /usr/local/cuda/lib64/
test -f /usr/local/cuda/include/cuda_runtime.h || { echo 'missing cuda_runtime.h'; exit 1; }
test -f /usr/local/cuda/include/nv/target || { echo 'missing nv/target (cccl)'; exit 1; }
sed -i -E 's|//archive.ubuntu.com|//mirrors.tuna.tsinghua.edu.cn|g; s|//security.ubuntu.com|//mirrors.tuna.tsinghua.edu.cn|g' /etc/apt/sources.list.d/ubuntu.sources
apt-get update -qq && apt-get install -y -qq g++ >/dev/null
export PATH=/usr/local/cuda/bin:$PATH CPATH=/usr/local/cuda/include LIBRARY_PATH=/usr/local/cuda/lib64
printf '%s\n' '$SMOKE_SRC' > /tmp/t.cu
cd /tmp && /usr/local/cuda/bin/nvcc /tmp/t.cu -o /tmp/t.bin
/usr/local/cuda/bin/nvcc --version | tail -1
echo '[fabdevel] in-container smoke OK'
"
docker commit --change "ENV PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CPATH=/usr/local/cuda/include LIBRARY_PATH=/usr/local/cuda/lib64" "$NAME" "$TAG" >/dev/null
docker rm -f "$NAME" >/dev/null

# 4) verify the committed tag end to end
smoke "$TAG" && echo "[fabdevel] $TAG ready (committed smoke OK)" || { echo "[fabdevel] committed image failed smoke" >&2; exit 1; }
