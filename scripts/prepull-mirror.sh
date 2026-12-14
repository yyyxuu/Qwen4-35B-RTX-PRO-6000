#!/usr/bin/env bash
# Pre-pull Docker base images through a registry mirror (hub.bei-feng.top by
# default) and retag them to their canonical names, so `docker build` resolves
# the FROM lines locally without touching registry-1.docker.io.
#
# Run once per machine before ./scripts/rebuild.sh when docker.io is
# unreachable (common on CN networks and hosts without registry-mirrors).
set -euo pipefail

MIRROR="${MIRROR:-hub.bei-feng.top}"

for img in \
  nvidia/cuda:13.0.2-devel-ubuntu24.04 \
  nvidia/cuda:13.0.2-base-ubuntu24.04 \
  ubuntu:24.04
do
  if docker image inspect "$img" >/dev/null 2>&1; then
    echo "[prepull] have: $img"
    continue
  fi
  if docker pull -q "$MIRROR/$img"; then
    docker tag "$MIRROR/$img" "$img"
    echo "[prepull] tagged: $img"
  elif docker pull -q "$MIRROR/library/$img"; then
    docker tag "$MIRROR/library/$img" "$img"
    echo "[prepull] tagged: $img"
  else
    echo "[prepull] FAILED: $img (tried $MIRROR/$img and $MIRROR/library/$img)" >&2
    exit 1
  fi
done
echo "[prepull] all base images ready"
