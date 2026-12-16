#!/usr/bin/env bash
# Serve Qwen/Qwen4-35B-A3B-FP8 (or BF16 / Cyber-Frost) with TensorFold on RTX PRO 6000 (sm_120).
#
# Usage: ./start.sh [restart] [extra tensorfold serve args]
#   ./start.sh                         # start in background on GPU 1, 0.0.0.0:8888
#   ./start.sh restart                 # stop, then start again
#   ./start.sh restart --tp 2          # stop, then start TP2 across GPU 1,0
#   DFLASH=0 ./start.sh restart        # use built-in MTP drafter instead of DFlash2
#   DRY_RUN=1 ./start.sh               # print the docker command and exit
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# shellcheck source=scripts/config.sh
source "$SCRIPT_DIR/scripts/config.sh"

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
WAIT_TIMEOUT="${WAIT_TIMEOUT:-600}"
MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help|-h|--help) usage; exit 0 ;;
esac

DRY=0; [[ "${DRY_RUN:-0}" == 1 ]] && DRY=1
USER_ARGS=("$@")

# If --tp 2 (or higher) is requested and GPU_ID is still single-GPU default, expand to 1,0 (GPU 1 primary)
EFFECTIVE_GPU_ID="$GPU_ID"
for ((i=0; i<${#USER_ARGS[@]}; i++)); do
  if [[ "${USER_ARGS[$i]}" == "--tp" && $((i+1)) -lt ${#USER_ARGS[@]} ]]; then
    if [[ "${USER_ARGS[$((i+1))]}" == "2" && "$EFFECTIVE_GPU_ID" != *","* ]]; then
      EFFECTIVE_GPU_ID="1,0"
    fi
  fi
done

API_HOST="$HOST"; [[ "$HOST" == 0.0.0.0 || "$HOST" == "::" ]] && API_HOST=127.0.0.1
URL="http://$API_HOST:$PORT"

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; }
served_name() {
  curl -s --max-time 5 "$URL/v1/models" 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null
}

command -v docker >/dev/null || die "docker is not installed"
if (( ! DRY )); then
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "Docker image '$IMAGE' not found locally. Build it first with: ./scripts/rebuild.sh"
fi

if (( ! DRY )) && [[ "$MODE" == start ]] && running; then
  log "$CONTAINER_NAME is already running (model: $(served_name || echo "starting"), port $PORT)."
  log "Use ./start.sh restart to restart it, or ./stop.sh to stop it."
  exit 0
fi

# Resolve model path: prefer LOCAL_MODEL_DIR if set and present, otherwise HF cache snapshot (with auto-download)
MOUNT_ARGS=(-v "$HF_CACHE:/huggingface:ro")
if [[ -n "${LOCAL_MODEL_DIR:-}" && -f "$LOCAL_MODEL_DIR/config.json" ]]; then
  HOST_SNAP="$LOCAL_MODEL_DIR"
  CONTAINER_SNAP="/model"
  MOUNT_ARGS+=(-v "$LOCAL_MODEL_DIR:/model:ro")
else
  REPO_DIR="models--${MODEL_ID//\//--}"
  SNAP_ROOT="$HF_CACHE/hub/$REPO_DIR/snapshots"
  if [[ ! -d "$SNAP_ROOT" || -z "$(ls -1A "$SNAP_ROOT" 2>/dev/null)" ]]; then
    if [[ "${AUTO_DOWNLOAD:-1}" == "1" ]] && (( ! DRY )); then
      log "Model $MODEL_ID not found at $SNAP_ROOT; downloading..."
      if command -v hf >/dev/null 2>&1; then
        HF_HUB_DISABLE_XET=1 hf download "$MODEL_ID"
      elif command -v huggingface-cli >/dev/null 2>&1; then
        HF_HUB_DISABLE_XET=1 huggingface-cli download "$MODEL_ID"
      else
        die "Neither hf nor huggingface-cli found; download $MODEL_ID manually."
      fi
    elif (( DRY )); then
      SNAP_REV="DRY_RUN_SNAPSHOT"
    else
      die "Model snapshot not found at $SNAP_ROOT. Download $MODEL_ID first (or set AUTO_DOWNLOAD=1)."
    fi
  fi
  if [[ -z "${SNAP_REV:-}" ]]; then
    SNAP_REV="$(ls -1t "$SNAP_ROOT" | head -n 1)"
  fi
  [[ -n "$SNAP_REV" ]] || die "No snapshot revision found in $SNAP_ROOT"
  HOST_SNAP="$SNAP_ROOT/$SNAP_REV"
  CONTAINER_SNAP="/huggingface/hub/$REPO_DIR/snapshots/$SNAP_REV"
fi

if [[ -d "$HOST_SNAP/tokenizer-compat" ]]; then
  [[ -e "$HOST_SNAP/tokenizer.json" ]] || ln -sf tokenizer-compat/tokenizer.json "$HOST_SNAP/tokenizer.json" 2>/dev/null || true
  [[ -e "$HOST_SNAP/chat_template.jinja" ]] || ln -sf tokenizer-compat/chat_template.jinja "$HOST_SNAP/chat_template.jinja" 2>/dev/null || true
fi

if (( ! DRY )) && [[ "$MODE" == restart ]] && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  ./stop.sh
elif (( ! DRY )) && docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi

SERVE_ARGS=(
  --host "$HOST"
  --port "$PORT"
  --name "$MODEL_NAME"
  --context "$CONTEXT"
  --parallel "$PARALLEL"
  --kv-cache "$KV_DTYPE"
  --max-tokens "$MAX_TOKENS"
  --loop-guard
  --thinking-budget 8192
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
  --backend cuda
)
if [[ -n "${PROMPT_CACHE_GIB:-}" ]]; then SERVE_ARGS+=(--prompt-cache-gib "$PROMPT_CACHE_GIB"); fi
if [[ "$THINKING" == "1" ]]; then SERVE_ARGS+=(--thinking); else SERVE_ARGS+=(--no-thinking); fi
if [[ "$VISION" == "1" ]]; then SERVE_ARGS+=(--vision --vision-max-images "$VISION_MAX_IMAGES"); fi
if [[ "$DRAFTS" == "0" ]]; then SERVE_ARGS+=(--no-drafts); fi

USE_DFLASH=0
if [[ "${DFLASH:-1}" == "1" ]]; then
  USE_DFLASH=1
fi

DOCKER_CMD=(
  docker run -d
  --name "$CONTAINER_NAME"
  --gpus "device=${EFFECTIVE_GPU_ID}"
  --ipc=host
  --ulimit memlock=-1
  --restart unless-stopped
  -p "${HOST}:${PORT}:${PORT}"
  "${MOUNT_ARGS[@]}"
  -e "CUDA_DEVICE_ORDER=PCI_BUS_ID"
  -e "HF_HOME=/huggingface"
  -e "TENSORFOLD_MEMORY_RESERVE_GIB=$MEMORY_RESERVE_GIB"
  -e "TF_FLASHNEXT_KV_PAGES=$KV_PAGES"
  -e "TF_FLASHNEXT_KV_PAGES_ALL=$KV_PAGES_ALL"
  -e "TF_FLASHNEXT_CONFIDENCE=$MTP_CONFIDENCE"
  -e "TF_FLASHNEXT_DRAFTS=$MTP_DRAFTS"
  -e "TF_FLASHNEXT_DRAFTS_GREEDY=$MTP_DRAFTS_GREEDY"
  -e "TF_FLASHNEXT_GRAPH_TAIL=$GRAPH_TAIL"
  -e "TF_FLASHNEXT_DECODE_GRAPH=$DECODE_GRAPH"
  -e "TF_FLASHNEXT_WINDOW_GRAPH_PARITY=$WINDOW_GRAPH_PARITY"
  -e "TF_FLASHNEXT_GATHER_EARLY=$GATHER_EARLY"
  -e "TF_FLASHNEXT_PREFILL_MTP_LEAN=$PREFILL_MTP_LEAN"
  -e "TF_FLASHNEXT_GDN_CHAIN_TPR=$GDN_CHAIN_TPR"
  # The shared-lanes fallback can pass a 2312-byte table to a 2048-byte CUDA argument buffer.
  -e "TF_FLASHNEXT_GDN_LANES=0"
  -e "TF_FLASHNEXT_WARM_AHEAD=$WARM_AHEAD"
  -e "TF_FLASHNEXT_FUSED_SPLIT=$FUSED_SPLIT"
  -e "TF_FLASHNEXT_ATTN_LANES=$ATTN_LANES"
  -e "TF_FLASHNEXT_DENSE_FP8=$DENSE_FP8"
  -e "TF_FLASHNEXT_HC_FP8=$HC_FP8"
  -e "TF_FLASHNEXT_HEAD_FP8=$HEAD_FP8"
  -e "TF_FLASHNEXT_POOLED_FP8=${POOLED_FP8:-1}"
  -e "TF_FLASHNEXT_MOE_DECODE_FP8=${MOE_DECODE_FP8:-1}"
  -e "TF_QMMF_HALF_BN=$QMMF_HALF_BN"
  -e "TF_FLASHNEXT_CHUNK=$CHUNK"
  -e "TENSORFOLD_PREFILL_SHARE=$PREFILL_SHARE"
)

if [[ -n "${PREFILL_BUDGET:-}" ]]; then
  DOCKER_CMD+=(-e "TENSORFOLD_PREFILL_BUDGET=$PREFILL_BUDGET")
fi
if [[ "${TABLE_WARM:-0}" == "1" ]]; then
  DOCKER_CMD+=(-e "TF_FLASHNEXT_TABLE_WARM=1")
fi
if [[ -n "${EXTRA_EOS:-}" ]]; then
  DOCKER_CMD+=(-e "TF_EXTRA_EOS=$EXTRA_EOS")
fi

if [[ -n "${LOOP_PASSES:-}" ]]; then
  case "$LOOP_PASSES" in
    1|2|3) ;;
    *) die "Invalid LOOP_PASSES=$LOOP_PASSES (expected: 1, 2, or 3)" ;;
  esac
fi
if [[ "${LOOP_PASSES:-1}" != "1" ]] || [[ -n "${LOOP_DIR:-}" ]]; then
  if [[ -n "${LOOP_DIR:-}" ]]; then
    RESOLVED_LOOP_DIR="$LOOP_DIR"
    if [[ "$RESOLVED_LOOP_DIR" == "$HF_CACHE/"* ]]; then
      RESOLVED_LOOP_DIR="/huggingface/${RESOLVED_LOOP_DIR#$HF_CACHE/}"
    fi
  else
    RESOLVED_LOOP_DIR="/huggingface/loop_adapters/Looped-Qwen4-35B-A3B/mlx/default_t${LOOP_PASSES}"
  fi
  DOCKER_CMD+=(-e "TF_FLASHNEXT_LOOP_DIR=$RESOLVED_LOOP_DIR")
  if [[ -n "${LOOP_PASSES:-}" ]]; then
    DOCKER_CMD+=(-e "TF_FLASHNEXT_LOOP_PASSES=$LOOP_PASSES")
  fi
  if [[ -n "${LOOP_CD_OMEGA:-}" ]]; then
    DOCKER_CMD+=(-e "TF_FLASHNEXT_LOOP_CD_OMEGA=$LOOP_CD_OMEGA")
  fi
fi

if (( USE_DFLASH )); then
  HOST_DFLASH_DIR=""
  if [[ -n "${DFLASH_DIR:-}" ]]; then
    HOST_DFLASH_DIR="$DFLASH_DIR"
  else
    DFLASH_CACHE_DIR="$HF_CACHE/hub/models--${DFLASH_MODEL//\//--}"
    if [[ -d "$DFLASH_CACHE_DIR/snapshots" ]]; then
      HOST_DFLASH_DIR="$(find "$DFLASH_CACHE_DIR/snapshots" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    fi
    if [[ -z "$HOST_DFLASH_DIR" && -f "$HOME/models/hf/${DFLASH_MODEL##*/}/config.json" ]]; then
      HOST_DFLASH_DIR="$HOME/models/hf/${DFLASH_MODEL##*/}"
    fi
    if [[ -z "$HOST_DFLASH_DIR" ]] && (( ! DRY )); then
      log "DFlash2 drafter $DFLASH_MODEL not found locally; downloading..."
      if command -v hf >/dev/null 2>&1; then
        HF_HUB_DISABLE_XET=1 hf download "$DFLASH_MODEL" --max-workers 4
      elif command -v huggingface-cli >/dev/null 2>&1; then
        HF_HUB_DISABLE_XET=1 huggingface-cli download "$DFLASH_MODEL" --max-workers 4
      else
        die "DFlash2 drafter $DFLASH_MODEL not found and neither 'hf' nor 'huggingface-cli' is installed."
      fi
      if [[ -d "$DFLASH_CACHE_DIR/snapshots" ]]; then
        HOST_DFLASH_DIR="$(find "$DFLASH_CACHE_DIR/snapshots" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
      fi
    fi
  fi
  if (( ! DRY )); then
    [[ -n "$HOST_DFLASH_DIR" && -f "$HOST_DFLASH_DIR/config.json" ]] || die "DFlash2 drafter not found (${DFLASH_DIR:-$DFLASH_MODEL}). Run: hf download $DFLASH_MODEL"
  fi
  if [[ -n "$HOST_DFLASH_DIR" && "$HOST_DFLASH_DIR" == "$HOST_SNAP/"* ]]; then
    CONTAINER_DFLASH_PATH="${CONTAINER_SNAP}/${HOST_DFLASH_DIR#$HOST_SNAP/}"
  elif [[ -n "$HOST_DFLASH_DIR" && "$HOST_DFLASH_DIR" == "$HF_CACHE/"* ]]; then
    CONTAINER_DFLASH_PATH="/huggingface/${HOST_DFLASH_DIR#$HF_CACHE/}"
  elif [[ -n "$HOST_DFLASH_DIR" ]]; then
    DOCKER_CMD+=(-v "$HOST_DFLASH_DIR:/dflash2:ro")
    CONTAINER_DFLASH_PATH="/dflash2"
  else
    CONTAINER_DFLASH_PATH="/huggingface/hub/models--${DFLASH_MODEL//\//--}/snapshots/DRY_RUN_SNAPSHOT"
  fi
  DOCKER_CMD+=(-e "TF_FLASHNEXT_TAP=${DFLASH_TAP:-6}")
  DOCKER_CMD+=(-e "TF_DFLASH_GRAPH=${DFLASH_GRAPH:-1}")
  DOCKER_CMD+=(-e "TF_Q35_DFLASH_ABSORB_BATCH=${DFLASH_ABSORB_BATCH:-1}")
  SERVE_ARGS+=(--drafter "$CONTAINER_DFLASH_PATH")
fi

DOCKER_CMD+=(
  "$IMAGE"
  serve "$CONTAINER_SNAP" "${SERVE_ARGS[@]}" "${USER_ARGS[@]}"
)

if (( DRY )); then
  printf 'DRY_RUN: %q ' "${DOCKER_CMD[@]}"; echo
  exit 0
fi

log "Starting $CONTAINER_NAME ($MODEL_NAME, precision=$MODEL_PRECISION) on GPU $EFFECTIVE_GPU_ID at $HOST:$PORT ..."
"${DOCKER_CMD[@]}" >/dev/null

log "Waiting for $URL/v1/models (timeout ${WAIT_TIMEOUT}s)..."
deadline=$((SECONDS + WAIT_TIMEOUT))
until curl -sf --max-time 3 "$URL/v1/models" >/dev/null 2>&1; do
  if ! running; then
    docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
    die "$CONTAINER_NAME exited unexpectedly"
  fi
  if (( SECONDS >= deadline )); then
    docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
    die "Timed out waiting for $URL/v1/models"
  fi
  sleep 2
done

log "Ready! Model $(served_name) is serving at http://0.0.0.0:$PORT/v1"
