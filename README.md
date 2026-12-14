<h1 align="center">Qwen4-35B-A3B FP8 for RTX PRO 6000</h1>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br>
  <sub><b>Recipe v1.1</b> · 2026-12-06</sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <br><br>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <a href="#key-optimizations"><img src="https://img.shields.io/badge/CUDA-13.0_%7C_RTX_PRO_6000_(sm__120)-76B900.svg" alt="CUDA 13.0 RTX PRO 6000 sm_120" /></a>
  <a href="#performance"><img src="https://img.shields.io/badge/Context-1M_Default_(FP8_KV)-orange.svg" alt="Context 1M Default (FP8 KV)" /></a>
</p>

<p align="center">
  <img src=".github/banner.webp" alt="Qwen4-35B-A3B FP8 for RTX PRO 6000" width="100%" />
</p>

High-performance local serving, custom Blackwell CUDA kernels, DFlash2 speculative drafting, opt-in Looped recurrent depth, reproducible benchmarks, and quality verification for **`Qwen/Qwen4-35B-A3B-FP8`** (plus opt-in BF16 and `Blackfrost-AI/Cyber-Frost-35B-FP8`) on **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, x86_64)** using **TensorFold (`flashnext`)**.

---

## Highlights

- **DFlash2 Speculative Drafting (Default)**: Ships with `RadixArk/Qwen4-35B-A3B-Dflash2` enabled by default (`DFLASH=1`, `DFLASH_GRAPH=1`, `DFLASH_ABSORB_BATCH=1`) for faster decode and prefill (or `DFLASH=0` for built-in MTP). Auto-downloads if not cached and auto-detects bundled `dflash2/` drafters (e.g. `Cyber-Frost-35B-FP8/dflash2`).
- **1M Default Context, 16 Concurrent Streams & ~3.40M Total KV Tokens**: Defaults to `1,048,576` (1M) context with `PARALLEL=16` concurrent streams in FP8 KV (`14.82 KiB/token`) — **~3.40M total KV tokens** across **48.50 GiB** on a 96 GB RTX PRO 6000 (`1,048,576` contiguous tokens / `15.22 GiB` on stream 0 + `9,196 × 256`-token shared pages = `2,354,176` tokens / `33.28 GiB` across streams 1–15).
- **Custom Blackwell Kernels (`sm_120`)**: Fine-grained `1×64` `FP8G` quantization, pre-quantized W8A8 prompt GEMMs, `BM=128` MoE prefill, 2-CTA Cluster Split-K Hyper-Connections, single-kernel chunked WY Tensor-Core GDN prefill, and hardened 128K–1M QSA sparse attention.
- **Multimodal & Zero-VRAM Engram**: `--vision` enabled (up to 50 images) with pinned `libjpeg-turbo 3.1.4.1` & `libwebp 1.6.0` and SSD-backed Engram/PLE (`0 B` VRAM).
- **Opt-In Looped Recurrent Depth**: Built-in support for `Looped-Qwen4-35B-A3B` (`LOOP_PASSES=2|3`, `~23 MB` sidecar, zero duplicate base weights).
- **Multi-GPU Ready (`--tp 2`)**: Supports single-GPU (default `GPU_ID=1`) or `--tp 2` across `GPU_ID=1,0` with `CUDA_DEVICE_ORDER=PCI_BUS_ID`.

---

## Performance

Measured on **1× NVIDIA RTX PRO 6000 Blackwell Workstation (`sm_120`, 96 GB GDDR7)** via SparkDash — `Qwen4-35B-FP8`, 1M context, FP8 KV cache, `DFlash2` (`DFLASH=1`, `DFLASH_GRAPH=1`, `DFLASH_ABSORB_BATCH=1`), `temperature=0.7`, `top_k=20`, thinking on.

### Decode Throughput — Prose (`DFlash2`)

| Concurrency | Agg (/ Stream) | TTFT |
|---|---:|---:|
| **×1** | **210.3 tok/s** *(210.3/str)* | 21 ms |
| **×2** | **320.2 tok/s** *(161.9/str)* | 33 ms |
| **×4** | **471.1 tok/s** *(128.5/str)* | 54 ms |
| **×8** | **614.0 tok/s** *(93.9/str)* | 101 ms |
| **×16** | **892.1 tok/s** *(68.1/str)* | 195 ms |

### Prefill Throughput — 4K to 256K Context (`300W` vs. `600W`)

| Context | Prompt Tokens | 300W Prefill (TTFT) | 600W Prefill (TTFT) |
|---|---:|---:|---:|
| **4K** | ~4,146 | 20,667.8 tok/s *(227 ms)* | **36,261.0 tok/s** *(140 ms)* |
| **8K** | 8,241 | 18,091.4 tok/s *(482 ms)* | **30,652.8 tok/s** *(295 ms)* |
| **16K** | ~16,432 | 17,505.5 tok/s *(965 ms)* | **28,089.6 tok/s** *(611 ms)* |
| **32K** | ~32,816 | 17,038.1 tok/s *(1.95 s)* | **27,553.3 tok/s** *(1.22 s)* |
| **64K** | ~65,585 | 15,866.5 tok/s *(4.16 s)* | **26,606.7 tok/s** *(2.49 s)* |
| **128K** | 131,122 | 15,458.5 tok/s *(8.51 s)* | **24,563.8 tok/s** *(5.36 s)* |
| **256K** | ~262,194 | 14,603.0 tok/s *(17.98 s)* | **22,186.2 tok/s** *(11.84 s)* |

---

## Quality & Verification

| Verification Suite | Result | Details |
|---|---|---|
| [`scripts/bench.py`](scripts/bench.py) | **PASS** | `248.18 tok/s` prose, `280.94 tok/s` code, `20,412 tok/s` 4K prefill, `957.9 tok/s` 8-way agg, `RECALL_OK=True` |
| [`scripts/quality_check.py`](scripts/quality_check.py) | **6 / 7 PASS** | `math_1`, `logic_1`, `json_1`, `code_dijkstra`, `code_lru`, `cs_qa` pass (`math_2` hit 256-token `max_tokens` mid-derivation) |

---

## Key Optimizations

- **Load-Time Fine-Grained `FP8G` Quantization**: Quantizes dense projections (`linear_attn`, `self_attn`, `shared_expert`), `lm_head`, Hyper-Connections (`HC_FP8=1`), pooled layers (`POOLED_FP8=1`), and decode MoE (`MOE_DECODE_FP8=1`) to `1×64` E4M3 with FP32 scales.
- **Pre-Quantized W8A8 Prompt GEMMs & `BM=128/BK=64` MoE Prefill**: Quantizes activations once per layer into pre-permuted `FP8G` layout, uses W8A8 prompt tiles with fused SwiGLU, and `BM=128/BK=64` 3-stage MoE prefill kernels (`fn_fp8_prompt_{up,down_w}_q_128`).
- **2-CTA Cluster Split-K Hyper-Connections**: `fn_hcn_down{2,3,4}_fp8g_act_sk2` splits `K=8192 → 2×4096` with a 2-way DSMEM reduce-scatter epilogue, halving `H` bandwidth and inline norm/quant ALU.
- **Single-Kernel Chunked WY Tensor-Core GDN Prefill**: 2-warp register-resident `16×16` triangular block inverse + Tensor-Core MMAs (`flashnext_gdn_wy3.cuh`) and pure FP32 Dekker-FMA RoPE.
- **Attention & 128K–1M QSA Hardening**: Vectorized `uint4` FP8 KV attention, paged multi-lane attention (`ATTN_LANES=1`), Tensor-Core QSA indexer, 4-CTA/SM paged sparse prefill, and CTA-local SMEM compaction.
- **Router Cluster Split-K & Single-Pass MTP**: `tf_route_logits_sk64`, bit-exact 1-pass `fn_row_best_1pass`, coalesced `uint4` parallel-scan `fn_row_topk`, canonical CUDA graph keys (`WINDOW_GRAPH_PARITY=1`), and early host PLE gather (`GATHER_EARLY=1`).

---

## Quick Start

### Prerequisites
- NVIDIA RTX PRO 6000 Blackwell (`sm_120`, x86_64) with NVIDIA Container Toolkit (`docker --gpus ...`)
- CUDA 13.0+ driver
- Hugging Face CLI (`hf` or `huggingface-cli`) for automatic or manual weight downloads into `~/.cache/huggingface`

### 1. Clone & Patch `ashhart/TensorFold`

```bash
git clone https://github.com/ashhart/TensorFold.git TensorFold
cd TensorFold
git checkout "$(cat ../patches/TENSORFOLD_BASE_COMMIT)"
git apply ../patches/tensorfold-qwen4-35b-sm120.patch
cd ..
```

### 2. Build the Container Image (First Run)

```bash
./scripts/rebuild.sh    # Auto-builds tensorfold:builder (CUDA 13.0 + Zig 0.17.0) if missing, compiles sm_120, and packages tensorfold:source
```

If `docker.io` is unreachable (CN networks, no `registry-mirrors` in `daemon.json`), run this first so the `FROM` lines resolve locally:

```bash
./scripts/prepull-mirror.sh   # pulls the 3 base images via hub.bei-feng.top and retags to canonical names
```

If the mirror still stalls on the 11.4GB `devel` image (large-layer throttling), fabricate the same toolchain from the 562MB base image + NVIDIA pip wheels instead:

```bash
./scripts/fabdevel.sh   # base image + nvcc/CUDA-runtime/CCCL wheels + gcc -> canonical devel tag (idempotent)
```

### 3. Download Model Weights (Optional — `start.sh` auto-downloads if missing)

```bash
HF_HUB_DISABLE_XET=1 hf download Qwen/Qwen4-35B-A3B-FP8 --max-workers 4
HF_HUB_DISABLE_XET=1 hf download RadixArk/Qwen4-35B-A3B-Dflash2 --max-workers 4
```

### 4. Start, Stop & Query the Server

```bash
./start.sh                  # Start OpenAI-compatible server on GPU 1, http://0.0.0.0:8888/v1
./start.sh restart          # Restart with current scripts/config.sh or .env settings
GPU_ID=0 ./start.sh restart # Run on GPU 0 instead of GPU 1
./start.sh restart --tp 2   # Run TP2 across GPU 1,0
CYBER=1 ./start.sh restart  # Load Blackfrost-AI/Cyber-Frost-35B-FP8 instead (opt-in)
./stop.sh                   # Stop and remove container
```

Test the OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-FP8",
    "messages": [{"role": "user", "content": "Explain Blackwell cluster split-K in 3 bullets."}],
    "max_tokens": 256
  }'
```

### Benchmarks & Quality Verification

```bash
python3 scripts/bench.py              # Full decode, 4K/16K prefill, 4/8-way concurrency & MTP suite
python3 scripts/quality_check.py      # 7-task executable quality check
python3 scripts/hard_quality_eval.py  # 21-task hard math, code, logic, 8K needle & prose suite
```

---

## Configuration

All defaults live in [`scripts/config.sh`](scripts/config.sh) and can be overridden via environment variables or a local `.env` file (no rebuild required):

| Variable | Default | Description |
|---|---:|---|
| `GPU_ID` | `1` | Physical GPU index (`CUDA_DEVICE_ORDER=PCI_BUS_ID`); `--tp 2` auto-expands to `1,0` |
| `MODEL_PRECISION` | `fp8` | `fp8` (`Qwen/Qwen4-35B-A3B-FP8`) or `bf16` (`Qwen/Qwen4-35B-A3B`) |
| `CYBER` | `0` | Opt-in: set `CYBER=1` to load [`Blackfrost-AI/Cyber-Frost-35B-FP8`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-FP8) with [`Blackfrost-AI/Cyber-Frost-35B-DFlash2`](https://huggingface.co/Blackfrost-AI/Cyber-Frost-35B-DFlash2) |
| `PORT` / `HOST` | `8888` / `0.0.0.0` | Server bind address and port |
| `CONTEXT` | `1048576` | Default 1M context window (`1048576`) |
| `KV_DTYPE` | `fp8` | KV cache precision (`fp8` or `bf16`) |
| `PARALLEL` | `16` | Max concurrent request streams (~3.40M total KV tokens on 96 GB RTX PRO 6000) |
| `KV_PAGES` / `KV_PAGES_ALL` | `256` / `0` | Page size (tokens) and contiguous lane-0 + paged lanes 1–15 pool |
| `PROMPT_CACHE_GIB` | `0` | Prompt cache budget in GiB (`0` = disabled to maximize shared KV pages) |
| `MEMORY_RESERVE_GIB` | `2` | GPU memory headroom reserve (GiB) |
| `DENSE_FP8` / `HEAD_FP8` | `1` / `1` | Load-time `1×64` `FP8G` quantization for dense projections and `lm_head` |
| `HC_FP8` / `POOLED_FP8` / `MOE_DECODE_FP8` | `1` / `1` / `1` | `FP8G` Hyper-Connections, pooled projections, and decode MoE |
| `CHUNK` | `4352` | Prefill chunk size (tokens) |
| `MTP_CONFIDENCE` / `MTP_DRAFTS` / `MTP_DRAFTS_GREEDY` | `-0.35` / `6` / `8` | Multi-token prediction speculative decoding parameters |
| `VISION` / `VISION_MAX_IMAGES` | `1` / `50` | Enable multimodal vision support |
| `LOOP_PASSES` / `LOOP_CD_OMEGA` | unset | Opt-in Looped recurrent depth (`2` or `3` passes; optional LoopCD-Hidden) |
| `DFLASH` / `DFLASH_MODEL` / `DFLASH_TAP` | `1` / `RadixArk/Qwen4-35B-A3B-Dflash2` / `6` | DFlash2 speculative drafter (set `DFLASH=0` for built-in MTP) |
| `EXTRA_EOS` | unset | Extra stop token strings passed via `TF_EXTRA_EOS` |

---

## DFlash2 Speculative Drafter (Default)

Support for **`RadixArk/Qwen4-35B-A3B-Dflash2`** (`~0.75 GiB`, block-8 causal speculative drafter) is built into TensorFold (`flashnext`) and enabled by default (`DFLASH=1`). When `CYBER=1`, `start.sh` automatically downloads (if not cached) and uses **`Blackfrost-AI/Cyber-Frost-35B-DFlash2`**.

```bash
./start.sh restart             # Default: DFlash2 drafter (1M ctx, 16 streams)
DFLASH=0 ./start.sh restart    # Switch to built-in MTP drafter
```

---

## Looped Recurrent Depth (Opt-In)

Built-in support for **`sliderforthewin/Looped-Qwen4-35B-A3B`** (`~23 MB` BF16 sidecar, zero duplicate base weights). Disabled by default (`T=1`, standard 40-layer execution).

1. **Download sidecar adapters**:
   ```bash
   mkdir -p ~/.cache/huggingface/loop_adapters/Looped-Qwen4-35B-A3B/mlx/{default_t2,default_t3}
   for t in 2 3; do
     curl -fsSL "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/main/mlx/default_t${t}/loop_adapter_mlx.json" \
       -o ~/.cache/huggingface/loop_adapters/Looped-Qwen4-35B-A3B/mlx/default_t${t}/loop_adapter_mlx.json
     curl -fsSL "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/main/mlx/default_t${t}/loop_adapter_mlx.safetensors" \
       -o ~/.cache/huggingface/loop_adapters/Looped-Qwen4-35B-A3B/mlx/default_t${t}/loop_adapter_mlx.safetensors
   done
   ```

2. **Launch with `LOOP_PASSES=2` or `3`** (no rebuild needed):
   ```bash
   LOOP_PASSES=3 ./start.sh restart                      # T=3 (72 effective layers)
   LOOP_PASSES=2 ./start.sh restart                      # T=2 (56 effective layers)
   LOOP_PASSES=3 LOOP_CD_OMEGA=0.15 ./start.sh restart   # T=3 + LoopCD-Hidden
   ./start.sh restart                                    # Return to stock T=1
   ```

---

## Repository Structure

```text
.
├── start.sh                   # Launch / restart containerized TensorFold server
├── stop.sh                    # Stop and remove running container
├── Dockerfile.source          # CUDA 13.0.2 runtime image with libjpeg-turbo 3.1.4.1 & libwebp 1.6.0
├── LICENSE                    # Apache License 2.0
├── patches/
│   ├── TENSORFOLD_BASE_COMMIT         # Base TensorFold commit hash
│   └── tensorfold-qwen4-35b-sm120.patch  # Full Zig + CUDA patchset
└── scripts/
    ├── config.sh              # Default runtime flags & environment overrides
    ├── rebuild.sh             # sm_120 Zig ReleaseFast build & Docker packaging
    ├── prepull-mirror.sh      # pre-pull base images via registry mirror & retag
    ├── fabdevel.sh            # fabricate CUDA devel image from base + pip wheels
    ├── bench.py               # Decode, 4K/16K prefill, 4/8-way concurrency & MTP benchmark
    ├── quality_check.py       # 7-task executable quality check
    ├── hard_quality_eval.py   # 21-task hard math/code/logic/8K-needle/prose eval
    └── memavail.sh            # Host memory availability helper
```

---

## Credits & Acknowledgments

- **[TensorFold](https://github.com/ashhart/TensorFold)** by **Ash Hart** ([@tensorfold_dev](https://x.com/tensorfold_dev)) — the Zig + CUDA/Metal inference engine (`flashnext`) that this work builds on.
- **[Qwen Team](https://huggingface.co/Qwen)** — for `Qwen/Qwen4-35B-A3B` and `Qwen/Qwen4-35B-A3B-FP8`.
- **[Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)** by **Jason Titus** (`sliderforthewin`) — for the Open-Channel v4 pure-recurrence looped-depth adapter (MIT).
- **[keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark)** by **drowzeys** (Apache-2.0) & **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** by **RadixArk** — for the TensorFold DFlash2 FlashNext adaptation patches and DFlash2 drafter weights.
- **MiaAI-Lab** — Blackwell (`sm_120` / `sm_121`) CUDA kernel optimizations, serving recipes, benchmarks, and quality verification suite.
- **Upstream Inference Community** — kernel design inspiration from [vLLM](https://github.com/vllm-project/vllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and [ExLlamaV3](https://github.com/turboderp-org/exllamav3), as well as the third-party components listed in `TensorFold/LICENSES/`.

---

## License

This repository and its scripts, benchmarks, and TensorFold modifications are licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details. Third-party components in `TensorFold/LICENSES/` and upstream model weights (`Qwen/Qwen4-35B-A3B-FP8`) remain subject to their respective licenses.
