# Mistral 5 / NemoChonk on `gfx1030` — Architecture, Validation & Tuning Report

This document covers full multimodal support (language + Pixtral vision), native 3-token MTP speculative decoding, Tekken v15 reasoning & tool-calling, direct OCP MXFP4 weight preservation (`0` re-quantized weights), and verified `gfx1030` (4× Radeon PRO V620, 128 GiB VRAM, 180W power cap, `p2p: "off"`) benchmarks for:

- **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** (`58.80 GiB` `.rad` with native MTP + 30-layer BF16 Pixtral vision, 100% VRAM-resident on 4× V620)
- **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** (`240.54 GiB` `.rad` with native MTP + 30-layer BF16 Pixtral vision, `expert_tiered` VRAM + pinned host RAM with `vision-tower-placement: ram`, LFU heat engine & prefill stager on 4× V620 + 256 GiB RAM)

---

## 1. Architecture & Kernel Summary

### Model Components (`arch/nemochonk/nemochonk.cpp`)
1. **Tekken v15 Tokenizer** (`262,144` vocab, `1,000` reserved special slots):
   - Full byte-fallback + regex pre-tokenizer + special-token control/non-control handling (`1,103/1,103` unit checks, `0/185` diffs vs `tiktoken`).
   - Official `InstructTokenizerV15` reasoning (`[THINK]` / `[/THINK]`) and tool-calling (`[AVAILABLE_TOOLS]`, `[TOOL_CALLS]NAME[ARGS]{...}`, `[TOOL_RESULTS]...[/TOOL_RESULTS]`) declared via `nemochonk::chat_format()` (`RAD_CHAT_ARGS_OBJECT`, `reasoning_breaks = { "[TOOL_CALLS]" }`) and [nemochonk-v15.jinja](nemochonk-v15.jinja).
2. **Wide Residual (`S = 3` FP32 streams)**:
   - Register-cached single-pass `wide_res_read_rmsnorm` (`n <= 6144`) and LDS-cached `wide_res_write`.
3. **Gated DeltaProduct (GDP) Recurrent Layers**:
   - Uses Radiance's rolling `ple_conv` (`width = 4`) + specialized vectorized BF16 `dk = 128` `gdp_recurrence_split_bf16_dk128_kernel` (`float4` state I/O, `uint2` contiguous `q`/`k` loads, zero inner-loop dtype branches).
   - Full speculative verify rollback via `state_form = "anchor"` (committed state at column `0`, per-token Householder replay factor scratch at column `width/2`, matching `KVManager`'s `state_copies = 2` `[A,A,A,B,B,B]` layout) + optional 13th operand `num_accepted` (`libref`, `libavx`, `libgfx1030`).
4. **NoPE Sparse Multi-Query Attention (DSA + Lightning Indexer)**:
   - `quant_fp8_pow2`, `dsa_index_store`, LDS FP8 LUT `dsa_token_score`, 4-pass wave32 radix `dsa_token_select`, and 4-head LDS-shared + Split-KV `sparse_mqa_attn` (`kv_fp8_ok = 1`, `kv-cache-dtype: fp8`).
5. **Shortcut Latent OCP MXFP4 MoE (`512` routed experts, `top-10` + `1` shared expert)**:
   - Direct native OCP MXFP4 repacking (`0` re-quantized weights) with `--expert-split` (`rad_expert_split`) for asymmetric PCIe links (e.g. `"142,86,142,142"` when rank 1 trains at Gen3 x8) and `rad_route_report` wired to Radiance's LFU heat engine on both trunk and MTP MoE layers.
   - **`libgfx1030/r2d_moe_mxfp4.hip`**:
     - **Decode / MTP verify (`T <= 4 * experts`)**: 4-lane sub-grouped bit-exact FP16 `v_dot2_f32_f16` (`mx_moe_decode_kernel<COLS_W>`, `COLS_W = 2` for `N < 2048`, `COLS_W = 4` for `N >= 2048`), processing 8 E8M0 blocks (256 K-elements) in parallel per wave32 with zero weight shuffles, coalesced 128B W / 256B A loads, 2 xor-shuffles per 32-K group, and register double-buffering.
     - **Prefill / Large batch (`T > 4 * experts`)**: 32×64 LDS-tiled `v_dot2_f32_f16` (`mx_moe_prefill_fdot2_kernel`, `8.4 KiB` LDS, `kb += 128`) with 100% coalesced 64B cache-line `uint4` weight loads and 32B `uint2` activation loads, reaching `~27 TFLOP/s` on 180W `gfx1030`.
6. **Native Sequential MTP Speculative Drafter (`MtpHead`)**:
   - Supports both Nano (`mtp.shortcut_moe = true`) and Flash (`mtp.shortcut_moe = false`), sharing the trunk output embedding and running serial draft passes with adaptive/fixed depth and hybrid prompt lookup.
7. **Pixtral Multimodal Vision Encoder (`arch/nemochonk/pixtral.h`, `core/mm/processor.cpp`, `tools/rad_add_vision.cpp`)**:
   - Full 30-layer BF16 Pixtral ViT (`width=2048`, `heads=16`, `head_dim=128`, `ff=6144`, `patch=14`, `max_image_size=1540`, `spatial_merge_size=2`) + `pre_mm_projector_norm` + `PatchMerger` (`pixtral_merge`) + 2-layer `gelu_tanh` vision-language adapter (`3.11 GiB` Nano / `3.16 GiB` Flash).
   - Native Mistral `wq`/`wk` complex RoPE pairs permuted to half-split layout at conversion/load via `RAD_MAP_ROWS` so Radiance's `pixtral_rope` and tiled `attn_dense_h128_bf16` FlashAttention execute directly (`10.1×` faster than un-tiled `embed_attn` on `1400×1400` images).
   - TP4 media injection (`cast` -> `all_reduce_exact` -> `scatter_rows` into `x_emb` before `wide_res_init`), graceful fallback for text-only `.rad` containers, and `rad-convert --add-vision` fast attachment onto existing `.rad` trunks.

---

## 2. Verification Results (`fogbox`, 4× Radeon PRO V620 `gfx1030`)

- **Host CTest Suite**: `216/216` PASS (`nemochonk_test` including GDP rollback, MTP, and Pixtral vision + RoPE row-permutation verification; `avx_check`: `365/365` PASS; `shipped_plugins_test`: Tekken v15 `chat_format` PASS; `convert_test` & `gpu_kernel_audit`: PASS).
- **GPU Kernel Self-Tests**:
  - `r2d_selftest libgfx1030.so --case moe_gemm_mxfp4a8`: **100% PASS** (M up to 4096, `parts=1/2`, `pooled=0/1`, exceptional E8M0 `0`/`255`, holes, red zones).
  - `rad-kbench` on Nano + MTP `.rad`: **160/160 PASS**, `0` failed, `0` OOB, worst `rel_l2 = 1.137e-4`; vectorized `gdp_recurrence`: **80/80 PASS**, worst `rel_l2 = 7.930e-5`.
  - `rad-kbench` on Flash + MTP `.rad`: **60/60 PASS** (worst `rel_l2 = 7.285e-5`) + **20/20 `moe_gemm_q` PASS** (`worst rel_l2 = 0.000e+00`, bit-exact).
- **GPU Hardware Health**: `sudo -n fn-fault` = `clean`, Radiance `VmSwap = 0 kB` across all runs.

---

## 3. Verified Live Benchmarks (`fogbox`, 4× V620 180W, `p2p: "off"`, `:8097`)

### 3.1 `NemoChonk-Nano-95B-A7B-Preview` (`58.80 GiB` `.rad`, 100% VRAM-resident)

| Benchmark | Pre-MTP Baseline | Tuned (`26976ff2`, `depth=3 adaptive`, `wht6`, `4096` batch) | Gain |
|---|---|---|---|
| Short decode (Math `123456*789012`, exact `97408265472`) | ~50 tok/s | **`125.8 tok/s`** (`ttft = 80 ms`) | **2.5×** |
| Tool calling Turn 1 / Turn 2 (`get_weather` Tokyo) | unsupported (400) | **`107.6` / `129.7 tok/s`** (`ok=True`, exact JSON) | enabled |
| Short decode (C++20 LRU code) | ~50 tok/s | **`114.9 tok/s`** (`ttft = 80 ms`) | **2.3×** |
| 4K cold needle (`RUBY-6402`, 3,776 tok) | ~1,450 tok/s pref | **`1,899 tok/s` pref**, **`111.7 tok/s` dec** (`ok=True`) | **+31% pref** |
| 5K warm prefix cache (`5,408/5,419` hit) | — | **`0.44 s` total** (vs `3.33 s` cold) | **7.6×** |
| 16K cold needle (`EMERALD-8812`, 12,637 tok) | 1,458 tok/s pref | **`1,787 tok/s` pref**, **`114.0 tok/s` dec** (`ok=True`) | **+23% pref** |
| 64K cold needle (`SAPPHIRE-3141`, 57,428 tok) | — | **`1,380 tok/s` pref**, **`95.5 tok/s` dec** (`ok=True`) | verified |
| 128K cold needle (`OBSIDIAN-4209`, 134,327 tok) | — | **`136.95 s`** (`~981 tok/s`, `ok=True`) | verified |
| 4-stream concurrent decode (`4 × 200` tok) | 83 tok/s agg | **`214.8 tok/s` agg** (`56.6–63.2 tok/s/stream`) | **2.6×** |
| 8-stream concurrent decode (`8 × 200` tok) | — | **`284.9 tok/s` agg** (`37.6–41.7 tok/s/stream`) | verified |
| Determinism (`temp=0`) & French/Japanese UTF-8 | — | **exact match** & clean UTF-8 | verified |
| Vision (`448×448` shapes/count, `560×196` OCR, 2-image) | — | **`1.19–2.25 s` E2E** (exact spatial RoPE, `RADIANCE-4096` verbatim OCR, 2-image) | verified |
| Vision high-res (`1400×1400`, 10K patches / 2.5K tok) | `80.90 s` (`embed_attn`) | **`8.02 s` E2E** (`attn_dense_h128_bf16`, `VmSwap = 0`) | **10.1×** |

### 3.2 `NemoChonk-Flash-422B-A24B-Preview` (`240.54 GiB` `.rad`, `expert_tiered` + LFU heat engine)

| Benchmark | Pre-MTP / Pre-Heat Baseline (`128×4`) | Tuned (`142,86,142,142`, `depth=5 adaptive`, `4096` batch/ckpt, `RADIANCE_PREFILL_RING_SCALE=1.5`, warm `expert-profile`) | Gain |
|---|---|---|---|
| Cold-boot warmup (token 1) | 3.07 tok/s | **`15.4 tok/s`** (pre-warmed via `expert-profile`) | **5.0×** |
| Tool calling Turn 1 / Turn 2 (`get_weather` Tokyo) | unsupported (400) | **`15.9` / `20.8 tok/s`** (`ok=True`, exact JSON) | enabled |
| Short decode (Math `123456*789012`, exact `97408265472`) | 3.07 tok/s | **`24.1–25.3 tok/s`** | **8.0×** |
| Short decode (C++20 LRU code) | 3.07 tok/s | **`18.7 tok/s`** | **6.1×** |
| 4K cold needle (`RUBY-6402`, 3,776 tok) | ~140 tok/s pref | **`572 tok/s` pref** (`6.28 s` TTFT), **`13.9 tok/s` dec** (`ok=True`) | **4.1× pref** |
| 5K warm prefix cache (`5,408/5,419` hit) | — | **`3.37 s` total** (vs `15.44 s` cold) | **4.6×** |
| 12K cold needle (`JADE-9047`, 12,351 tok) | ~138 tok/s pref | **`471 tok/s` pref** (`25.4 s`), **`22.0 tok/s` dec** (`ok=True`) | **3.4× pref** |
| 16K cold needle (`EMERALD-8812`, 12,637 tok) | 137.9 tok/s pref | **`462 tok/s` pref** (`26.9 s`), **`22.7 tok/s` dec** (`ok=True`) | **3.4× pref, 7.4× dec** |
| 64K cold needle (`SAPPHIRE-3141`, 57,428 tok) | — | **`444 tok/s` pref** (`128.9 s`), **`16.7 tok/s` dec** (`ok=True`) | verified |
| 4-stream concurrent decode (`4 × 200` tok) | 6.1 tok/s agg | **`19.3 tok/s` agg** (`5.2–5.4/stream`, `ttft = 2.92 s`) | **3.2× agg** |
| Prefill ring overflows across `1.01 TiB` staged | 750+ units | **`0` units** (`fn-fault = clean`, `VmSwap = 0`) | eliminated |

---

## 4. Conversion & Serving Commands

### Convert HF Safetensors to Direct OCP MXFP4 `.rad` (Full Multimodal + Native MTP)

```bash
rad-convert \
  --max-tok 4096 \
  --max-ctx 262144 \
  /path/to/NemoChonk-Nano-95B-A7B-Preview \
  -o /path/to/nemochonk-nano-95b-mxfp4.rad
```

Or attach the BF16 Pixtral vision tower onto an existing text-only `.rad` without re-converting the trunk:

```bash
rad-convert \
  --add-vision /path/to/nemochonk-nano-95b-mxfp4-text.rad \
  /path/to/NemoChonk-Nano-95B-A7B-Preview \
  -o /path/to/nemochonk-nano-95b-mxfp4.rad
```

### Tuned Production Configs (4× Radeon PRO V620 `gfx1030`)

#### Nano-95B (`nemochonk-nano-tp4.yaml`)
```yaml
models:
  nemochonk-nano:
    model: /models/nemochonk-nano-95b-mxfp4.rad
    override-chat-template: /models/nemochonk-v15.jinja
    tp: 4
    p2p: "off"
    tp-wire: wht6
    tp-wire-min-kb: 1024
    embedding-placement: vram
    num-speculative-tokens: 3
    draft-window: adaptive
    draft-hybrid: "on"
    max-model-len: 262144
    max-num-seqs: 8
    max-num-batched-tokens: 4096
    checkpoint-interval: 4096
    prefix-cache-mib: 4096
    kv-cache-dtype: fp8
```

#### Flash-422B (`nemochonk-flash-tp4.yaml`, launch with `-e RADIANCE_PREFILL_RING_SCALE=1.5`)
```yaml
memory:
  gpu-headroom-mib: 96
  queue-reserve: 4
  host-mib: 215040
models:
  nemochonk-flash:
    model: /models/nemochonk-flash-422b-mxfp4.rad
    override-chat-template: /models/nemochonk-v15.jinja
    tp: 4
    p2p: "off"
    tp-wire: wht6
    tp-wire-min-kb: 1024
    expert-split: "142,86,142,142"
    placement: expert_tiered
    embedding-placement: ram
    vision-tower-placement: ram
    host-pool-mib: 159744
    copyless-residents: false
    weights-disk-tier: false
    num-speculative-tokens: 5
    draft-window: adaptive
    draft-hybrid: "on"
    draft-expert-placement: auto
    expert-profile: /models/expert-stats.json
    max-model-len: 131072
    max-num-seqs: 8
    max-num-batched-tokens: 4096
    checkpoint-interval: 4096
    prefix-cache-mib: 4096
    kv-cache-dtype: fp8
```
