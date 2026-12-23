# `libr2d` — AMD RDNA2 (`gfx103x`) Kernel Library

`libr2d` provides Radiance's full production HIP kernel vocabulary for AMD RDNA2 GPUs (`gfx1030`–`gfx1036`, `gfx10-3-generic`), validated on **4x AMD Radeon Pro V620** (`gfx1030`, 32 GiB VRAM, wave32, 36 WGPs / 72 CUs per GPU).

It preserves full schema, row, constraint, tunable, and stored weight layout parity with `libr4d`/`libhalo`, including all ops required by **Flash-Next IQR-V4** (`arch/qwen4exp_fp8`: `kTrellisMad` 4-bit/5-bit trellis linears and MoE, `w4nl64a8i8h` MoE down, `bf16` protected experts, `i8a8h` trunk/shared GEMMs, `hc_read`/`hc_write` with E4M3 mix matrices, `gdn_*`, `qsa_*`, `attn_paged_h256_gqa6_bs4` at TP4 and `h256_gqa12` at TP1–TP3, `mtp_enter`, `logits_gemm_i8`, `row_topk`, and 2/3/4/8-rank P2P + host-mailbox collectives).

## Key RDNA2 (`gfx103x`) Architectural Adaptations

1. **Wave32 16x16x16 Matrix Emulation (`r2d_wmma.h`, `r2d_common.h`)**
   - RDNA2 lacks WMMA (`v_wmma_*`), `v_dot4_i32_iu8` (`sudot4`), `v_dot2_f32_bf16`, and hardware FP8 convert instructions.
   - `r2d_wmma_iu8<ASIGN, BSIGN>`, `r2d_wmma_f16`, and `r2d_wmma_bf16` implement `libhalo`'s wave32 replicated-half 16x16x16 fragment algebra in registers (0 LDS; the placed A holds 2 VGPRs, this k step's and the next, at most 3 for bf16's split halves) placing A once per k, one k step ahead, with `v_mov_b32_dpp quad_perm:[1,1,3,3] row_mask:0x2` + `v_permlane16_b32`, then `v_dot4c_i32_i8_dpp`, `v_dot2c_f32_f16_dpp`, and `v_fmac_f32_dpp` with `dpp8:[e,e,e,e,e,e,e,e]` (full rate; the earlier `row_shl:1` + `row_share:2e` form issued at half rate and is bit-identical with all 32 lanes active), plus `v_dot4_u32_u8` / XOR+128 correction for mixed-sign operands.
2. **Software E4M3 & Dot Primitives (`r2d_fp8_wmma.h`, `r2d_common.h`)**
   - Unconditional software E4M3 encode/decode (`__has_builtin` guards removed for `gfx1030`), `r2d_fdot2_f32_bf16` via BF16 upper-half extraction + FMA, and 1-instruction `r2d_sdot4` for masked 7-bit IQR-V4 hashes (`& 0x3F3F3F3Fu`, `0x7E7E7E7E`).
3. **Multi-GPU Collectives on `gfx1030` (`r2d_ar_oneshot_2rank_exact.hip`, `r2d_ar_wide.h`)**
   - Peer-accessible scratch and flag rings allocate via `hipDeviceMallocUncached` (required on Navi 21 so inter-GPU flag polling does not observe stale cache lines, unlike `hipDeviceMallocFinegrained`).
   - Store drain waits use `asm volatile("s_waitcnt_vscnt null, 0" ::: "memory")` (on RDNA2 `vmcnt` only tracks loads while vector stores track `vscnt`).
   - Supports both direct PCIe P2P (`device.p2p == 1`) and pinned coherent host-memory mailbox (`device.p2p == 0` / `--p2p off`).
4. **Device Selection**
   - `rad_plugin_open()` scans `/sys/class/kfd/kfd/topology/nodes/*/properties` for `gfx_target_version` in `100300..100399`, returning `RAD_E_UNSUPPORTED` on machines without RDNA2 hardware.
5. **Rotated Low-Bit KV Cache (`i4r` / `i6r`, `r2d_kv_i4r.h`, `r2d_attn_paged_gqa8.hip`)**
   - Implements Radiance's signed Walsh-Hadamard rotated 4-bit (`i4r`, `260 B/row`) and 6-bit (`i6r`, `388 B/row`) KV cache formats (`abi/rad_kv_i4r.h`) across plain & streamed stores, fused `qk_norm_rope_gate_kv_store` prologues, and paged attention (`prefill`, `decode`, `decode_gq`, `decode_ghq`, QSA union) at `head_dim = 256, block_size = 4, GQA ∈ {4, 6, 8, 12}` (covering Qwen3.8-Flash-Next and Qwen4-35B-A3B at TP1/2/4).
   - Zero-LDS in-register wave32 FWHT (`rot_wave`/`unrot_wave`, `rot256_half16`/`unrot256_half16`) on `Q` load and `O` store, 16-candidate MSE-optimal scale search byte-identical to `rad_kvr_put`, and branchless SWAR 6-bit→int8 sign extension.
   - Default QK path keeps exact `fdot2` (`R2D_KVR_INT_QK=0`; optional `v_dot8_i32_i4`/`v_dot4c_i32_i8` path retained behind `#ifndef R2D_KVR_INT_QK` after A/B evaluation showed 8-bit Q quantization pushing QSA union `rel_l2` to `5.05–5.47e-3` above the `5e-3` oracle threshold, while 12/15-bit integer Q was slower than `fdot2`). Unioning `s_tpar[8]` into `sK` reduced decode LDS from `32,800 B -> 32,768 B` (restoring 2 WGs/WGP and eliminating `gqa4_bs4` occupancy warnings).

## `.AMDGPU.csdata` Resource & Spill Audit (`gfx1030`)

Inspected via `/opt/rocm/llvm/bin/clang-offload-bundler` + `llvm-readelf --notes` across all 136 compiled `.hip.o` objects (134 translation units with device code; 3,787 ELF kernels total; `100%` `wavefront_size = 32`; 3,317 zero-scratch kernels, 470 kernels with `private_segment_fixed_size > 0`).

Targeted RDNA2 spill fixes applied after the initial audit:
- `r2d_qsa_score_bf16.hip` (`qsa_score_mx_kernel`): staged `[HEADS][16][128]` queries through padded LDS (`+8` bf16 bank-conflict padding) instead of holding `qf[4][8]` across 256 VGPRs, reducing scratch from `1312 B -> 288 B` (`HEADS = 4`, `17,408 B` LDS) and `660..996 B -> 0 B` (`HEADS = 1..3`), cutting `ctx=4096, M=64` matrix latency from `33.24 us -> 31.44 us` (`31.38 us` scattered/ordered).
- `r2d_gemm_bf16_nt_m64.hip`: parameterized `__launch_bounds__(NT)` for `NT = 256` (`<= 256` threads/block) vs `NT = 1024`, lifting RDNA2's 8-wave/SIMD 128-VGPR ceiling and eliminating `340..468 B -> 0 B` scratch spill on all `<MT=1..4, NT=256>` kernels.

### Flash-Next Hot Translation Units

| Translation Unit | Kernels | Spilling Kernels | Max Scratch (B) | Max VGPR | Max SGPR | Max LDS (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `r2d_gemm_iqr.hip` | 320 | 0 | 0 | 250 | 54 | 51200 |
| `r2d_moe_iqr.hip` | 48 | 0 | 0 | 245 | 68 | 9232 |
| `r2d_moe_gemm_bf16.hip` | 6 | 0 | 0 | 143 | 54 | 23168 |
| `r2d_moe_gemm_q.hip` | 60 | 4 | 312 | 256 | 107 | 54784 |
| `r2d_moe.hip` / `r2d_moe_gemv.hip` | 15 | 0 | 0 | 117 | 80 | 16896 |
| `r2d_gemm_fp8a8.hip` | 101 | 2 | 196 | 256 | 53 | 37376 |
| `r2d_gemm_bf16_nt_m16.hip` | 134 | 64 | 796 | 128 | 48 | 2048 |
| `r2d_gemm_bf16_nt_m64.hip` (`NT=256` / `NT=1024`) | 16 | 6 | 0 / 468 | 196 / 128 | 34 | 0 |
| `r2d_attn_paged_h256_gqa6_bs4.hip` | 36 | 5 | 512 | 250 | 70 | 54016 |
| `r2d_attn_paged_h256_gqa12.hip` | 38 | 5 | 512 | 250 | 70 | 54016 |
| `r2d_gdn_chunk_scan.hip` | 8 | 8 | 48 | 256 | 78 | 64512 |
| `r2d_gdn_conv_w4_h128_bf16.hip` | 12 | 0 | 0 | 94 | 56 | 0 |
| `r2d_gdn_kkt_solve.hip` | 6 | 0 | 0 | 184 | 29 | 12288 |
| `r2d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip` | 120 | 0 | 0 | 248 | 95 | 13604 |
| `r2d_qsa_score_bf16.hip` | 72 | 6 | 300 | 256 | 50 | 17408 |
| `r2d_qsa_select_bf16.hip` | 10 | 0 | 0 | 32 | 64 | 17496 |
| `r2d_qsa_block_key_bf16.hip` | 2 | 0 | 0 | 20 | 47 | 1056 |
| `r2d_hc_read.hip` | 23 | 0 | 0 | 250 | 91 | 55296 |
| `r2d_ar_oneshot_2rank_exact.hip` | 7 | 0 | 0 | 49 | 73 | 4396 |
| `r2d_ar_twoshot_Nrank_ti8.hip` | 4 | 0 | 0 | 61 | 84 | 8 |
| `r2d_ar_twoshot_Nrank_exact.hip` | 62 | 12 | 28 | 112 | 107 | 40968 |
| `r2d_ar_ln_had_quant_i8.hip` | 48 | 24 | 304 | 123 | 62 | 268 |
| `r2d_qk_norm_rope_gate.hip` | 56 | 0 | 0 | 24 | 50 | 96 |
| `r2d_mtp_enter.hip` | 18 | 0 | 0 | 207 | 38 | 36864 |

## V620 (`gfx1030`) Single-GPU Microbenchmarks (`r2d_selftest`)

| Benchmark Command | Key Observed Metric | Latency / Throughput |
| --- | --- | --- |
| `--perfmoeiqr 64` | `gate_up` `768:512 x 2560` (`B=3/4/5`) | `987.8 / 652.5 / 753.4 us` |
| `--perfmoeiqr 64` | `down` `2560 x 384:256` (`B=3/4/5`) | `506.8 / 529.0 / 542.7 us` |
| `--perfmoe 64 10` | `gate_up form 1` / `w5 form 1` | `1422.4 us` (`294.9 GB/s`) / `1533.3 us` (`341.9 GB/s`) |
| `--perfmoe 64 10` | `down form 2` / `w5 form 2` | `768.6 us` (`272.8 GB/s`) / `834.6 us` (`314.1 GB/s`) |
| `--perfi8 64` | `ssm_out/attn_output` (`2560x6144`) | `452.4 us` (`35.3 GB/s`) |
| `--perfi8 64` | `ffn_gate_up_shexp` (`1280x2560`) | `97.6 us` (`34.1 GB/s`) |
| `--perfi8 64` | `ffn_down_shexp` (`2560x640`) | `41.6 us` (`40.0 GB/s`) |
| `--perfi8 64` | `attn_k/attn_v` (`512x2560`) | `58.0 us` (`22.9 GB/s`) |
| `--perfi8 64` | `ple_key` (`10240x2560`) / `ple_value` (`2560x2560`) | `356.0 us` (`74.8 GB/s`) / `183.4 us` (`36.3 GB/s`) |
| `--perfhc 64` | `hc_read_e4m3` decode tiles / wide kernels | `189.4 us` / `189.2 us` (`4.5 TFLOP/s`) |
| `--perfgdn 8 4 1` | `gdn_conv_recurrent_update` (48 heads) | `125.1 us` (`402 GB/s`, `50.3 MB` R+W) |
| `--perfqsa 4096 64` | `qsa_score_bf16` scalar / matrix / `qsa_select_i32` | `22.79 us` (`11.5 GB/s`) / `31.44 us` (`8.3 GB/s`) / `11.54 us` (`45.4 GB/s`) |
| `--perfqsaattn 64` | QSA prefill union vs per-row (`64` rows) | `831.8 us` vs `925.6 us` |
| `--perfrgs 4` | `router_gemm_topk_scatter` (`M=4, E=512, K=2560`) | `78.5 us` (`33 GB/s`) |
| `--perfbf16 1536 512 16` | `gemm_bf16_nt_m16` best tuned point | `12.3 us` (`128.0 GB/s`) |

## 4x V620 Multi-GPU Collectives & Flash-Next IQR-V4 E2E (`r2d_flashnext_iqr_test`)

Measured on 4x AMD Radeon Pro V620 (`500` iterations per collective after warmup):

| Collective Kernel | Shape | P2P (`us/iter`) | Host Mailbox (`_host`, `us/iter`) |
| --- | --- | ---: | ---: |
| `ar_oneshot_4rank_exact` | `numel=10240` | `40.93` | `29.39` |
| `ar_twoshot_4rank_exact` | `numel=655360` | `796.06` | `568.25` |
| `ar_twoshot_4rank_ti8` | `numel=65536` | `101.64` | `90.37` |
| `ar_gather_4rank` | `numel=4096` | `35.94` | `28.82` |
| `ar_hc_write_4rank` | `M=4, n=2560` | `39.66` | `32.09` |
| `ar_gather_hc_write_4rank` | `M=4, n=2560` | `49.33` | `34.26` |
| `ar_rmsnorm_quant_i8_4rank` | `M=4, K=2560` | `38.15` | `36.42` |

End-to-end synthetic `arch/qwen4exp_fp8` verification (`Flash-Next` dimensions with QSA, GDN, PLE, 512-width MoE `FF=640`, protected BF16 experts, IQR-V4 `kTrellisMad`, `u2` MTP coupled draft head):
- `4-GPU BF16` (`--p2p on` / `--p2p off`) vs `libref` host oracle: `mean KL = 1.523e-05`, `top1 = 0.9873`
- `4-GPU IQR-V4` (`--p2p on` / `--p2p off`) vs `1-GPU IQR-V4`: `mean KL = 2.23e-05`, `top1 = 1.0000`
- `4-GPU IQR-V4` vs `BF16 libref`: `mean KL = 0.001664`, `top1 = 0.9045`
- Live HTTP `/completion` (`tp=4`, `--num-speculative-tokens 3`, `--draft-coupling on`, concurrency 1 & 4, `--p2p on/off`): all requests returned HTTP 200 with 24 generated tokens and exit code 0.

## Rotated Low-Bit KV Cache (`i4r` / `i6r`) Verification & Benchmarks

Verified on 4x AMD Radeon Pro V620 (`gfx1030`) against `abi/rad_kv_i4r.h` and live `Qwen3.8-Flash-Next` IQR-V4 (`tp=4`, `block_size=4`, `GQA=6`):
- **Correctness gates:** `r2d_selftest --case kv_i4r` passes 100% across `RADIANCE_KV_I4R_ROTATE={kv,k,none}` (0 byte diffs on all plain/streamed stores, fused prologues, and gated `gq`/`ghq` folds vs unfused pair; elementwise `<= 1e-3 + 2e-2*|ref|` vs `f32` oracle across all prefill/decode attention rows; `rel_l2 <= 5e-3` on QSA union); 0 regressions on `i8` rows; `--autodiagnose` passes **4/4** (`greedy_determinism`, `op_repeat` 1024/1024, `op_oracle` 256/256 vs `libref`, `prefix_cache_consistency`) for both `i6r` and `i4r`.

### Full-Corpus KLD vs `bf16` KV (`Qwen3.8-Flash-Next` IQR-V4, 33,859 positions, `tp-wire: exact`, `--kld-top 512`, no MTP / 12 QSA layers)

| KV Dtype | Bytes/tok (12 QSA layers) | KLD Mean | KLD Median | KLD p99 | KLD p99.9 | KLD Max | Top-1 | PPL (vs `bf16` 5.0037) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` (ref) | `12.75 KiB` | `0.00000` | `0.00000` | `0.0000` | `0.0000` | `0.0000` | `100.00%` | `5.0037` (`1.0000x`) |
| `i8` | `6.80 KiB` | `0.02746` | `0.00933` | `0.2399` | `0.7168` | `3.4742` | `93.34%` | `4.9875` (`0.9968x`) |
| `i6r` | `5.30 KiB` | `0.02920` | `0.01000` | `0.2552` | `0.6978` | `2.4891` | `92.98%` | `4.9936` (`0.9980x`) |
| `i4r` | `3.80 KiB` | `0.05252` | `0.01918` | `0.4310` | `1.1813` | `3.8653` | `90.68%` | `5.0202` (`1.0033x`) |

*Note: `12.75 / 6.80 / 5.30 / 3.80 KiB/tok` are without MTP (12 QSA layers); with MTP's 13th QSA layer enabled (matching the QSA host-mirror streaming table below), `i8 / i6r / i4r` are `7.36 / 5.74 / 4.11 KiB/tok`.*

### QSA Host-Mirror Streaming (`kv-resident: 32768 -> 49,248` ring, ~65.5 GiB pinned host mirror across 4x V620)

| Metric | `i8` | `i6r` | `i4r` |
| --- | ---: | ---: | ---: |
| Host-mirror capacity (same ~65.5 GiB RAM, allocator-rounded) | `2,621,440 tok` (`2.5x 1M`) | `3,489,792 tok` (`3.3x 1M`, `+33%`) | `5,242,880 tok` (`5.0x 1M`, `+100%`) |
| PCIe bytes / QSA block miss (`bs=4`) | `2,064 B` | `1,552 B` (`-24.8%`) | `1,040 B` (`-49.6%`) |
| 81k cold prefill (TTFT / tok/s) | `20.08 s` (`4,036 tok/s`) | `19.69 s` (`4,117 tok/s`) | `19.51 s` (`4,154 tok/s`) |
| 81k single-stream decode / 3-needle recall | `145.5 tok/s` (3/3 PASS) | `143.1 tok/s` (3/3 PASS) | `154.2 tok/s` (3/3 PASS) |
| 2x 70k (= 140.6k active) agg decode / PCIe streamed | `157.7 tok/s` / `610.2 MiB` | `162.9 tok/s` / `482.6 MiB` | `157.2 tok/s` / `309.2 MiB` |
| 2x 70k MTP draft acceptance / 6-needle recall | `0.794` (6/6 PASS) | `0.782` (6/6 PASS) | `0.720` (6/6 PASS) |

### Production Throughput (`run_bench.py`, `kv-resident: 65536`, `Qwen3.8-Flash-Next` TP4)

| Benchmark | `i8` (`2.62M` host tok) | `i6r` (`3.49M` host tok) | `i4r` (`5.24M` host tok) |
| --- | ---: | ---: | ---: |
| Single-stream decode (`Merge sort 384t` / `B-tree 256t`) | `167.4` / `134.2 tok/s` | `159.9` / `131.2 tok/s` | `163.0` / `140.4 tok/s` |
| Cold prefill (`17.7k` / `35.3k` tok) | `4,508` / `4,452 tok/s` | `4,532` / `4,473 tok/s` | `4,542` / `4,504 tok/s` |
| Concurrent agg decode (`c=1` / `c=4` / `c=8`) | `147.2` / `266.0` / `353.4 tok/s` | `143.2` / `258.1` / `330.3 tok/s` | `129.6` / `258.7` / `337.5 tok/s` |
