# libr2d

libr2d is radiance's kernel library for RDNA2, the gfx103x family: `gfx1030` (RX 6800/6900,
Navi 21), `gfx1031` (RX 6700 XT, Navi 22), `gfx1032` (RX 6600, Navi 23), `gfx1033`/`gfx1034` (the
mobile and refresh parts) and `gfx10-3-generic`, the code object for a gfx10.3 card the build did
not name. It claims `^gfx103` and `^gfx10-3`; every other card is declined by `rad_plugin_open`,
which reads the KFD topology, so an installation carrying several device libraries keeps one.

## What RDNA2 gives a GEMM

Nothing that a matrix op can call its own. There is no MFMA (CDNA), no WMMA (RDNA3), no fp8
hardware, and no bf16 arithmetic at all. What is left is the VOP3P dot family, one instruction a
cycle a lane:

| instruction | MACs an instruction | where it applies |
|---|---|---|
| `v_mac_f32` | 1 | any pair of f32 operands |
| `v_dot2_f32_f16` | 2 | f16 operands into an f32 accumulator |
| `v_dot4_i32_i8` | 4 | i8 operands into an i32 accumulator (exact) |

so an RDNA2 GEMM is a VALU kernel whose arithmetic is the same instruction stream a matrix core
replaces on other families, and whose ceiling is 2 fp32 FLOPs a lane a cycle (13.1 TFLOP/s on
gfx1031's 40 CUs at 2.5 GHz) rather than the 100+ TFLOP/s a wave-matrix op reaches. A decode step is
bandwidth-bound anyway: at M = 1 the kernel moves the weight's bytes and nothing else, so the first
goal here is to read them once, coalesced, and the second is to spend them well at prefill heights.

Two further properties shape the kernels: wave32 is the native width (a wave64 is executed as two
cycles of the same VALU), and a CU has 64 KiB of LDS and no asynchronous global-to-LDS copy, so a
tile is loaded by the lanes that read it, behind a barrier.

## Rows

| op | row | geometry |
|---|---|---|
| `gemm_nt` | `r2d_gemm_bf16` | `dtype=bf16`, any `M`, `N`, `K`; the tile's `impl` axis: 0 the dot2 tile (default), 1 the f32 chain |
| `gemm_nt_q` | `r2d_gemm_i8a8h` | `dtype=i8a8h`, `group=256`, `K % 256 == 0`, any `M`, `N`; int8 codes both sides, one f32 scale per (row, 256) for the activation and one bf16 a row for the weight |
| `gemm_nt_q` | `r2d_gemm_i8a8h_g128` | the same two arms at `group=128`, `K % 128 == 0`: the retrieval FFNs' form, one f32 activation scale and one bf16 weight scale per (row, 128 of K) and no second scale level to join |
| `gemm_nt_bias` | `r2d_gemm_bias_bf16` | `dtype=bf16`, `act` none/`gelu`/`gelu_tanh`, bf16 or f32 bias, any `M`, `N`, `K`, `res` may be `y`; the same `impl` axis |
| `attn_paged` | `r2d_attn_paged_h64` / `_h128` / `_h256` | `q_dtype=bf16`, `kv_dtype=bf16`, head 64/128/256, any `gqa`, `block_size`, `q_len`; causal, sliding window, ragged `cu_seqlens` |
| `attn_paged` | `r2d_attn_paged_i8` | the same over the int8 cache: `kv_dtype=i8`, head 64/128/256, the key's codes widened by the scale its own row carries |
| `attn_dense` | `r2d_attn_dense_q64` / `_q72` | `dtype=bf16`, head 64 or 72, `causal=0`, any `gqa` and ragged `cu_seqlens`; one thread a query row, the key rows amortized over the wave's 32 rows |
| `attn_dense` | `r2d_attn_dense_h64` / `_h128` / `_h256` | `dtype=bf16`, head 64/128/256, any `gqa` and ragged `cu_seqlens`; causal, `window`, `window_right`, `block`, `cu_div` as bounds |
| `sam_attn` | `r2d_sam_attn_bf16` | `dtype=bf16`, head 64, any `n_head` and grid; windowed-within, global grid-wide, decomposed relative position resampled on read |
| `logits_gemm` | `r2d_logits_gemm_bf16` | `dtype=bf16`, `n_embd <= 2048`, any `M` and `n_vocab` |
| `logits_gemm` | `r2d_logits_gemm_i8` | `dtype=bf16`, `n_embd` a multiple of 128 (`128..16384`), any `M`; the head stored as int8 codes with a bf16 scale per (row, 128) |
| `rmsnorm_had_quant_i8g` | `r2d_rmsnorm_had_quant_i8g` | `group=256`, `n % 256 == 0`, `dtype=bf16`; optional residual and unrotated bf16 output |
| `had_quant_act_i8g` | `r2d_had_quant_act_i8g` / `_g128` | `group=256` / `group=128`, `dtype=bf16` |
| `gated_had_quant_i8g` | `r2d_gated_had_quant_i8g` / `_g128` | `group=256` / `group=128`, `act` `silu`/`sigmoid`, `dtype=bf16` |
| `gate_had_quant_i8g` | `r2d_gate_had_quant_i8g` / `_g128` | `group=256` / `group=128`, `act` `silu`/`sigmoid`, `dtype=bf16` |
| `gdn_kkt_solve` | `r2d_gdn_kkt_solve_k128_c64` | head_k 128, chunk 64 |
| `gdn_chunk_scan` | `r2d_gdn_chunk_scan_k128_v128_c64` | head_k 128, head_v 128, chunk 64, f32 or f16 state |
| `gdn_recurrent_update` | `r2d_gdn_recurrent_update_k128_v128_bf16` | head_k 128, head_v 128, `state_form=per_candidate` |
| `gdn_recurrent_update` | `r2d_gdn_recurrent_update_k128_v128_bf16_anchor` | the same at `state_form=anchor`: the accepted prefix replayed onto the committed state, this step's factors written beside it |
| `gdn_conv_recurrent_update` | `r2d_gdn_conv_recurrent_update_k128_v128_bf16` | head_k 128, head_v 128, `conv_width=4`, `q_len <= 8`, `state_form=per_candidate` |
| `gdn_conv_recurrent_update` | `r2d_gdn_conv_recurrent_update_k128_v128_bf16_anchor` | the fold's step at `state_form=anchor` |
| `gdn_conv_recurrent_update_had` | `r2d_gdn_conv_recurrent_update_had_k128_v128_g256` / `_k128_v128` | the same step with the rotated int8 epilogue, one scale a pair of heads at `group=256` or a head at 128 |
| `gdn_conv_recurrent_update_had` | `r2d_gdn_conv_recurrent_update_had_k128_v128_g256_anchor` | the same with the epilogue, at `state_form=anchor` -- the row an IQ8R trunk drafts with |
| `moe_scatter` | `r2d_moe_scatter_i32` | any `M`, `top_k`, `n_expert <= 512`, `expert_base` any slice, `protect` up to eight experts |
| `moe_gather` | `r2d_moe_gather_bf16` | `dtype=bf16`, any `M`, `n`, `top_k <= 64`; the sum over a token's slots in ascending slot order |
| `moe_gemm` | `r2d_moe_gemm_bf16` | `dtype=bf16`, any `M`, `N`, `K`, `n_expert <= 65536`, both `a_order` readings |
| `moe_gemm_q` | `r2d_moe_gemm_q_i8` | `dtype=i8a8h`/`i8a8`, `group=128`, `a_group` 128 or 256, any `M`, `N`, `K`, `n_expert <= 65536`, `top_k`, `parts`, both `a_order` readings; int8 codes both sides, one f32 activation scale a (row, `a_group`) and one bf16 weight scale a (row, 128) per expert, two parity tables |
| `moe_gemm_q` | `r2d_moe_gemm_q_iqr` | `dtype=i8a8h`, `group=128`, `a_group` 128 or 256, `K % 128 == 0`, `N % 16 == 0` (and whole trellis runs), `n_expert <= 512`, `parts`, both `a_order` readings; IQR computed trellis (`tcq_code=mad`, `L=15/16`, `B=2..6`) under one f32 row scale times one f32 per-128 block factor, distinguished from `r2d_moe_gemm_q_i8` by layout hook |
| `moe_gemm_q` | `r2d_moe_gemm_q_w4nl` | `dtype=w4nl64a8i8h`, `a_group` 64, 128 or 256, `K % 64 == 0`, `N % 16 == 0`, `n_expert <= 65536`, `parts`, both `a_order` readings; w4nl u4 codebook approximated on the nearest int8 level set (`v_dot4_i32_i8`) with per-64 E4M3 scales and one f32 second-level scale |
| `moe_gemm_ggml` | `r2d_moe_gemm_ggml_qk256` / `_qk32` | `dtype=bf16`, `type` in `iq1_s`/`iq2_xxs`/`iq3_xxs`/`q5_K`/`q6_K` (`K % 256 == 0`) or `q8_0`/`iq4_nl` (`K % 32 == 0`), any `M`, `N`, `n_expert <= 65536`, both `a_order` readings; DeepSeek-V4.1 GGUF-block experts (and f32 logical form) |
| `router_gemm_topk_scatter` | `r2d_router_gemm_topk_scatter_bf16` | `dtype=bf16`, `M <= 64`, `n_expert <= 512`, `top_k <= 32`; the router product, the selection and the sort as one op |


`r2d_gemm_bf16` has two arms behind one row, because a GEMM sees one row at decode and thousands in
a prefill chunk:

- **decode**, `M <= 16`: KL = 8 lanes walk one weight row (128 B a step), the weight dword is
  reused across all MT activation rows staged in LDS, and the K reduction is a three-step lane XOR.
  Eight waves a block cover 32 weight rows, so the coalescing holds from `N = 96` to `N = 262144`.
- **tiled**, `M >= 17`: a 64 x 64 tile of the output, four waves, each wave a 32 x 32 quarter and
  each lane 4 rows by 8 columns (32 f32 accumulators). Both operands are staged in LDS per
  32-element K stage with a 20-dword stride, whose rows land on banks 20 apart -- distinct in their
  low five bits for the 8 rows a lane group reads -- so neither fetch replays. One lane does 256
  MACs for 48 LDS dwords. Where `M` would leave most of a 64-row tile empty (`M <= 32`, or
  `M < 128` with `M mod 64` in 1..32), the tile is its top half: 32 x 64 on two waves, the same lane
  layout, so no output changes by a bit (`tile_rows_for` in `r2d_tile64.h`).
- the tile's arithmetic is the row's `impl` tune axis (below): the dot2 fold by default, the f32
  chain at `impl=1`.

`r2d_moe_gemm_q_i8`, `r2d_moe_gemm_q_iqr` and `r2d_moe_gemm_q_w4nl` are the routed experts'
quantised GEMMs: one block serves one *segment* of one expert's run -- at most MT rows of it, MT a
launch-time constant -- against 32 output columns, with segment tiles on `gridDim.x` and column
tiles on `gridDim.y`. All three share `r2d_moe.h`'s `moe_tile_of` with `r2d_moe_gemm_bf16`: rows
below `off[0]` belong to an earlier split/cohort call and are left untouched, and rows at or past
`off[n_expert]` are zeroed. A lane group of eight lanes owns one column, splitting a group's codes
across the eight lanes so a group closes per step and the eight exact int32 partials form one
sub-sum. The segment's rows ride along in LDS, so a weight dword serves every row of it and a block
reads its expert's plane once. MT follows the mean run length (`T / n_expert` rounded up to a power
of two): at a decode step it is 1 and each block is the weight stream and nothing else; at prefill
heights MT scales up to 16. All three handle two parity tables, `parts` stacking, and per-class
`N_odd`/`K_odd` (a narrower class fills its parts' leading columns and zeroes the rest, and a class
with shorter K reads only its prefix). `r2d_moe_gemm_q_i8` and `r2d_moe_gemm_q_iqr` are bit-exact
against their scalar references; `r2d_moe_gemm_q_w4nl` evaluates the w4nl codebook on its nearest
int8 level set (`kLevel * 0.18965`), giving ~2.6e-3 relative L2 against libref's f32 table.
`tests/r2d_moe_device_test.cpp` verifies all three rows, their layout hooks, EP-split `off[0]`
slicing, and large grids (`nseg > 65535`) on the card.

`r2d_gemm_i8a8h_g128` is `r2d_gemm_i8a8h` with `GRP` = 128: the group is a template parameter, so
the tile stages one 128-code group and folds between stages instead of two, and the decode arm's lane
slice is a single 16-code step. A group's 128 int8 products still sum inside an i32, so the fold is
libref's to the bit -- `rad-kbench` measures 0.000e+00 over every `M` a Qwen3-Embedding container
declares. It is what serves `w8a8_ffn_fwht128` (`codes=i8 group=128 scale=bf16 transform=fwht128`),
the FFN-only quantisation Qwen3-Embedding, Qwen3-Reranker and Nemotron-3.5-Embed ship recipes for;
nothing else implements `gemm_nt_q` on RDNA2 -- libgeneric has no row for the op -- so without this
one such a container cannot start at all.

`r2d_gemm_bias_bf16` is the same tile over a different store, and it is what a vision tower is
made of: every linear of a Qwen-VL block is `gemm_nt_bias`, and the residual is usually the
output's own buffer. The store rounds where the unfused chain of three tensors rounds -- the
biased product, then the activation of that stored value, then the residual add -- and it runs in
the thread that owns the element, after the whole product is in its registers, which is what makes
`res` aliasing `y` safe. The activations are OCML's `erff`/`tanhf` where libref evaluates both in
double and rounds once, so a `gelu` stage can differ from libref by a bf16 step on an element
sitting near a rounding boundary; `act=none` and the residual add are exact.

Numerics are libref's: f32 MACs, one rounding an add, no FMA contraction (`rad_hipify` compiles
these units `-ffp-contract=off`) and no reassociation, with bf16 widened by a 16-bit shift. At
`impl=1` the tiled arm carries each output through the whole K in one lane, in ascending k, so its
answer is libref's bit for bit -- `rad-kbench` measures 0.000e+00 on every `gemm_nt` and
`gemm_nt_bias` case it records. The decode arm splits K over eight lanes and sums the eight partials
in a lane tree, which is a different order of the same arithmetic: 4e-5 relative L2 at `M <= 16`,
with up to one bf16 step on an element that order moves across a rounding boundary.

### The dot2 tile (`impl=0`, the default)

The f32 chain spends two VALU instructions on every MAC (`v_mul_f32` and `v_add_f32`, since nothing
is contracted) plus the bf16 widening: 3045 VALU a K stage in the 64 x 64 tile. The default arm
stages each K stage as f16 pairs instead and folds a pair with one `v_dot2_f32_f16`: 1149 VALU a
stage. The re-encoding is exact -- a bf16 of magnitude in [2^-14, 65280] has seven mantissa bits
and f16 ten -- a product of two f16 is exact in f32, and the instruction rounds `a0*b0 + a1*b1 +
acc` once. So the products are libref's and only the sum's rounding differs: one rounding a pair
where libref rounds twice, k still ascending and one accumulator an output, as libr3d's dot2 rows
(`libr3d/r3d_codecs.h`, `bf16x2_to_f16x2`). Under 0.1% of outputs land one bf16 step from libref's;
none further.

Outside that range the re-encoding is not exact, and `v_cvt_pkrtz_f16_f32` does not round a large
value to infinity: it saturates to +-65504, silently. Every staged dword is therefore tested (two
integer ops, `bf16x2_past_f16`), the stage's barrier carries a ballot of the result, and a tile
that meets a magnitude above 65280, an infinity or a NaN leaves the dot2 loop and runs the whole K
again on the f32 chain: that tile is libref's bytes, and an Inf or a NaN lands where libref puts
it. The test costs about 4% of the arm's rate. Below 2^-14 an operand becomes an f16 subnormal
(`v_dot2_f32_f16` keeps subnormal operands; the conversion truncates off their grid and flushes
below 2^-24): an absolute error under 2^-24 an operand, far below an output's bf16 step.

Measured on a Radeon 610M (gfx1036, 2 CUs at 1.9 GHz; the only RDNA2 part this was run on), K = 1024
to 3072, N = 1024 to 6144, GFLOP/s:

| M | f32 chain, 64-row tile (before) | dot2 tile, tile height by `tile_rows_for` |
|---|---|---|
| 20 | 58 | 165 (2.8x) |
| 32 | 92 | 260 (2.8x) |
| 64 | 180 | 318 (1.8x) |
| 96 | 137 | 262 (1.9x) |
| 128 | 181 | 322 (1.8x) |
| 512 | 182 | 325 (1.8x) |

and end to end, Qwen3-Embedding-0.6B (bf16 checkpoint) over 39 inputs of 2 to 303 tokens: 1.99 to
3.25 inputs a second one request at a time, 2.46 to 4.01 at 13 a request, with every embedding's
cosine to an f32 Hugging Face reference above 0.9997 both before and after.
`tests/r2d_tile_device_test.cpp` holds both arms to the contract above on the card.

`r2d_attn_paged` is one wave a (query row, query head): the lanes split the head into
head_dim / 32 elements each, so a key is one dword a lane group and the dot is one wave butterfly.
The key loop is a single pass -- running max, running sum, and the value accumulator rescaled by
`exp(m_old - m_new)` -- so each KV byte is read once, which is what a decode is bound by, and the
mask is applied as bounds (`jlo`, `jhi`), never per key.

Dense attention comes in two shapes, and which one a geometry gets is the `causal` flag.

`r2d_attn_dense_h64`/`_h128`/`_h256` is the paged kernel's shape -- one wave a (query row, query
head), the lanes splitting the head, the mask as bounds -- which suits a causal layer, where the
key range differs per row and a wave's rows are the ones that fit that bound. It reads its keys
once per query row, so at 4096 patches (a 1024 x 1024 image) an encoder layer's attention costs
63 ms against 4.7 TFLOP/s of GEMM in the same layer: 80% of the pass, streaming 100 MB of K and V.

`r2d_attn_dense_q64` turns that around for the non-causal geometry a tower issues: one *thread*
owns one query row and its head's whole 64 elements live in registers (q, the f32 accumulator, the
running max and sum), so the lanes of a wave are 32 consecutive rows of one head, all at the same
key. A key row is then one broadcast load for the whole wave instead of 32 reads, and the dot is a
serial f32 chain in the lane with no cross-lane reduction. It is 3.6x the wave-a-row kernel at 4096
patches (17.7 ms a layer, 2.9 TFLOP/s) and 2x at 1200; below ~1000 rows the wave-a-row shape wins
back because a wave of 32 rows is under a SIMD's worth of work.

## What is not here (yet)

The KV store, the plain norms, the rope and the sampler still come from `libgeneric`, which the
loader ranks immediately behind this library (`rad_plugin_uses_generic` -> 1). With the rows above
and those, three containers serve end to end on a gfx1031 -- Qwen3.5-0.8B (bf16 trunk and tower),
Qwen3.5-9B as a rotated int8 container (i8a8h trunk, int8 head, 27-block tower at head 72) and
Unlimited-OCR (bf16 Llama-MoE with its router and its SAM tower) -- with no op left on the host and
nothing left in the container's mapping.

A fourth family, Qwen4-35B-A3B and Qwen3.8-Next-Flash (`qwen4_moe` routed experts across IQ8R int8,
IQR computed-trellis, and w4nl64a8i8h codebook encodings), declares its **routed experts** here:
both bands (`parts=2` reading `a_order=token` for gate/up, `parts=1` reading `sorted` for down) run
where they lie, paired with the `group=128` band of `gated_had_quant_i8g` and `gate_had_quant_i8g`.
The rest of Qwen4's graph -- the gated residual (`hc_enter`/`hc_write`/`hc_read`/`hc_write_read`),
its QSA block scores and its ternary `w2a8` draft head -- has no row here, which is the shape of
the case this set was narrowed to: a second card that holds and computes routed experts, beside a
rank card that serves everything else.

A fifth family, DeepSeek-V4.1-Flash (`deepseek41` GGUF-block routed experts: `iq1_s`, `iq2_xxs`,
`iq3_xxs`, `iq4_nl`, `q5_K`, `q6_K`, `q8_0`), declares its routed experts through
`r2d_moe_gemm_ggml_qk256` and `r2d_moe_gemm_ggml_qk32`, sharing `r2d_moe.h`'s EP-split run tiling
and `libref`/`libr4d`'s `"ggml_<type>"` native block layout.

What is still worth a row:

1. `rmsnorm`, `layernorm`, `rope` and `grid_embed` -- libgeneric serves them on the card today, one
   row each, and a row here would only be faster;
2. the per-row (`*_i8`) quantiser twins, which the routed and drafter arms declare;
3. `gdn_conv_recurrent_update_had` at `state_form=anchor` has no check `rad-kbench` can run: the
   chain that would describe it is an eighteen-operand step and `RadFuseStep::from` holds sixteen,
   so it is verified against the base fold plus `had_quant_act_i8g` instead, byte for byte.

## Building

In radiance's tree with `-DRAD_GPU_TARGETS=gfx1031` (or `gfx1030`, `gfx1032`, `gfx10-3-generic`;
semicolon-separated for several, which produces one fat binary carrying each), or standalone
against an installed radiance:

```sh
cmake -S libr2d -B build-r2d -DCMAKE_PREFIX_PATH=/opt/radiance -DRAD_GPU_TARGETS=gfx1031
cmake --build build-r2d
```

Checking it needs no model: `rad-kbench --fixture data/kernels.rkb --kernels libr2d:libref
--no-ref --op gemm_nt --bench` runs every recorded GEMM the two libraries share and prints
correctness beside speed.
