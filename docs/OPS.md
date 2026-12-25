# Op Schema Contract

This document is the machine-checked op contract between architecture plugins (`arch/`) and kernel libraries (`libr4d`, `libhalo`, `libr3d`, `libavx`, `libref`, `plugin/*`). `tools/ops_doc_check.sh` (run by `ctest -R ops_doc`) verifies every table row below against `rad-schemas` output from the built plugins.

## Conventions & Schema Notation

- **Types:** Integer parameters are bare names (`M`, `K`); floating-point parameters carry `:f64` (`eps:f64`); string parameters are bare names (`act`).
- **Parameter modifiers:** `/opt` = optional (has a kernel default); `/der` = derived (read back from the resolved kernel at declare time, e.g., KV `block_size`); `(range)` = declared as a runtime range so the core builds a bucket table (`spec.md` §2.2).
- **Operands:** Listed as `inputs → outputs` in exact positional order (`RadArgs::t`).
  - `w` = weight operand (`RAD_OPD_WEIGHT`).
  - `wt` = weight-table operand (a run of weight handles, `RAD_WTAB`).
  - `:inout` = read and mutated in place.
  - `?` = optional operand (may be null/omitted).
- **Empty batches & errors:** Zero-row launches must return `RAD_E_SHAPE` without writing outputs. Tie-breaking in top-k/argmax selects the lower index.
- **Loader checks:** The first kernel plugin to declare an op fixes its schema; subsequent plugins declaring the same op must agree on parameter names/types/modifiers and operand roles/order (`rad-schemas` prints every plugin's declarations).

## Elementwise and norms

Pointwise activations, residual/hyper-connection adds, norms, RoPE variants and tensor indexing/packing.

| op | params | operands |
|---|---|---|
| `rmsnorm` | `M`(range) `n` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`, `w`w? → `y` (no gain operand: a gain of one) |
| `rmsnorm_rows` | `M`(range) `n` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`, `w`w? → `y` (the same norm; at n <= 256 with 1024+ rows a wave a row, byte-identical) |
| `rmsnorm_p` | `M`(range) `n` `eps`:f64 `dtype` | `x` → `y` |
| `rmsnorm_add` | `M`(range) `n` `eps`:f64 `dtype` `wadd`:f64/opt | `x`, `residual`, `w`w → `y`, `residual_out` |
| `hc_enter` | `M`(range) `n` `hc` `dtype` | `x` → `h` |
| `mhc_pre` | `M`(range) `n` `hc` `iterations` `eps`:f64 `hc_eps`:f64 `eps_outside`/opt `dtype` | `h`, `fn`w, `scale`w, `base`w → `x`, `post`, `comb` |
| `mhc_pre_rmsnorm_had_quant_i8g` | `M`(range) `n` `hc` `iterations` `eps`:f64 `hc_eps`:f64 `eps_outside`/opt `norm_eps`:f64/opt `group` `wadd`:f64 `dtype` | `h`, `fn`w, `scale`w, `base`w, `gain`w → `x` (scratch for projection partials; not populated with collapsed `x`), `post`, `comb`, `q`, `q_scale`, `out_bf16`? |
| `mhc_pre_partial` | `M`(range) `n` `hc` `chunk` `first` `chunks` `dtype` | `h`, `fn`w → `part` |
| `mhc_pre_finish` | `M`(range) `n` `hc` `iterations` `eps`:f64 `hc_eps`:f64 `chunk` `eps_outside`/opt `dtype` | `part`, `h`, `scale`w, `base`w → `x`, `post`, `comb` |
| `mhc_post` | `M`(range) `n` `hc` `dtype` | `x`, `h`, `post`, `comb` → `out` |
| `mhc_contract` | `M`(range) `n` `hc` `dtype` | `h` → `x` |
| `mhc_mix` | `M`(range) `n` `hc` `iterations` `eps`:f64 `hc_eps`:f64 `dtype` | `h`, `fn`w, `scale`w, `base`w → `pre`, `post`, `comb` |
| `mhc_collapse` | `M`(range) `n` `hc` `dtype` | `h`, `pre` → `x` |
| `mhc_collapse_rmsnorm` | `M`(range) `n` `hc` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `h`, `pre` → `x`; `w`w → `y` (device-only: mhc_collapse then rmsnorm, x rounded before the norm reads it) |
| `mhc_post_collapse_rmsnorm` | `M`(range) `n` `hc` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`, `h`, `post`, `comb` → `out`; `pre` → `xc`; `w`w → `y` (device-only: mhc_post, mhc_collapse over out, rmsnorm over xc; each rounded before the next reads it; out must not alias h) |
| `mhc_head` | `M`(range) `n` `hc` `eps`:f64 `hc_eps`:f64 `eps_outside`/opt `dtype` | `h`, `fn`w, `scale`w, `base`w → `x` |
| `hc_read` | `M`(range) `n` `hc` `lowrank` `eps`:f64 `dtype` `wadd`:f64/opt `inject`/opt `group`/opt `rotate`/opt `mix`/opt | `h`, `w`w, `mix_down`w, `mix_up`w, `inject_w`w? → `x`, `inj`?, `q`?, `scale`?, `rq`?, `rscale`? |
| `hc_write` | `M`(range) `n` `hc` `dtype` | `y`, `inj`, `h`:inout |
| `hc_write_read` | `M`(range) `n` `hc` `lowrank` `eps`:f64 `dtype` `wadd`:f64/opt `inject`/opt `group`/opt `rotate`/opt `mix`/opt | `h`:inout, `w`w, `mix_down`w, `mix_up`w, `inject_w`w?, `x`:inout, `inj`?, `q`?, `scale`?, `rq`?, `rscale`?, `inj_prev` (device-only: previous `hc_write` fused ahead of `hc_read`) |
| `hc_project` | `M`(range) `n` `hc` `vsep`/opt `scale`:f64 `dtype` | `h`:inout, `v`, `on` |
| `hc_project_mean` | `M`(range) `n` `hc` `scale`:f64 `dtype` | `h`:inout, `v`, `on` (device-only: GLP's fold site, the streams' mean projected and the one term subtracted from every stream) |
| `hc_cast_route` | `M`(range) `n` `hc` `n_routes` `max_slots` `min_margin`:f64 `dtype` `ood_rank`/opt `ood_max_dist`:f64/opt `ood_norm`/opt | `h`, `rtbl`, `on` → `seq_route`, `ood_basis`?, `ood_inv_std`?, `trace_out`? |
| `hc_cast_add` | `M`(range) `n` `hc` `n_routes` `n_experts` `max_slots` `scale`:f64 `dtype` | `h`:inout, `v`, `on`, `seq_route`, `rmap`, `ecfg`? |
| `hc_token_gate_eval` | `M`(range) `n` `hc` `n_gates` `dtype` `eval_mask`/opt `raw_mode`/opt | `h`, `gtbl`, `gcfg`, `on` → `row_gates` |
| `hc_token_gate_pid` | `M`(range) `n_gates` `max_slots` `pid_hist` `eval_mask`/opt | `row_gates`:inout, `pid_cfg`, `gcfg`, `on`, `cu_seqlens`, `num_accepted`?, `pid_state`:inout |
| `hc_token_gate_add` | `M`(range) `n` `hc` `n_gates` `scale`:f64 `dtype` `gate_mask`/opt | `h`:inout, `v`, `row_gates`, `gsteer`? |
| `hc_cast_tgate_add` | `M`(range) `n` `hc` `n_routes` `n_experts` `max_slots` `n_gates` `scale`:f64 `tscale`:f64 `dtype` `gate_mask`/opt | `h`:inout, `v`, `on`, `seq_route`, `rmap`, `tv`, `row_gates`, `ecfg`?, `gsteer`? |
| `raon_mhc_route` | `M`(range) `n` `streams` `dtype` `eps`:f64 `post_factor`:f64 | `stream`, `fn`w, `scale`w, `base`w → `h_pre`, `h_post`, `h_res` (fused selector: fn rows phi_pre\|phi_post\|phi_z, scale (a_pre, a_post, a_z, eta), base b_pre\|b_post\|b_z; GEMM in model dtype rounded before its RMS scale; f32 gates and Helmert chart coefficients) |
| `raon_mhc_agg` | `M`(range) `n` `streams` `dtype` | `stream`, `h_pre` → `y` (gate-weighted sum of the streams, one rounding) |
| `raon_mhc_mix` | `M`(range) `n` `streams` `dtype` | `stream`, `branch`, `h_post`, `h_res` → `out` (`h_res @ stream + h_post ⊗ branch`, one rounding) |
| `wide_res_init` | `M`(range) `n` `streams` `dtype` | `x` → `y` |
| `wide_res_read_rmsnorm` | `M`(range) `n` `streams` `eps`:f64 `dtype` | `r`, `read_logit`w, `norm_w`w → `y` |
| `wide_res_write` | `M`(range) `n` `streams` `max_forget`:f64 `dtype` | `r`:inout, `u`, `write_logit`w, `ret_logit`w |
| `clamped_relu2` | `M`(range) `n` `clamp_scale`:f64 `dtype` | `x` → `y` |
| `wres_read` | `M`(range) `n` `streams` `dtype` | `s`, `r`w → `y` (NemoChonk wide residual read: `sum_k bf16(sigmoid(r_k)) * s_k`, one rounding; factors not normalised) |
| `wres_write` | `M`(range) `n` `streams` `max_forget`:f64 `dtype` | `u`, `u2`?, `w`w, `ret`w, `s`:inout (`s_k = rd(rd(s_k*gamma_k) + U*beta_k)`, `beta = 2 sigmoid(w)`, `gamma = 1 - max_forget*sigmoid(-ret)`, `U = rd(u + u2)` when `u2` is present) |
| `layernorm` | `M`(range) `n` `eps`:f64 `dtype` | `x`, `w`w, `b`w? → `y` |
| `grid_embed` | `M`(range) `n` `side` `dtype` | `x`:inout, `table`w, `coord` |
| `grid_embed_pad` | `M`(range) `n` `side` `dtype` | `x`:inout, `table`w, `coord` |
| `window_order` | `M`(range) `window` | `crd`, `cu`? → `idx`, `inv`, `pos`, `cuw` |
| `grid_embed_aa` | `M`(range) `n` `side` `dtype` | `x`:inout, `table`w, `coord` |
| `grid_embed_cpe` | `M`(range) `n` `side` `dtype` `n_prefix`/opt | `x`:inout, `table`w, `coord`, `prefix`w? |
| `grid_embed_hw` | `M`(range) `n` `side` `dtype` `n_prefix`/opt | `x`:inout, `table`w, `coord`, `prefix`w? |
| `posemb_resample` | `S_h` `S_w` `T_h` `T_w` `n` `dtype` | `table`w → `y` |
| `add` | `M`(range) `n` `dtype` `div`:f64/opt | `a`, `b` → `y` |
| `mul` | `M`(range) `n` `dtype` | `a`, `b` → `y` |
| `silu_mul` | `M`(range) `n` `dtype` | `gate_up` → `y` (splits `[M,2n]` into gate·up) |
| `situ_mul` | `M`(range) `n` `dtype` `gate_cap`:f64/opt `up_cap`:f64/opt | `gate_up` → `y` (splits `[M,2n]` into SiTU(gate, up): `capped(gate)·sigmoid(gate)·capped(up)`, a cap of 0 none) |
| `swiglu_clamped` | `M`(range) `n` `limit`:f64 `dtype` | `gate_up` → `y` |
| `swiglu_oss` | `M`(range) `n` `alpha`:f64 `limit`:f64 `dtype` | `gate_up` → `y` |
| `swiglu_step` | `M`(range) `n` `limit`:f64 `dtype` | `gate_up` → `y` |
| `mul_weight` | `M`(range) `n` `dtype` `scalar`/opt | `x`, `w`w → `y` (w one element or one row) |
| `act_mul` | `M`(range) `n` `act` `dtype` | `a`, `b` → `y` (act(a)·b, two operands) |
| `seg_mean` | `M`(range) `n` `dtype` | `x`, `cu_seqlens` → `y` (one mean row a segment) |
| `stats_pool` | `M`(range) `n` `dtype` | `x`, `cu_seqlens` → `y` (mean and unbiased std, a row a segment) |
| `seg_softmax_pool` | `M`(range) `n` `dtype` | `score`, `v`, `cu_seqlens` → `y` (one softmax-weighted row a segment) |
| `seg_mean_bf16_sum` | `M`(range) `n` `dtype` | `x`, `cu_seqlens` → `y` (BF16 sum, then BF16 quotient) |
| `pool_rows` | `M`(range) `n` `k` `mult`:f64/opt `dtype` | `x` → `y` (one mean row a window of k rows) |
| `pool_cols` | `M`(range) `n` `k` `mult`:f64/opt `dtype` | `x` → `y` (one mean column a window of k columns) |
| `relu` | `M`(range) `n` `dtype` | `x` → `y` |
| `relu2_clamped` | `M`(range) `n` `limit`:f64 `round`/opt `dtype` | `x` → `y` (`max(limit·tanh(x/limit), 0)²` in f32, rounded once; `round` 1 rounds the clamp to y's dtype before squaring) |
| `clamp` | `M`(range) `n` `dtype` | `x`, `lo`w, `hi`w → `y` |
| `conv2d` | `M`(range) `width` `cin` `cout` `kh` `kw` `stride` `pad` `cu_div`/opt `valid_stride`/opt `dtype` `t_last`/opt `act`/opt `stride_w`/opt `groups`/opt | `x`, `w`w, `cu_seqlens`, `valid`? → `y`; `b`w? |
| `conv2d_unfold` | `M`(range) `width` `cin` `kh` `kw` `stride` `pad` `cu_div`/opt `valid_stride`/opt `t_last`/opt `dtype` | `x`, `cu_seqlens`, `valid`? → `y` |
| `pixtral_merge` | `M`(range) `n` `merge` `dtype` | `x`, `coord` → `y` |
| `conv1d_dw` | `M`(range) `n` `k` `causal`/opt `pad`/opt `cu_div`/opt `dil`/opt `dtype` | `x`, `w`w, `cu_seqlens` → `y`; `b`w? |
| `rel_sinusoid` | `M`(range) `n` `max_timescale`:f64/opt `dtype` | → `y` |
| `gelu_mul` | `M`(range) `n` `dtype` | `gate_up` → `y` (splits `[M,2n]` into gelu·up, tanh approx) |
| `seg_sinusoid` | `M`(range) `n` `period` `max_timescale`:f64/opt `cu_div`/opt `dtype` | `cu_seqlens` → `y` |
| `gelu` / `silu` | `M`(range) `n` `dtype` | `x` → `y` |
| `gelu_quick` | `M`(range) `n` `dtype` | `x` → `y` |
| `add_scaled` | `M`(range) `n` `alpha`:f64 `dtype` | `a`, `b` → `y` |
| `cast` | `M`(range) `n` `from` `to` | `x` → `y` |
| `softmax` | `M`(range) `n` `dtype` | `x` → `y` |
| `sigmoid` | `M`(range) `n` `dtype` | `x` → `y` |
| `logit_softcap` | `M`(range) `n` `cap`:f64 `dtype` | `x` → `y` |
| `multimax` | `M`(range) `n` `dtype` | `x`, `r`w, `t`w → `y` |
| `scale` | `M`(range) `n` `dtype` | `x`, `s`w → `y` |
| `silu` | `M` `n` `dtype` | `x` → `y` |
| `fill` | `M`(range) `n` `dtype` `value`:f64/opt | → `y` |
| `norm_add_norm` | `M`(range) `n` `eps`:f64 `dtype` | `a`, `w_a`w, `x`:inout, `w_y`w → `y` |
| `norm_add_norm_route` | `M`(range) `n` `eps`:f64 `dtype` `mult`:f64 `group` | `a`, `w_a`w, `x`:inout, `w_y`w → `y`; `w_r`w → `r`; `w_e`w → `q`, `qs` |
| `norm_add_norm_route_i8g` | `M`(range) `n` `eps`:f64 `dtype` `mult`:f64 `group` | `a`, `w_a`w, `x`:inout, `w_y`w → `y`; `w_r`w → `r`; `w_e`w → `q`, `qs` (`q` int8) |
| `join_add_scale` | `M`(range) `n` `eps`:f64 `dtype` | `d`, `w_d`w, `r`, `w_r`w, `w_j`w, `x`:inout, `s`w, `w_n`w? → `y`? |
| `expert_scale` | `M`(range) `n_expert` `top_k` `dtype` | `ids`, `w_e`w, `ew`:inout |
| `attn_paged_qrow` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` |
| `attn_paged_quant_i8` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`, `q8`, `q8_scale` |
| `attn_paged_tree` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`; `spec_parent` |
| `attn_paged_qrow_tree` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`; `spec_parent` |
| `attn_paged_ahead` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` |
| `attn_paged_qrow_ahead` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` |

## Quantisation and rotation

Activation quantisers, FWHT/block rotations, and KV/state packing (see `docs/IQR.md`, `docs/MOE-W4.md`).

| op | params | operands |
|---|---|---|
| `quant_act_i8` | `M`(range) `n` `group` `dtype` | `x` → `q`, `scale`, `asum`? |
| `quant_act_i8g` | `M`(range) `n` `group` `dtype` | `x` → `q`, `scale` |
| `had_quant_act_i8` | `M`(range) `n` `group` `dtype` | `x` → `q`, `scale` |
| `rmsnorm_had_quant_i8` | `M`(range) `n` `eps`:f64 `group` `dtype` `wadd`:f64/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `gated_had_quant_i8` | `M`(range) `n` `group` `dtype` `act`:str/opt `mode`/opt `gate_cap`:f64/opt `up_cap`:f64/opt | `a`, `b`? → `q`, `scale` |
| `dequant` | `M`(range) `n` `group` `dtype` | `q`, `scale` → `y` |
| `gram_accum` | `M`(range) `n` `group` `dtype` `upper`/opt | `a`, `a_scale`?, `h`:inout |
| `quant_act_fp8` | `M` `n` `group` `dtype` `ue8m0`/opt | `x` → `q`, `scale` |
| `quant_fp8_pow2` | `M`(range) `n` `dtype` | `x` → `q`, `scale` |
| `quant_cols_fp8` | `M` `n` `dtype` | `x` → `y`, `scale` |
| `rmsnorm_quant_fp8` | `M` `n` `eps`:f64 `group` `dtype` `wadd`:f64/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `gated_quant_fp8` | `M` `n` `group` `dtype` `act`:str/opt `gate_cap`:f64/opt `up_cap`:f64/opt `ue8m0`/opt | `gate_up` → `q`, `scale`, `out_bf16`? |
| `gated_had_quant_fp8` | `M` `n` `group` `dtype` `act`:str/opt | `gate_up` → `q`, `scale`, `out_bf16`? |
| `gemm_nt_q_gated` | `M` `N` `K` `group` `dtype` `act` | `a`, `a_scale`, `b`w, `b_scale`w → `q`, `scale`, `out_bf16`? |
| `gemm_nt_q_quant_fp8` | `M` `N` `K` `group` `out_group` `ue8m0`/opt `dtype` | `a`, `a_scale`, `b`w, `b_scale`w → `q`, `scale`, `out_bf16`? |
| `gemm_nt_q_relu2_had_i8g` | `M` `N` `K` `group` `limit`:f64 `round`/opt `dtype` | `a`, `a_scale`, `b`w, `b_scale`w → `q`, `scale`, `out_bf16`? |
| `had_quant_act_i8g` | `M` `n` `group` `dtype` | `x` → `q`, `scale` |
| `gated_had_quant_i8g` | `M` `n` `group` `dtype` `act`:str/opt | `gate_up` → `q`, `scale`, `out_bf16`? |
| `swiglu_clamped_had_quant_i8g` | `M` `n` `limit`:f64 `group` `dtype` | `gate_up` → `q`, `scale`, `out_bf16`? |
| `rmsnorm_had_quant_i8g` | `M` `n` `eps`:f64 `group` `dtype` `wadd`:f64/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `gate_quant_fp8` | `M` `n` `group` `dtype` `act`:str/opt | `gate`, `x` → `q`, `scale`, `out_bf16`? |
| `gate_had_quant_i8g` | `M` `n` `group` `dtype` `act`:str/opt | `gate`, `x` → `q`, `scale`, `out_bf16`? |
| `rmsnorm_quant_i8` | `M` `n` `eps`:f64 `dtype` `wadd`:f64/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w?, `scalar`w? |
| `rmsnorm_quant_i8g` | `M` `n` `eps`:f64 `dtype` `wadd`:f64/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w?, `scalar`w? |
| `gelu_mul_quant_i8` | `M` `n` `dtype` | `gate_up` → `q`, `scale`, `out_bf16`? |
| `gelu_mul_quant_i8g` | `M` `n` `dtype` | `gate_up` → `q`, `scale`, `out_bf16`? |
| `dequant_w4` | `N` `K` `group` `dtype` `twos` | `wq`w, `ws`w → `y` |

## GEMM

Dense, quantised, trellis (`exl3i`), GGML and batched matrix multiplications.

| op | params | operands |
|---|---|---|
| `gemm_nt` | `M`(range) `N` `K` `dtype` | `a`, `b`w → `y` |
| `gemm_nt_multi` | `M`(range) `K` `N0` `N1`/opt `N2`/opt `dtype` `src0`/opt `src1`/opt `src2`/opt | `a0`, `b0`w, `b1`w?, `b2`w?, `y0`, `y1`?, `y2`?, `a1`? |
| `gemm_nt_f32` | `M`(range) `N` `K` `dtype` `w_dtype`:str/opt | `a`, `b`w → `y` |
| `gemm_nt_bias` | `M`(range) `N` `K` `dtype` `act`/opt | `a`, `b`w, `bias`w, `res`? → `y` |
| `gemm_nt_q` | `M`(range) `N` `K` `group` `dtype` `pb1`/opt `pb2`/opt `split_n`/opt `w_rb`/opt `w_rows`/opt `w_row`/opt | `a`, `a_scale`?, `b`w, `b_scale`w → `y`; `a_sum`?, `b_ref`w? |
| `gemm_nt_q_bias` | `M`(range) `N` `K` `group` `dtype` | `a`, `a_scale`, `b`w, `b_scale`w, `bias`w → `y` |
| `gemm_nt_ggml` | `M`(range) `N` `K` `type` `dtype` | `a`, `w`w → `y` |
| `gemm_nt_q_multi` | `M`(range) `K` `group` `dtype` `N0` `N1`/opt `N2`/opt `N3`/opt `N4`/opt `src0`/opt `src1`/opt `src2`/opt `src3`/opt `src4`/opt | `a0`, `a0_scale`, `a1`?, `a1_scale`?, `a2`?, `a2_scale`?, `b0`w, `b0_scale`w, `b1`w?, `b1_scale`w?, `b2`w?, `b2_scale`w?, `b3`w?, `b3_scale`w?, `b4`w?, `b4_scale`w? → `y0`, `y1`?, `y2`?, `y3`?, `y4`? |
| `lora_shrink` | `M`(range) `K` `R` `S` `group`/opt `dtype` | `a`, `a_scale`?, `slot`, `lora_a` → `t` |
| `lora_expand` | `M`(range) `N` `R` `S` `dtype` | `t`, `slot`, `lora_b`, `scale`, `y`:inout |
| `lora_expand_mm` | `M`(range) `N` `R` `S` `dtype` | `t`, `slot`, `lora_b`, `scale`, `y`:inout |
| `kv_len_trim` | `trim` `max_seqs` | `seqused`, `tail` → `out` |
| `prefetch` | `bytes` `blocks`/opt | `w`w |

## Attention

Paged decode/prefill attention, MLA, sliding-window/ring/sink attention, KV store and host-streamed KV resolve (see `docs/KV-STREAMING.md`).

| op | params | operands |
|---|---|---|
| `attn_paged` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` |
| `attn_paged_anchor_window` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out` (`attn_paged`'s) |
| `attn_paged_sink` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`?, `sinks`w → `out` |
| `attn_paged_rel` | `q_len`(range) `head_dim` `gqa` `block_size`/der `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `prefill_fp8`/opt `d_rel` `extent` | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`?, `r`, `rel_proj`w, `sink` → `out` |
| `attn_dense` | `M`(range) `head_dim` `gqa` `causal` `dtype` `scale`:f64/opt `max_seqlen`/opt `window`/opt `cu_div`/opt `block`/opt `window_right`/opt | `q`, `k`, `v`, `cu_seqlens` → `out` |
| `attn_dense_rope` | `M`(range) `head_dim` `n_head` `rot` `mode` `dtype` `scale`:f64/opt `max_seqlen` | `q`, `k`, `v`, `cos_sin`, `positions`, `cu_seqlens` → `out` |
| `attn_cross` | `M`(range) `head_dim` `gqa` `causal` `dtype` `scale`:f64/opt | `q`, `k`, `v`, `cu_seqlens`, `cu_k` → `out` |
| `attn_na3d` | `M`(range) `head_dim` `kt` `kh` `kw` `dtype` `scale`:f64/opt | `q`, `k`, `v`, `geom` → `out` |
| `attn_local_rel` | `M`(range) `head_dim` `n_head` `left` `right` `softcap`:f64 `cu_div`/opt `dtype` | `q`, `k`, `v`, `relk`, `pds`w, `cu_seqlens` → `out` |
| `sam_attn` | `M`(range) `head_dim` `n_head` `grid_h` `grid_w` `window` `scale`:f64 `dtype` | `q`, `k`, `v`, `cu_seqlens`, `out`, `rel_pos_h`w, `rel_pos_w`w |
| `kv_store` | `M`(range) `head_dim` `n_head_kv` `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt `rope_dim`/opt | `k`, `v`, `slot_mapping`, `kv_cache`:inout |
| `kv_store_fp8ds` | `M`(range) `head_dim` `block_size` | `k`, `v`, `slot_mapping`, `kv_cache`:inout (one K/V head as K e4m3, V e4m3, then an f32 scale per 128 values: 528 bytes at head_dim 256) |
| `rmsnorm_kv_store` | `M`(range) `n` `head_dim` `n_head_kv` `block_size` `kv_dtype` `eps`:f64 `wadd`:f64/opt `dtype` `k_scale`:f64/opt `v_scale`:f64/opt | `x`, `w`w, `y`, `slot_mapping`, `kv_cache`:inout |
| `kv_store_streamed` | `M`(range) `head_dim` `n_head_kv` `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt `rope_dim`/opt | `k`, `v`, `slot_mapping`, `kv_cache`:inout, `res`:inout, `host`:inout, `slot_block`?:inout |
| `rope` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `scale`:f64 `mode` `rotary_dim`/opt `sections`/opt `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt `ladder`/opt `llama3_factor`:f64/opt `llama3_low`:f64/opt `llama3_high`:f64/opt `llama3_orig`:f64/opt `rotary_offset`/opt `inverse`/opt | `qkv`:inout, `positions` |
| `rope_rows` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `scale`:f64 `mode` `rotary_dim`/opt `sections`/opt `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt `ladder`/opt `llama3_factor`:f64/opt `llama3_low`:f64/opt `llama3_high`:f64/opt `llama3_orig`:f64/opt `rotary_offset`/opt `inverse`/opt | `qkv`:inout, `positions` (the same rotation; at 64+ rows and 4+ heads one angle a (token, pair), byte-identical) |
| `rope_table` | `M`(range) `rot` `theta`:f64 `scale`:f64 `dtype` `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt `head_dim`/opt `ladder`/opt | `positions` → `cos_sin` |
| `rope_rows` | `M`(range) `n_head` `head_dim` `rot` `off` `mode` `inverse` `dtype` | `x`:inout, `cos_sin`, `positions` |
| `quant_roundtrip` | `M`(range) `n` `block` `format`:str `scale`:str `dtype` | `x`:inout |
| `rope_rows_roundtrip` | `M`(range) `n_head` `head_dim` `rot` `off` `mode` `inverse` `block` `format`:str `scale`:str `dtype` | `x`:inout, `cos_sin`, `positions` (device-only: rope_rows then quant_roundtrip over n_head * head_dim columns) |
| `rmsnorm_rope_roundtrip` | `M`(range) `n` `eps`:f64 `n_head` `head_dim` `rot` `off` `mode` `inverse` `block` `format`:str `scale`:str `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`, `w`w → `y`; `cos_sin`, `positions` (device-only: rmsnorm, then rope_rows and quant_roundtrip over y; n = n_head * head_dim) |
| `softmax_pool` | `M`(range) `n` `ratio` `dtype` | `stage` → `out`; `page`? |
| `attn_sparse_sink` | `M`(range) `heads` `dim` `window` `ratio` `topk` `scale`:f64 `dtype` `latent_format`/opt | `q`, `window_cache`, `window_bt`, `window_used`, `comp_cache`?, `comp_bt`?, `sel`?, `positions`, `cu_seqlens`, `sinks`w → `out` |
| `index_score` | `M`(range) `heads` `dim` `ratio` `width` `wscale`:f64 `dtype` `row_part`/opt `key_format`/opt | `q`, `w`, `index_cache`, `bt`, `positions`, `cu_seqlens` → `score` |
| `index_candidates` | `M`(range) `width` `block` `topk_blocks` `ratio` | `score`, `positions` → `keep` |
| `index_topk` | `M`(range) `width` `topk` `ratio` `block`/opt | `score`, `keep`?, `positions` → `sel` |
| `entry_store` | `M`(range) `n` `block_size` `dtype` `format`/opt | `x`, `page`, `cache`:inout |
| `token_map` | `M`(range) `n_vocab` | `ids`, `table`w → `mapped` |
| `stream_gate_add` | `M`(range) `n` `hc` `eps`:f64 `gate_eps`:f64 `dtype` | `h`, `k`, `v`, `w`w → `out` |
| `position_scale` | `M`(range) `n` `original` `beta`:f64 `dtype` | `x`:inout, `positions` |
| `embed_attn` | `M`(range) `head_dim` `gqa` `causal` `max_seqlen`/opt `dtype` `scale`:f64/opt | `q`, `k`, `v`, `cu_seqlens` → `out` |
| `ministral_rope` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `dtype` `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt | `qkv`:inout, `pos` |
| `pixtral_rope` | `M`(range) `head_dim` `n_head` `theta`:f64 `dtype` | `qkv`:inout, `coord` |
| `qk_norm_rope` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `eps`:f64 `scale`:f64/opt `mode`/opt `rotary_dim`/opt `wadd`:f64/opt `v_norm`/opt `sections`/opt `comps`/opt | `qkv`:inout, `positions`?, `q_w`w?, `k_w`w? |
| `qkv_norm_rope` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `eps`:f64 `scale`:f64/opt `mode`/opt `rotary_dim`/opt `ladder`/opt `wadd`:f64/opt `q_mult`:f64/opt `v_from_k`/opt `v_norm`/opt `dtype` `yarn_*`:f64/opt | `q`:inout, `k`:inout, `v`:inout, `positions`?, `q_w`w?, `k_w`w? |
| `q_norm_rope` | `M`(range) `head_dim` `n_head` `theta`:f64 `eps`:f64 `scale`:f64/opt `mode`/opt `rotary_dim`/opt `ladder`/opt `wadd`:f64/opt `dtype` | `q`:inout, `positions`, `q_w`w |
| `qkv_norm_rope_kv_store` | `M`(range) `head_dim` `n_head` `n_head_kv` `theta`:f64 `eps`:f64 `scale`:f64/opt `mode`/opt `rotary_dim`/opt `ladder`/opt `wadd`:f64/opt `q_mult`:f64/opt `v_from_k`/opt `dtype` `v_norm`/opt `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt `yarn_*`:f64/opt | `q`:inout, `k`:inout, `v`:inout, `positions`?, `q_w`w?, `k_w`w?, `slot_mapping`, `kv_cache`:inout |
| `attn_paged_gate_quant` | `q_len`(range) `head_dim` `gqa` `block_size` `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt:capacity `group` `act` | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`; `gate` → `q8`, `q8_scale` |
| `attn_paged_gate_had_quant` | `q_len`(range) `head_dim` `gqa` `block_size` `causal` `window` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt:capacity `group` `act` | `q`, `kv_cache`, `block_table`, `seqused`, `k_descale`?, `v_descale`?, `cu_seqlens`? → `out`; `gate` → `q8`, `q8_scale` |
| `qk_norm_rope_gate` | `M` `head_dim` `n_head` `n_head_kv` `rot` `q_dtype` `eps`:f64/opt `wadd`:f64/opt `cs_f32`/opt `pos_i64`/opt `no_norm`/opt | `q_gate`?, `k`, `cos_sin`, `positions`, `q_w`w?, `k_w`w? → `q_out`?, `k_out`, `gate_out`? |
| `qk_norm_rope_gate_kv_store` | `M` `head_dim` `n_head` `n_head_kv` `rot` `q_dtype` `eps`:f64/opt `wadd`:f64/opt `cs_f32`/opt `pos_i64`/opt `no_norm`/opt `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt | `q_gate`?, `k`, `cos_sin`, `positions`, `q_w`w?, `k_w`w? → `q_out`?, `k_out`, `gate_out`?; `v`, `slot_mapping`, `kv_cache`:inout |
| `qk_norm_rope_gate_kv_store_streamed` | `M` `head_dim` `n_head` `n_head_kv` `rot` `q_dtype` `eps`:f64/opt `wadd`:f64/opt `cs_f32`/opt `pos_i64`/opt `no_norm`/opt `block_size` `kv_dtype` `k_scale`:f64/opt `v_scale`:f64/opt | `q_gate`?, `k`, `cos_sin`, `positions`, `q_w`w?, `k_w`w? → `q_out`?, `k_out`, `gate_out`?; `v`, `slot_mapping`, `kv_cache`:inout, `res`:inout, `host`:inout, `slot_block`?:inout |

## Image generation

2D VAE, AdaLN/timestep modulation, patchify/unpatchify and spatial conv/upsample ops for image DiTs.

| op | params | operands |
|---|---|---|
| `ln_mod` | `M`(range) `n` `eps`:f64 `dtype` | `x`, `s`, `cu_seqlens` → `y` |
| `gate_add` | `M`(range) `n` `dtype` `act`/opt | `y`, `g`, `cu_seqlens`, `x`:inout |
| `ln_mod_had_quant_i8g` | `M`(range) `n` `eps`:f64 `group` `gated` `dtype` | `y`?, `g`?, `s`, `cu_seqlens`, `x`:inout → `q`, `scale`, `z`? |
| `timestep_embed` | `M`(range) `n` `scale`:f64 `max_period`:f64 `round`/opt `clamp_min`:f64/opt `curve`/opt `dtype` | `t` → `y`, `table`w? |
| `gather_rows2` | `M`(range) `n` `dtype` | `a`, `b`, `idx` → `y` |
| `table_add` | `M`(range) `n` `L` `dtype` | `x`, `t`w → `y` |
| `mix_rows` | `M`(range) `n` `k` `dtype` | `x`, `w`w → `y` |
| `chan_stats` | `M`(range) `n` `mode` `var`/opt `eps`:f64/opt `dtype` | `x`, `mean`w, `s`w → `y` |
| `seg_groupnorm` | `M`(range) `n` `eps`:f64 `dtype` | `x`, `w`w, `b`w, `cu_seqlens`, `mask`? → `y` (a clip-wide GroupNorm whose statistics leave the masked rows out) |
| `subframe_expand` | `M`(range) `n` `mult` `dtype` | `x`, `w`w → `y` (one encoder row's `mult` subframes, each the row's projection plus its own learned embedding) |
| `lane_gather` | `M`(range) `n` `stride` `dtype` | `src`, `lane`, `cu_seqlens` → `y` |
| `lane_store` | `M`(range) `n` `stride` `dtype` | `src`, `lane`, `dst`:inout |
| `randn_lanes` | `M`(range) `n` `stride` `dtype` | `flags`, `seed`, `lane`, `cu_seqlens`, `dst`:inout, `sigma`?, `inp_lat`? |
| `flow_euler` | `M`(range) `n` `stride` `dtype` `renorm`/opt | `v`, `sigma`, `sigma_next`, `cfg`, `pair`, `lane`, `flags`, `seed`, `cu_seqlens`, `inp_lat`?, `inp_mask`?, `state`:inout, `preview`:inout? |
| `flow_sampler` | `M`(range) `n` `stride` `dtype` | `v`, `sigma`, `sigma_next`, `sigma_prev`, `sigma_prev2`, `cfg`, `pair`, `lane`, `flags`, `seed`, `sampler`, `step`, `cu_seqlens`, `state`:inout, `hist`:inout, `preview`:inout? |
| `kd_input` | `M`(range) `n` `stride` `dtype` | `sigma`, `pair`, `lane`, `flags`, `seed`, `cu_seqlens`, `state`:inout → `y` |
| `kd_step` | `M`(range) `n` `stride` `pred` `dtype` | `out`, `sigma`, `sigma_next`, `sigma_prev`, `cfg`, `pair`, `lane`, `flags`, `seed`, `sampler`, `step`, `cu_seqlens`, `state`:inout, `hist`:inout, `preview`:inout? |
| `chan_affine` | `M`(range) `n` `mul` `add` `mode` `dtype` `round`/opt | `x` → `y` |
| `conv2d_nhwc` | `M`(range) `cin` `cout` `k` `stride` `pad` `up` `dtype` | `x`, `w`w, `b`w → `y` |
| `im2col_nhwc` | `M`(range) `cin` `k` `stride` `pad` `up` `dtype` `dil`/opt | `x` → `y` |
| `max_pool_nhwc` | `M`(range) `cin` `k` `stride` `dtype` | `x` → `y` (torch's ceil-mode max pool, no padding) |
| `pixel_unshuffle` | `M`(range) `C` `r` `dtype` | `x` → `y` |
| `pixel_shuffle` | `M`(range) `C` `r` `dtype` | `x`, `res`? → `y` |
| `conv2d_dw` | `M`(range) `n` `width` `k` `act` `dtype` | `x`, `w`w, `b`w?, `g`? → `y` (depthwise k x k over row-held pixels, then act and gate) |
| `wavelet_blur` | `M`(range) `n` `dtype` | `x`, `geom` → `y` (a dilated 3 x 3 binomial blur of each frame, edges replicated) |
| `attn_swin` | `M`(range) `head_dim` `n_head` `width` `win_h` `win_w` `shift_h` `shift_w` `scale`:f64 `dtype` | `q`, `k`, `v`, `bias`w → `out` (shifted-window attention, position-bias table, Swin masks) |
| `attn_xca_map` | `M`(range) `head_dim` `n_head` `dtype` | `q`, `k`, `temp`w → `A` (channel attention's map, f32) |
| `attn_xca_apply` | `M`(range) `head_dim` `n_head` `dtype` | `A`, `v` → `out` |
| `gate_mix` | `M`(range) `n` `dtype` | `a`, `gc`, `b`, `gr` → `y` (a gc[col] + b gr[row]) |
| `l2norm_chan` | `M`(range) `n` `act` `dtype` `round_length`/opt | `x`, `gamma`w → `y` |
| `d2s_add` | `M`(range) `cin` `cout` `ft` `dtype` | `x`, `y`:inout |
| `s2d_avg_add` | `M`(range) `cin` `cout` `ft` `dtype` | `x`, `y`:inout |
| `to_rgba8` | `M`(range) `n` `dtype` | `x` → `y` |
| `gelu_tanh` | `M`(range) `n` `dtype` | `x` → `y` |
| `scatter_add_rows` | `M`(range) `n` `dtype` | `v`, `idx`, `x`:inout |
| `attn_prefix_self` | `q_len` `head_dim` `gqa` `block_size`/der `causal` `q_dtype` `kv_dtype` `scale`:f64/opt `max_ctx`/opt `n_head`/opt `max_seqs`/opt `qk`/opt `pv`/opt | `q`, `k`, `v`, `kv_cache`?, `block_table`?, `seqused`?, `cu_seqlens`, `k_descale`?, `v_descale`?, `k_i8`?, `k_scale`? → `out`, `v_scale`? |

## Audio generation

1D conv/Snake/vocoder/mel/codebook ops for TTS, ASR and music generation.

| op | params | operands |
|---|---|---|
| `conv1d` | `M`(range) `cin` `cout` `k` `dil` `act`/opt `dtype` `causal`/opt `stride`/opt `pad`/opt `cu_div`/opt | `x`, `w`w, `cu_seqlens`, `res`? → `y`; `b`w? |
| `conv_t1d` | `M`(range) `cin` `cout` `stride` `dtype` `pad`/opt `k`/opt | `x`, `w`w, `b`w, `cu_seqlens` → `y` |
| `snake` | `M`(range) `n` `dtype` `log`/opt | `x`, `alpha`w → `y`; `beta`w? |
| `snake_aa` | `M`(range) `n` `ratio` `k` `log`/opt `dtype` | `x`, `alpha`w, `beta`w, `f_up`w, `f_down`w, `cu_seqlens` → `y` |
| `cfg_topk_sample` | `M`(range) `n_vocab` `k` `rep` `cond_k`/opt `cfg`:f64 `temp`:f64/opt `stream` `dtype` `sup_lo`/opt `sup_hi`/opt `penalty`:f64/opt `top_p`:f64/opt | `logits`, `seed`, `frame` → `ids`; `cfg`?, `lane`?, `hist`:inout? |
| `rvq_embed` | `M`(range) `n_embd` `n_codes` `vocab` `off0` `scale`:f64 `dtype` `round`/opt `clamp`/opt | `codes`, `t0`w, `t1`w → `y` |
| `vq_encode` | `M`(range) `n` `dim` `bins` `dtype` | `x`:inout, `in_w`w, `in_b`w, `cb`w, `out_w`w, `out_b`w → `codes` |
| `vq_euclidean` | `M`(range) `n` `bins` `dtype` | `x`:inout, `cb`w → `codes` |
| `elu` | `M`(range) `n` `dtype` | `x` → `y` |
| `frame_mix_store` | `M`(range) `n_embd` `L` `stride` `rep`/opt `dtype` | `hid`, `logits`w, `scale`w, `lane`, `frame`, `status`, `dst`:inout |
| `end_status` | `M`(range) `end` `rep` | `ids`, `lane`, `status`:inout |
| `stop_status` | `M`(range) `min_frame` `cap` | `logits`, `lane`, `frame`, `pos`, `ended`:inout, `status`:inout |
| `spec_polar` | `M`(range) `n` `dtype` `clip`:f64 | `x` → `y` |
| `irfft` | `M`(range) `n_fft` | `x`, `w`w → `y` |
| `istft_ola` | `M`(range) `n_fft` `hop` `lead` | `frames`, `w`w → `y` |
| `kaldi_fbank` | `M`(range) `frame` `shift` `bins` `n_mel` `cmn`/opt `dtype` | `x`, `basis`w, `mel`w → `y` |
| `gauss_sample` | `M`(range) `n` `stream` `min_std`:f64 `dtype` | `x`, `seed` → `y` |
| `ras_pick` | `M`(range) `win` `lo` `hi` `rep`/opt `clear`/opt | `first`, `alt`, `lane`, `hist`:inout → `ids` |
| `frame_store` | `M`(range) `n_codes` `stride` `rep`/opt `skip`/opt | `codes`, `lane`, `frame`, `status`, `dst`:inout |
| `resample_nearest` | `M`(range) `n` `dtype` | `x` → `y` |
| `fourier_embed` | `M`(range) `n` `round`/opt `dtype` | `t`, `w`w → `y` |
| `win_input` | `M`(range) `n_lat` `n_zero` `n_cond` `stride` `dtype` | `lat`, `cond`, `lat_cu`, `win_lane`, `pair` → `y` |
| `win_prep` | `M`(range) `n` `stride` `ov` `dtype` | `flags`, `t`, `seed`, `win_index`, `win_lane`, `pair`, `lat_cu`, `prev`, `noise`:inout, `lat`:inout |
| `win_finish` | `M`(range) `n` `n_cond` `stride` `ov` `dtype` | `flags`, `pair`, `win_lane`, `lat_cu`, `cond`, `lat`:inout, `prev`:inout, `prev_cond`:inout |
| `chan_split` | `M`(range) `n` `parts` `dtype` | `x` → `y` |
| `interleave2` | `M`(range) `dtype` | `a`, `b` → `y` |
| `iota` | `M`(range) `start` `step` `period`/opt | → `y` |
| `fsq_tanh_round` | `M`(range) `n` `scale`:f64 `dtype` | `x` → `y` |
| `cfg_zero_euler` | `M`(range) `n` `dtype` | `x`, `vel`, `cfg`, `dt`w → `y` |
| `cu_repeat` | `M`(range) `mult` | `len` → `y` |
| `int_affine` | `M`(range) `src` `mul` `add` | `x` → `y` |
| `sub_i32` | `M`(range) | `x`, `s` → `y` |

## Video generation

3D VAE, tiled encoding, latent upscaler and video sparse attention ops. `vsa_select` keeps each video query tile's top k tiles (`sparsity`, MiniMax-H3's VSA) or its top-CDF tiles unioned with a sliding-tile window (`cdf` and `sta_*`, Kandinsky's NABLA); `attn_vsa` without `sparsity` reads rows of any length, padded with -1.

| op | params | operands |
|---|---|---|
| `rms_mod` | `M`(range) `n` `eps`:f64 `gated`/opt `dtype` `wadd`:f64/opt `norm_once`/opt `norm`/opt | `y`?, `g`?, `s`, `w`w?, `cu_seqlens`, `x`:inout → `z`, `colmap`? |
| `rms_mod_quant_i8` | `M`(range) `n` `eps`:f64 `group` `gated` `dtype` `wadd`:f64/opt `norm_once`/opt `norm`/opt | `y`?, `g`?, `s`, `w`w?, `cu_seqlens`, `x`:inout → `q`, `scale`, `z`?, `colmap`? |
| `rms_mod_had_quant_i8g` | `M`(range) `n` `eps`:f64 `group` `gated` `dtype` `wadd`:f64/opt `norm_once`/opt `norm`/opt | `y`?, `g`?, `s`, `w`w?, `cu_seqlens`, `x`:inout → `q`, `scale`, `z`?, `colmap`? |
| `flow_x0_step` | `M`(range) `n` `dtype` | `v`, `t`, `sigma`, `sigma_next`, `x`:inout |
| `flow_res_multistep` | `M`(range) `n` `dtype` | `v`, `x0`:inout, `sigma`, `r`, `hb1`, `hb2`, `order`, `x`:inout |
| `patch_unfold` | `M`(range) `C` `pt` `ph` `pw` `mul` `add` `dtype` | `x`, `geom` → `y` |
| `vtile_gather` | `M`(range) `n` `tile` `overlap` `frames` `period` `n_reg` `dtype` | `x`, `reg`w, `geom` → `y` |
| `vtile_stitch` | `M`(range) `tile` `overlap` `scale` `pt` `skip` `keep` `blend` `period` `mean` `std` | `x`, `geom`, `prev`:inout → `y` |
| `vtile_plan` | `M`(range) `tile` `overlap` `ratio` | `geom` → `y` |
| `vtile_crop` | `M`(range) `tile` `overlap` `ratio` `dtype` | `x`, `geom` → `y` |
| `vtile_join` | `M`(range) `tile` `overlap` `n` `dtype` | `x`, `geom` → `y` |
| `grid_pos3` | `M`(range) `T` `H` `W` `period` `scale`:f64 | → `y` |
| `vsa_select` | `M`(range) `head_dim` `tile_t` `tile_h` `tile_w` `patch` `sparsity`:f64/opt `scale`:f64/opt `cdf`:f64/opt `sta_t`/opt `sta_h`/opt `sta_w`/opt | `q`, `k`, `v`?, `segs`, `geom` → `sel`, `coarse`? |
| `attn_vsa` | `M`(range) `head_dim` `tile_t` `tile_h` `tile_w` `patch` `sparsity`:f64/opt `scale`:f64/opt `qk`/opt `pv`/opt | `q`, `k`, `v`, `segs`, `geom`, `sel`, `coarse`?, `gate`? → `out`, `k_i8`?, `k_scale`?, `v_scale`? |
| `conv3d_ndhwc` | `M`(range) `cin` `cout` `k` `kt` `dtype` `stride`/opt `stride_t`/opt `causal`/opt `pad`/opt `reflect`/opt `tpad`/opt `tpre`/opt | `x`, `w`w, `b`w, `geom`, `res`? → `y` |
| `attn_block_select` | `M`(range) `heads` `head_dim` `grid_h` `grid_w` `radius` `topk` | `q`, `k`, `geom?` → `p`, `mask` |
| `attn_block_sparse` | `M`(range) `heads` `head_dim` `block` `dtype` | `q`, `k`, `v`, `mask`? → `out` |
| `group_norm` | `M`(range) `n` `groups` `eps`:f64 `act` `dtype` | `x`, `w`w, `b`w, `mod`?, `stats`:inout → `y` |
| `tconv_dw` | `M`(range) `n` `k` `dtype` | `x`, `w`w, `b`w, `geom` → `y` |
| `resize_bilinear` | `M`(range) `n` `dtype` | `x`, `geom` → `y` |
| `patch_fold` | `M`(range) `C` `pt` `ph` `pw` `mul` `add` `dtype` | `x`, `geom` → `y` |
| `flow_renoise` | `M`(range) `n` `stream` `dtype` | `sigma`, `seed`, `x`:inout |
| `cond_aug` | `M`(range) `n` `stream` `aug`:f64 `dtype` | `seed`, `x`:inout |

## Shape generation

3D mesh/shape generation ops (Hunyuan3D-2).

| op | params | operands |
|---|---|---|
| `point_fourier` | `M`(range) `n` `freqs` `pi`/opt `dtype` | `x` → `y` |

## LTX-2

Fractional-coordinate RoPE and audio-video cross-attention/modulation ops for LTX-2.5.

| op | params | operands |
|---|---|---|
| `rope_split` | `M`(range) `n_head` `head_dim` `dim` `n_dims` `theta`:f64 `max` `head0`/opt `dtype` | `x`:inout, `positions` |
| `head_gate` | `M`(range) `n_head` `head_dim` `dtype` | `g`, `x`:inout |
| `ltx_guide` | `M`(range) `n` `dtype` | `vc`, `vu`?, `vs`?, `vm`?, `scales`, `sched`, `stats`:inout, `x`:inout |
| `pixel_norm` | `M`(range) `n` `eps`:f64 `form` `act`/opt `ileave`/opt `dtype` `mult`:f64/opt | `x` → `y` |
| `d2s3d` | `M`(range) `C` `st` `sh` `sw` `drop`/opt `dtype` | `x`, `geom` → `y` |
| `s2d3d` | `M`(range) `C` `st` `sh` `sw` `tpre`/opt `group`/opt `mode` `add`/opt `dtype` | `x`, `geom`, `y`:inout |
| `pix_patch` | `M`(range) `p` `C` `order`/opt `dtype` | `x` → `y` |
| `stft_logmel` | `M`(range) `hop` `nfft` `n_mel` `ch` `dtype` | `x`, `basis`w, `mel`w → `y` |
| `bwe_up` | `M`(range) `ratio` `ch` `dtype` | `x`, `res` → `y` |
| `vol_index` | `M`(range) | `geom` → `y` |
| `tile_grid` | `M`(range) `tile` `stride` `rule`/opt `min`/opt `tile_t`/opt `stride_t`/opt `min_t`/opt `tail`/opt | `geom` → `y` |
| `tile_crop` | `M`(range) `C` `dtype` | `x`, `geom`, `box` → `y` |
| `tile_stitch` | `M`(range) `tile` `stride` `rule`/opt `min`/opt `tile_t`/opt `stride_t`/opt `min_t`/opt `scale` `scale_t`/opt `p` `C` `order`/opt `dtype` | `x`, `geom`, `first` → `y` |

## Mixture of experts

Router selection, token/expert dispatch, grouped GEMMs, scatter/gather and heat tracking (see `docs/MOE-W4.md`, `docs/IQR.md`).

| op | params | operands |
|---|---|---|
| `router_topk` | `M`(range) `n_expert` `top_k` `norm` `dtype` | `logits` → `expert_ids`, `expert_w` |
| `moe_scatter` | `M`(range) `n_expert` `top_k` `expert_base`/opt `protect`:str/opt | `expert_ids` → `sorted_tok`, `expert_offset`, `expert_count` |
| `router_topk_scatter` | `M`(range) `n_expert` `n_local`/opt `top_k` `norm` `dtype` `expert_base`/opt `protect`:str/opt | `logits` → `expert_ids`, `expert_w`, `sorted_tok`, `expert_offset`, `expert_count` |
| `router_gemm_topk_scatter` | `M`(range) `K` `n_expert` `n_local`/opt `top_k` `norm` `dtype` `expert_base`/opt `protect`:str/opt | `a`, `b`w, `gate_b`w? → `logits`, `expert_ids`, `expert_w`, `sorted_tok`, `expert_offset`, `expert_count`, `gate`? |
| `moe_gemm` | `M`(range) `N` `K` `n_expert` `top_k` `a_order` `dtype` | `a`, `w`wt, `sorted_tok`, `expert_offset` → `y` |
| `moe_gemm_ggml` | `M`(range) `N` `K` `n_expert` `top_k` `a_order` `type` `dtype` | `a`, `w`wt, `sorted_tok`, `expert_offset` → `y` |
| `router_sigmoid_topk` | `M`(range) `n_expert` `top_k` `norm` `route_scale`:f64 `dtype` `logit_bias`/opt | `logits`, `bias`w → `ids`, `weights` |
| `router_scored_topk` | `M`(range) `n_expert` `top_k` `norm` `route_scale`:f64 `score`:str `dtype` | `logits`, `bias`w → `ids`, `weights` |
| `router_sigmoid_group_topk` | `M`(range) `n_expert` `top_k` `n_group` `topk_group` `norm` `route_scale`:f64 `dtype` | `logits`, `bias`w → `ids`, `weights` |
| `router_sigmoid_group_topk_scatter` | `M`(range) `n_expert` `n_local`/opt `top_k` `n_group` `topk_group` `norm` `route_scale`:f64 `dtype` `expert_base`/opt `protect`:str/opt | `logits`, `bias`w → `ids`, `weights`, `sorted_tok`, `expert_offset`, `expert_count`, `gate`?, `inverse`? |
| `router_ernie_topk` | `M`(range) `n_expert` `top_k` `norm` `dtype` | `logits`, `bias`w, `scale`w → `ids`, `weights` |
| `router_ernie_topk_scatter` | `M`(range) `n_expert` `n_local`/opt `top_k` `norm` `dtype` `expert_base`/opt `protect`:str/opt | `logits`, `bias`w, `scale`w → `ids`, `weights`, `sorted_tok`, `expert_offset`, `expert_count`, `inverse`? |
| `router_sigmoid_topk_scatter` | `M`(range) `n_expert` `n_local`/opt `top_k` `norm` `route_scale`:f64 `dtype` `expert_base`/opt `protect`:str/opt `logit_bias`/opt | `logits`, `bias`w → `ids`, `weights`, `sorted_tok`, `expert_offset`, `expert_count`, `gate`?, `inverse`? |
| `router_sigmoid_gemm_topk_scatter` | `M`(range) `K` `n_expert` `n_local`/opt `top_k` `norm` `route_scale`:f64 `dtype` `expert_base`/opt `protect`:str/opt `logit_bias`/opt | `a`, `b`w, `bias`w? → `logits`, `ids`, `weights`, `sorted_tok`, `expert_offset`, `expert_count`, `inverse`? |
| `moe_scatter_inv` | `M`(range) `n_expert` `top_k` `expert_base`/opt `protect`:str/opt | `expert_ids` → `sorted_tok`, `expert_offset`, `expert_count`, `inverse` |
| `moe_gather_inv` | `M`(range) `n` `top_k` `dtype` `act`:str/opt | `y_expert`, `expert_w`, `inverse`, `shared`?, `shared_gate`? → `y` |
| `moe_gather` | `M`(range) `n` `top_k` `dtype` `act`:str/opt | `y_expert`, `expert_w`, `sorted_tok`, `shared`?, `shared_gate`? → `y` |
| `moe_bias_add` | `M`(range) `N` `n_expert` `top_k` `dtype` | `y`:inout, `bias`w, `expert_offset` |
| `row_topk` | `M`(range) `N` `R` `vocab_off`/opt `dtype` | `x` → `idx`, `val`, `pairs`? |
| `row_topk_merge` | `M` `R` `world_size` `dtype` | `gathered` → `idx`, `val` |
| `pair_argmax` | `M`(range) `n` `dtype` | `pairs` → `idx`, `val`? |
| `logit_rerank` | `M`(range) `R` `n_vocab` `n_embd` `vocab_off`/opt `dtype` | `x`, `head`w, `idx_in` → `idx`, `val`, `pairs`? |
| `moe_gemm_q` | `M`(range) `N` `K` `n_expert` `top_k` `group` `a_order` `dtype` `N_odd`/opt `K_odd`/opt `parts`/opt `a_group`/opt `dot_wide`/opt `no_zero_tail`/opt | `a`, `a_scale`?, `w`wt, `w_scale`wt, `sorted_tok`, `expert_offset`, `w_odd`wt, `w_odd_scale`wt → `y`, `split`? |
| `moe_gemm_q_mod4` | `M`(range) `N` `K` `n_expert` `top_k` `group` `a_order` `dtype` `N_1`/opt `K_1`/opt `N_2`/opt `K_2`/opt `N_3`/opt `K_3`/opt `parts`/opt `a_group`/opt `dot_wide`/opt | `a`, `a_scale`?, `w`wt, `w_scale`wt, `sorted_tok`, `expert_offset`, `w_1`wt, `w_1_scale`wt, `w_2`wt, `w_2_scale`wt, `w_3`wt, `w_3_scale`wt → `y`, `split`? |
| `moe_gemm_q_relu2_fp8` | `M`(range) `N` `K` `n_expert` `top_k` `group` `a_order` `dtype` `N_odd`/opt `K_odd`/opt `parts`/opt `a_group`/opt `dot_wide`/opt `no_zero_tail`/opt `limit`:f64 `round`/opt `out_group`/opt `ue8m0`/opt | `a`, `a_scale`?, `w`wt, `w_scale`wt, `sorted_tok`, `expert_offset`, `w_odd`wt, `w_odd_scale`wt → `q`, `q_scale`, `split`? |
| `moe_gemm_q_sparse6` | `M`(range) `N` `K` `n_expert` `top_k` `group` `a_order` `dtype` `parts`/opt `a_group`/opt `skip_mod6` | `a`, `a_scale`?, `w`wt, `w_scale`wt, `sorted_tok`, `expert_offset` → `y`, `split`? |
| `scale_rows` | `M`(range) `n` `act` `dtype` (`act`: `none`, `sigmoid`, `softplus`, applied to the row scalar) | `x`, `s`, `add`? → `y` |

## Linear attention (gated delta net)

Short causal convolution, recurrent/chunked delta-net state update and checkpoint replay (see `docs/TP3.md`).

| op | params | operands |
|---|---|---|
| `kda_update` | `M`(range) `heads` `head_k` `head_v` `lower_bound`:f64 `scale`:f64 `l2_eps`:f64 `mode` `dtype` `state_form`/opt `state_fp16`/opt | `q`, `k`, `v`, `a`, `b`, `A_log`w, `dt_bias`w, `state`:inout, `state_idx`, `cu`, `num_accepted`?, `has_init`? → `o` |
| `gdp_update` | `M`(range) `heads` `head_k` `head_v` `householder` `scale`:f64 `l2_eps`:f64 `mode` `dtype` `state_form`/opt `norm_eps`:f64/opt | `q`, `k`, `v`, `a`?, `b`?, `A_log`w, `dt_bias`w, `state`:inout, `state_idx`, `cu`, `num_accepted`?, `has_init`? → `o`, `conv_w`w?, `conv_state`:inout?, `conv_idx`?, `in_x`?, `ab_w`w?, `z_gate`?, `o_norm_w`w?, `o_q`?, `o_scale`? (NemoChonk's gated DeltaProduct a token at a time with optional fused conv, a/b projection, and gated RMSNorm + FWHT128 int8 quant) |
| `gdp_chunk` | `M`(range) `heads` `head_k` `head_v` `householder` `chunk`/opt `scale`:f64 `l2_eps`:f64 `dtype` | `q`, `k`, `v`, `a`, `b`, `A_log`w, `dt_bias`w, `state`:inout, `state_idx`, `cu`, `has_init`? → `o` (the same over prefill rows in the chunked WY form, `chunk` steps a block, default 64) |
| `rda_v_scale` | `M`(range) `heads` `head_v` `dtype` | `v`, `beta`, `delta` → `o` |
| `ssd_update` | `M`(range) `heads` `head_dim` `d_state` `groups` `mode` `dtype` `state_form`/opt | `x`, `B`, `C`, `dt`, `A_log`w, `dt_bias`w, `D`w, `state`:inout, `state_idx`, `cu`, `num_accepted`?, `has_init`? → `o` |
| `gdn_conv_prep` | `M`(range) `head_k` `head_v` `chunk`/der `conv_width` `l2_eps`:f64/opt `softplus_thr`:f64/opt | `x`, `w`w, `b`w?, `A_log`w, `dt_bias`w, `conv_state`:inout, `cu`, `a`?, `b_gate`?, `cache_idx`?, `has_init`? → `q`,`k`,`v`,`g`,`beta` |
| `gdn_conv_update` | `q_len`(range) `head_k` `head_v` `conv_width` `max_query_len`/opt | `x`, `w`w, `b`w?, `conv_state`:inout, `state_idx`, `num_accepted`, `cu` → `q`,`k`,`v` |
| `gdn_kkt_solve` | `M`(range) `head_k` `chunk`/der | `k`, `beta`, `g`, `cu` → `A` |
| `gdn_chunk_scan` | `M`(range) `head_k` `head_v` `chunk`/der `scale`:f64/opt `state_fp16`/opt | `q`,`k`,`v`,`A`,`g`,`beta`,`h0`?,`cu` → `o`, `ht`?; `state_idx`? |
| `gdn_recurrent_update` | `q_len`(range) `head_k` `head_v` `n_head_v`/opt `scale`:f64/opt `eps`:f64/opt `l2_eps`:f64/opt `softplus_thr`:f64/opt `act`:str/opt `state_fp16`/opt `state_form`:str/opt | `q`,`k`,`v`,`a`,`b`,`A_log`w,`dt_bias`w,`state`:inout,`state_idx`,`num_accepted`,`cu`,`z`?,`norm_w`w? → `o`,`o_q`?,`o_scale`? |
| `gdn_conv_recurrent_update` | `q_len`(range) `head_k` `head_v` `conv_width` `n_head_v`/opt `scale`:f64/opt `eps`:f64/opt `l2_eps`:f64/opt `softplus_thr`:f64/opt `act`:str/opt `state_fp16`/opt `state_form`:str/opt | `x`, `conv_w`w, `conv_b`w?, `conv_state`:inout, `conv_idx`, `a`,`b`,`A_log`w,`dt_bias`w,`state`:inout,`state_idx`,`num_accepted`,`cu`,`z`,`norm_w`w → `o`,`o_q`?,`o_scale`? |
| `gdn_conv_recurrent_update_had` | `q_len`(range) `head_k` `head_v` `conv_width` `n_head_v`/opt `scale`:f64/opt `eps`:f64/opt `l2_eps`:f64/opt `softplus_thr`:f64/opt `act`:str/opt `state_fp16`/opt `state_form`:str/opt `group`/opt | `x`, `conv_w`w, `conv_b`w?, `conv_state`:inout, `conv_idx`, `a`,`b`,`A_log`w,`dt_bias`w,`state`:inout,`state_idx`,`num_accepted`,`cu`,`z`,`norm_w`w → `o`,`o_q`,`o_scale` |
| `gdn_conv_update_tree` | as `gdn_conv_update` | as `gdn_conv_update`; `spec_parent` |
| `gdn_recurrent_update_tree` | as `gdn_recurrent_update` | as `gdn_recurrent_update`; `spec_parent` |
| `gdn_conv_recurrent_update_tree` | as `gdn_conv_recurrent_update` | as `gdn_conv_recurrent_update`; `spec_parent` |
| `gdn_gated_rmsnorm` | `M`(range) `channels` `eps`:f64 `act`:str | `x`, `z`, `w`w → `o` |
| `gdp_conv_step` | `M`(range) `channels` `width` `seqs` `dtype` | `x`, `w`w, `state`:inout, `cu`, `slots`, `pos` → `y` |
| `gdp_recurrence` | `M`(range) `n_heads` `k_dim` `v_dim` `num_householder` `seqs` `has_lower_bound`/opt `lower_bound`:f64/opt `dtype` `state_form`:str/opt | `q`, `k`, `v`, `a`, `b`, `A_log`w, `dt_bias`w, `state`:inout, `cu`, `slots`, `pos` → `o`; `num_accepted`? |
| `gdp_rmsnorm_gated` | `M`(range) `n_heads` `head_dim` `eps`:f64 `dtype` | `o`, `z`, `w`w → `y` |

## Collectives

Tensor-parallel all-reduce (exact and lossy `wht6`), all-gather, reduce-scatter and weight prefetch (see `docs/TP3.md`).

| op | params | operands |
|---|---|---|
| `all_reduce` | `world_size` `numel`(range) `dtype` `exact` `min_bytes`/opt `hops`/opt `overlap`/opt | `x`:inout, `y`:out? |
| `all_gather` | `world_size` `numel` `dtype` `row`/opt | `x` → `y` |
| `ar_rmsnorm_quant_fp8` | `M` `n` `eps`:f64 `group` `world_size` `dtype` `wadd`:f64/opt `wire`/opt | `x`:inout, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `ar_rmsnorm` | `M` `n` `eps`:f64 `world_size` `dtype` `wadd`:f64/opt | `x`:inout, `residual`:inout?, `w`w → `y` |
| `ar_sandwich_rmsnorm` | `M` `n` `eps`:f64 `world_size` `dtype` `wadd`:f64/opt | `x`:inout, `residual`:inout?, `w`w → `y`; `w_post`w?, `scalar`w? |
| `ar_rmsnorm_had_quant_i8g` | `M` `n` `eps`:f64 `group` `world_size` `dtype` `wadd`:f64/opt `wire`/opt `overlap`/opt | `x`:inout, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `ar_rmsnorm_post_had_quant_i8g` | `M` `n` `eps`:f64 `post_eps`:f64 `group` `world_size` `dtype` `wadd`:f64/opt `wire`/opt `sp`/opt | `x`:inout, `residual`:inout, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w |
| `ar_rmsnorm_quant_i8` | `M` `n` `eps`:f64 `world_size` `dtype` `wadd`:f64/opt `sp`/opt | `x`:inout, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w?, `scalar`w? |
| `ar_rmsnorm_quant_i8g` | `M` `n` `eps`:f64 `world_size` `dtype` `wadd`:f64/opt | `x`:inout, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`?; `w_post`w?, `scalar`w? |
| `ar_hc_write` | `M`(range) `n` `hc` `world_size` `dtype` `wire`/opt | `y`:inout, `inj`, `h`:inout |
| `ar_gather_hc_write` | `M`(range) `n` `hc` `top_k` `world_size` `dtype` `act`/opt `wire`/opt | `y_expert`, `expert_w`, `sorted_tok`, `shared`?, `shared_gate`?, `y`:inout, `inj`, `h`:inout |
| `ar_ln_had_quant_i8` | `M` `n` `eps`:f64 `group` `world_size` `dtype` `wadd`:f64/opt `wire`/opt | `x`, `residual`:inout?, `w`w → `q`, `scale`, `out_bf16`? |
| `gdn_gated_norm_had_quant_i8` | `M` `n` `head_dim` `group` `eps`:f64 `dtype` `zgrp`/opt `zblk`/opt | `x`, `z`, `w`w → `q`, `scale` |

## Vocabulary edges

Token/n-gram/PLE embeddings, tied/sharded LM heads and vocab-parallel logit reductions.

| op | params | operands |
|---|---|---|
| `embed_lookup` | `M`(range) `n_embd` `n_vocab` `dtype` `vocab_offset`/opt `wscale`:f64/opt `mult`:f64/opt | `tokens`, `wte`w → `x` |
| `embed_lookup_planes` | `M`(range) `n_embd` `n_vocab` `group` `dtype` `vocab_offset`/opt `mult`:f64/opt | `tokens`, `codes`w, `scale`w, `table`w? → `x` |
| `embed_lookup_q` | `M`(range) `n_embd` `n_vocab` `dtype` `vocab_offset`/opt `wscale`:f64/opt | `tokens`, `wte`w, `scale`w? → `x`, `ahead`? |
| `logits_gemm` | `M`(range) `n_vocab` `n_embd` `dtype` | `x`, `lm_head`w → `logits` |
| `logits_gemm_vocab` | `M`(range) `n_vocab` `n_embd` `dtype` `vocab_offset` `rows0` `rows1`/opt `rows2`/opt `rows3`/opt | `x`, `w0`w, `s0`w, `ids0`w, `w1`w?, `s1`w?, `ids1`w?, `w2`w?, `s2`w?, `ids2`w?, `w3`w?, `s3`w?, `ids3`w?, `vrow`w → `logits` |
| `logits_gemm_ggml` | `M`(range) `n_vocab` `n_embd` `type` `dtype` | `x`, `lm_head`w → `logits` |
| `embed_lookup_ggml` | `M`(range) `n_embd` `n_vocab` `type` `dtype` `vocab_offset`/opt `mult`:f64/opt | `tokens`, `wte`w → `x` |
| `ngram_ids` | `M`(range) `heads` `ngram` `eos` | `tok`, `state`:inout, `cu`, `mult`w, `vocab_sizes`w, `offsets`w, `cache_idx`?, `has_init`?, `num_accepted`? → `ids`, `ahead_ids`? |
| `ngram_hint` | `M`(range) `heads` `ngram` `eos` `hist` | `tok`, `pos`, `cu`, `mult`w, `vocab_sizes`w, `offsets`w, `cache_idx`?, `tail`:inout → `ids` |
| `ple_gate` | `M`(range) `n` `hc` `eps`:f64 `dtype` `wadd`:f64/opt `gate_eps`:f64/opt | `k`, `q`, `v`, `w_key`w, `w_query`w, `w_conv`w → `gv`, `gvn` |
| `ple_conv` | `M`(range) `n` `width` `dilation` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `resid`?, `cache_idx`?, `has_init`?, `num_accepted`? → `y` |
| `ple_conv_bias` | `M`(range) `n` `width` `dilation` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `resid`?, `cache_idx`?, `has_init`?, `num_accepted`?, `b`w → `y` |
| `causal_conv1d` | `M`(range) `n` `width` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `cache_idx`?, `has_init`?, `num_accepted`? → `y` |
| `sconv_res` | `M`(range) `n` `width` `heads` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `dyn`?, `cache_idx`?, `has_init`?, `num_accepted`? → `y` |
| `l2_clip` | `M` `n` `group` `threshold`:f64 `dtype` `floor`:f64/opt `alpha`:f64/opt | `x`, `w`w?, `positions`? → `y` |
| `gather_rows` | `M`(range) `n` `dtype` | `x`, `idx` → `y` |
| `scatter_rows` | `M`(range) `n` `dtype` | `v`, `idx`, `x`:inout |
| `disk` | the container's mapping | libavx's host kernel |
| `ram`, libr4d loaded | a pinned copy every card maps at its host address | libr4d's device kernel, over the link |
| `ram`, no device kernel | a locked copy (`core/format/table_copy.h`) | libavx's host kernel |
| `vram` | the card, every rank holding all of it | libr4d's device kernel |

## Sampling

Temperature/top-k/top-p/min-p filtering, GBNF grammar masking, penalties and multinomial/argmax draws.

| op | params | operands |
|---|---|---|
| `sample_penalties` | `M`(range) `n_vocab` `vocab_off`/opt | `logits`:inout, `params`, `history` |
| `sample_temp` | `M`(range) `n_vocab` | `logits`:inout, `params` |
| `sample_topk` | `M`(range) `n_vocab` `vocab_off`/opt | `logits`, `params` → `cand_idx`, `cand_val`, `pairs`? |
| `sample_topp` | `M`(range) `n_cand` | `cand_idx`:inout, `cand_val`:inout, `params` |
| `sample_minp` | `M`(range) `n_cand` | `cand_idx`:inout, `cand_val`:inout, `params` |
| `sample_mask` | `M`(range) `n_vocab` | `logits`:inout, `params`, `bitmask` |
| `sample_logit_bias` | `M`(range) `n_vocab` | `logits`:inout, `cols`, `boosts` |
| `sample_pick` | `M`(range) `n_cand` | `cand_idx`, `cand_val`, `params` → `token` |
| `sample_argmax` | `M`(range) `n_vocab` | `logits`, `params` → `token` |
| `sample_merge_topk` | `M`(range) `n_cand` | `gathered`, `params` → `cand_idx`, `cand_val` |
| `sample_logprobs` | `M`(range) `n_vocab` `k` `vocab_off`/opt | `logits`, `params`? → `stats` |
| `mtp_couple_propose` | `M`(range) `n_vocab` `round` `max_rounds` `q_temp`:f64/opt | `idx`:inout, `val`, `seq_ids`, `draw` → `state`:inout, `tokens`?, `prev`? |
| `mtp_couple_verify` | `M`(range) `n_cand` `n_vocab` | `cand_idx`, `cand_val`, `params`, `state` → `token`:inout |
| `mtp_trav_verify` | `M`(range) `n_cand` `n_vocab` | `cand_idx`, `cand_val`, `params`, `state` → `token`:inout, `topo` |
| `dflash_couple_propose` | `M`(range) `steps` `top_k` `rank` `n_vocab` `anchor_stride` `max_rounds` `q_temp`:f64/opt | `cand`, `unary`, `hp`?, `anchor`, `pred`w, `succ`w, `seq_ids`, `draw`, `tokens`:inout → `state`:inout |
| `sample_dry` | `M` `n_vocab` `vocab_off`/opt | `logits`:inout, `params`, `history`, `breakers`? |
| `sample_ngram_ban` | `M` `n_vocab` `vocab_off`/opt | `logits`:inout, `params`, `history`, `ngram`, `whitelist`? |
| `sample_typical` | `M` `n_cand` | `cand_idx`:inout, `cand_val`:inout, `params` |
| `sample_xtc` | `M` `n_cand` | `cand_idx`:inout, `cand_val`:inout, `params` |
| `sample_chain` | `M` `n_vocab` `temp`:f64/opt `p`:f64/opt `min_p`:f64/opt `k`/opt | `logits`, `query`?, `u` → `draw` |

## Sparse attention (QSA)

Block-key indexing, top-k block selection and sparse attention passes (see `docs/QSA.md`).

| op | params | operands |
|---|---|---|
| `qsa_block_key` | `M`(range) `n` `ratio` `rotary_dim` `pos0`/opt `block_size`/opt `eps`:f64 `theta`:f64 `scale`:f64/opt `wadd`:f64/opt `dtype` `mode`/opt `sections`/opt `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt | `k`, `w`w, `page`?, `pos`? → `out` |
| `dsa_pool` | `M`(range) `n` `ratio` `dtype` `block_size`/opt | `kg`, `ape`w → `q`, `scale`; `page`?, `cache`:inout? |
| `dsa_query` | `M`(range) `n` `dtype` | `x` → `q`, `scale` |
| `dsa_score` | `M`(range) `n` `heads` `blocks` `seqs` `dtype` `row_part`/opt | `q`, `q_scale`, `gate`, `k`, `k_scale`?, `bt`, `cu`, `nc` → `score`, `cu_part`? |
| `mla_attn` | `M`(range) `latent_dim` `heads` `blocks` `block_size` `scale`:f64 `dtype` `kv_dtype`/opt | `q`, `kv`, `bt`, `length` → `out` |
| `mla_attn_paged` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `scale`:f64 `dtype` | `q`, `q_rope`?, `kv`, `block_table`, `seqused`, `cu_seqlens`, `gate`? → `out` |
| `dsa_index_store` | `M`(range) `n` `block_size` `eps`:f64/opt | `k`, `k_scale`?, `slot_mapping`, `cache`:inout, `norm_w`w?, `norm_b`w?, `gate_in`? → `gate_out`? |
| `dsa_token_score` | `M`(range) `n` `heads` `window` `block_size` `seqs` `dtype` `row_part`/opt | `q`, `q_scale`, `gate`, `cache`, `bt`, `positions`, `cu` → `score`, `cu_part`? |
| `dsa_token_select` | `M`(range) `topk` `window` `block_size` `seqs` | `scores`?, `kv_bt`, `positions`, `cu_seqlens` → `slots`, `length` |
| `sparse_mqa_attn` | `M`(range) `n_head` `head_dim` `max_sel` `block_size` `scale`:f64 `dtype` `kv_dtype` | `q`, `kv_cache`, `slots`, `length` → `o` |
| `mla_attn_sparse` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `scale`:f64 `dtype` `kv_dtype`/opt | `q`, `q_rope`?, `kv`, `slots`, `length`, `sinks`w? → `out` |
| `dsa_quant` | `M`(range) `n` `dtype` `floor`:f64/opt | `x` → `q`, `scale` (dsa_query without the Hadamard: one power-of-two E4M3 scale a row, ceil_pow2(max(amax, floor) / 448) from the f32 bits, a zero row a zero scale) |
| `mqa_attn_sparse` | `M`(range) `heads` `head_dim` `block_size` `scale`:f64 `dtype` `kv_dtype`/opt | `q`, `kv`, `slots`, `length` → `out`, `o_q`?, `o_scale`? (one K/V head, K then V in a row as kv_store writes it at n_head_kv 1, or kv_store_fp8ds's row at kv_dtype fp8_ds; no positions; p rounded to dtype before PV; optional o_q/o_scale write width-128 rotated int8 codes and per-128 or per-256 f32 scales of out) |
| `mla_project` | `M`(range) `heads` `head_dim` `latent_dim` `mode` `dtype` `w_stride`/opt `w_offset`/opt | `a`, `b`w → `y` |
| `mla_expand_paged` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `n_seq` `slots` `offset`/opt `dtype` | `kv`, `block_table`, `seqused`, `kv_b`w, `out`, `offset`, `extent` |
| `mla_gate_slice` | `M`(range) `heads` `in_dim` `dtype` | `x`, `gate`? → `out` |
| `mla_q_pack` | `M`(range) `heads` `dtype` | `q_nope`, `q_rope` → `out` |
| `mla_expand_rows` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `n_seq` `slots` `dtype` | `x`, `kv_b`w, `cu` → `out`, `pages`? |
| `attn_partial` | `M`(range) `heads` `head_dim` `block_size` `n_seq` `causal` `scale`:f64/opt `dtype` | `q`, `kv`, `block_table`, `seqused`, `cu_seqlens` → `out` |
| `attn_partial_merge` | `M`(range) `heads` `head_dim` `dtype` | `run`:inout, `block` |
| `attn_combine` | `M`(range) `heads` `head_dim` `dtype` | `run` → `out` |
| `qsa_score` | `M`(range) `n` `heads` `blocks` `seqs` `dtype` `ratio`/opt | `q`, `bk`, `bt`, `cu`, `nc` → `score`, `pos`? |
| `qsa_select` | `M`(range) `blocks` `topk` `ratio` `seqs` `signed`/opt | `score`, `bt`, `nc`, `pos`, `cu` → `sel`, `nsel`, `seqused` |
| `kv_resolve` | `M`(range) `blocks` `slots` `sel_pitch` `block_bytes` | `sel`:inout, `nsel`, `res`:inout, `slot_block`:inout, `slot_state`:inout, `ctl`:inout, `host`, `kv_cache`:inout |
| `qsa_tail_store` | `M`(range) `n` `ratio` `ring` `seqs` `dtype` | `k`, `pos`, `cu`, `state`:inout, `sidx` |
| `qsa_work` | `M`(range) `n` `ratio` `ring` `seqs` `work` `dtype` | `k`, `pos`, `cu`, `state`, `sidx`, `bt`, `rope`? → `stage`, `page`, `bpos`, `nc` |
| `qsa_work_bkey_tail` | `M`(range) `n` `ratio` `ring` `seqs` `work` `rotary_dim` `eps`:f64 `theta`:f64 `scale`:f64/opt `wadd`:f64/opt `dtype` `mode`/opt `sections`/opt `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `w`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout |
| `vha_postmix` | `M`(range) `heads` `head_dim` `rank` `dtype` | `x`, `u`w, `v`w → `out` |
| `vha_postmix_partial` | `M`(range) `heads` `head_dim` `rank` `dtype` | `x`, `u`w → `part` |
| `vha_postmix_finish` | `M`(range) `heads` `head_dim` `rank` `dtype` | `x`, `v`w, `part` → `out` |
| `hca_compress` | `M`(range) `n` `ratio` `rotary_dim` `rotary_offset`/opt `block_size`/opt `eps`:f64 `theta`:f64 `scale`:f64/opt `dtype` `yarn_factor`:f64/opt `yarn_low`:f64/opt `yarn_high`:f64/opt `yarn_magnitude`:f64/opt | `kg`, `ape`w, `w`w, `page`?, `pos` → `out` |
| `hca_attn` | `M`(range) `heads` `latent_dim` `ratio` `window` `block_size` `scale`:f64 `dtype` `anchor`/opt | `q`, `comp_kv`?, `comp_bt`?, `raw_kv`, `raw_bt`, `raw_used`?, `positions`, `cu_seqlens`, `sinks`w → `out` |

## Draft heads

MTP, DFlash2, DSpark, LiliCorr and maximal-coupling (`plugin/spechub`) speculative draft/verify ops.

| op | params | operands |
|---|---|---|
| `dflash_markov_greedy` | `M` `steps` `rank` `n_vocab` `anchor_stride`/opt `dtype` | BF16 `logits`, `anchor`, `pred`w, `succ`w → `tile_scores`, `tile_tokens`, `tokens` |
| `dflash_markov_greedy_f32` | `M` `steps` `rank` `n_vocab` `anchor_stride`/opt `dtype` | F32 `logits`, `anchor`, `pred`w, `succ`w → `tile_scores`, `tile_tokens`, `tokens` |
| `dflash_select` | `M` `steps` `top_k` `rank` `n_vocab` `anchor_stride`/opt `dtype` | `cand`, `unary`, `hp`?, `anchor`, `pred`w, `succ`w → `tokens` |
| `dflash_tree` | `M` `steps` `top_k` `rank` `n_vocab` `anchor_stride`/opt `nodes` `temp`:f64/opt `dtype` | `cand`, `unary`, `hp`?, `anchor`, `pred`w, `succ`w → `tokens`, `parents` |
| `dflash_conv` | `T` `hidden_size` `taps` `group_size` `NG` `block_size` `dtype` | `x`, `delta`, `base`w → `out` |
| `dflash_conv_had_quant_i8g` | `T`(range) `hidden_size` `taps` `group_size` `NG` `block_size` `group` `dtype` | `x`, `delta`, `base`w → `q`, `scale` |
| `dflash_conv_add_rmsnorm` | `T`(range) `hidden_size` `taps` `group_size` `NG` `block_size` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `src`, `delta`, `base`w, `x`:inout, `w`w → `y` |
| `add_rmsnorm` | `M`(range) `n` `eps`:f64 `dtype` `wadd`:f64/opt `mult`:f64/opt | `x`:inout, `a`, `w`w → `y` |
| `lili_cand` | `M`(range) `k` `world` `steps` `n` `dtype` `eps`:f64/opt `row_k`/opt | `stats`, `pas`, `ln_w`w, `ln_b`w, `up_w`w, `up_b`w, `slot`w, `rank`w → `cand`, `feat`, `base` |
| `lili_attn` | `M`(range) `steps` `k` `n_head` `head_dim` `dtype` `scale`:f64/opt | `qkv`, `rel`w, `same`w → `out` |
| `lili_factor` | `M`(range) `L` `n` `dtype` | `h`, `a` → `y` |
| `lili_walk` | `M`(range) `steps` `k` `n` `dtype` `eps`:f64/opt `scale`:f64/opt | `edges`, `aout`, `cand` → `tokens`, `scores`? |
| `attn_res_mix` | `M`(range) `n` `n_state` `n_query` `dtype` `eps`:f64 | `states`?, `cur`, `addend`?, `query`w, `w`w? → `y` |
| `loop_ctl` | `M`(range) `n` `rank` `eps`:f64 `dtype` | `x`, `msg`, `w_down`w, `w_gain`w, `w_forget`w → `y` |
| `loop_ctl_blend` | `M`(range) `n` `dtype` | `x`, `msg`, `gp`, `fp` → `y` |
| `plane_copy` | `M`(range) `n` `dtype` | `src`, `ref` → `dst` |
| `sconv_res_add` | `M`(range) `n` `width` `heads` `dtype` | `x`, `w`w, `conv_state`:inout, `cu`, `dyn`?, `cache_idx`?, `has_init`?, `num_accepted`? → `y`, `add_resid` |
| `kv_clip_norm_store` | `M`(range) `head_dim` `n_head_kv` `block_size` `threshold`:f64 `eps`:f64 `kv_dtype` | `k`, `v`, `slot_mapping`, `kv_cache`:inout |
| `qr_l2_clip` | `M`(range) `nq` `gq` `thrq`:f64 `nr` `gr` `thrr`:f64 `dtype` `floor`:f64/opt `alpha`:f64/opt | `xq`, `wq`w, `xr`, `wr`w → `yq`, `yr`, `positions`? |
| `attn_res_mix3` | `M`(range) `n` `n_state` `eps`:f64 `dtype` | `states`?, `cur`, `q0`w, `q1`w, `q2`w → `y0`, `y1`, `y2`, `w0`w?, `w1`w?, `w2`w? |
| `attn_res_mix4` | `M`(range) `n` `n_state` `eps`:f64 `dtype` | `states`?, `cur`, `q0`w, `q1`w, `q2`w, `q3`w → `y0`, `y1`, `y2`, `y3` |
| `mtp_enter` | `M`(range) `n` `hc` `eps`:f64 `dtype` `wadd`:f64/opt `ngroup`/opt `fc`/opt | `h`, `e`, `w_h`w, `w_e`w, `fc_h`w, `fc_e`w → `x` |

## Hy4-Flash

Independent hyper-connections, absorbed and dense sink attention, compressed gated indexer, Engram hash/norm/gate, Dragonfly-2 draft page selection, and scale-factor position grid resampling.

| op | params | operands |
|---|---|---|
| `attn_kv_sink` | `M`(range) `N` `heads` `head_dim` `window` `scale`:f64 `dtype` | `q`, `k`, `v`, `cu_q`, `cu_k`, `sinks`w → `out` |
| `dfly_sel` | `M`(range) `blocks_in` `blocks` `ratio` `seqs` | `sel`, `nsel`, `src`, `bt`, `pos`, `cu` → `out`, `len`, `count`? |
| `dsa_query_i8` | `M`(range) `n` `dtype` | `x` → `q`, `scale` |
| `engram_gate` | `M`(range) `n` `hc` `eps`:f64 `dtype` | `key`, `val`, `mask`, `w_key`w, `w_query`w, `w_val`w, `w_branch`w, `h`:inout |
| `engram_gate_ihc_attn` | `M`(range) `n` `hc` `rows` `engram_eps`:f64 `eps`:f64 `ihc_eps`:f64/opt `hc_eps`:f64 `post_mag`:f64/opt `dtype` `group`/opt | `key`, `val`, `mask`, `w_key`w, `w_query`w, `w_val`w, `w_branch`w, `h`:inout, `fn`w, `scale`w, `base`w, `w_next`w → `xn`, `post`?, `x`?, `xq`?, `xs`? |
| `engram_ids` | `M`(range) `heads` `ngram` `pad` `map_size` `image`/opt `video`/opt `advance`/opt | `tok`, `state`:inout, `cu`, `pos`, `token_map`w, `mult`w, `vocab_sizes`w, `offsets`w, `num_accepted`?, `cache_idx`? → `ids`, `mask`, `ahead_ids`? |
| `engram_ids_multi` | `M`(range) `heads` `ngram` `pad` `map_size` `n_layers` `image`/opt `video`/opt `advance`/opt | `tok`, `state`:inout, `cu`, `pos`, `token_map`wt, `mult`wt, `vocab_sizes`wt, `offsets`wt, `num_accepted`?, `cache_idx`? → `ids`, `mask`, `ahead_ids`? |
| `engram_norm` | `M`(range) `heads` `n` `eps`:f64 `dtype` | `e`, `gain`w → `y` |
| `gate_mul` | `M`(range) `n` `dtype` | `a`, `g` → `y` |
| `grid_embed_sf` | `M`(range) `n` `side` `dtype` `offset`:f64/opt | `x`:inout, `table`w, `coord` |
| `idx_pool_gated` | `M`(range) `n` `ratio` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` | `k`, `wv`w, `wg`w, `ape`w, `gain`w, `pos`, `page`?, `cache`:inout? → `out`? |
| `idx_pool_gated_fp8` | `M`(range) `n` `ratio` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` | `k`, `wv`w, `wg`w, `ape`w, `gain`w, `pos`, `page`?, `cache`:inout? → `q`?, `scale`? |
| `idx_pool_gated_i8` | `M`(range) `n` `ratio` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` | `k`, `wv`w, `wg`w, `ape`w, `gain`w, `pos`, `page`?, `cache`:inout? → `q`?, `scale`? |
| `idx_score` | `M`(range) `n` `heads` `blocks` `seqs` `dtype` | `q`, `gate`, `k`, `bt`, `cu`, `nc` → `score` |
| `ihc_post` | `M`(range) `n` `hc` `dtype` | `y`, `post`, `h`:inout |
| `ihc_pre` | `M`(range) `n` `hc` `rows` `eps`:f64 `hc_eps`:f64 `post_mag`:f64/opt `dtype` | `h`, `fn`w, `scale`w, `base`w → `x`, `post`? |
| `mla_attn_paged_sink` | `M`(range) `heads` `latent_dim` `rope_dim` `block_size` `window` `scale`:f64 `dtype` `stable`/opt `rope_theta`:f64/opt `rope_scale`:f64/opt `rope_mode`/opt `rope_sections`/opt `kv_dtype`/opt `kv_rot`/opt | `q`, `q_rope`, `kv`, `block_table`, `seqused`, `cu_seqlens`, `sinks`w → `out`, `rope_pos`? |
| `mla_attn_sel_sink` | `M`(range) `heads` `latent_dim` `rope_dim` `blocks` `block_size` `scale`:f64 `dtype` `stable`/opt `rope_theta`:f64/opt `rope_scale`:f64/opt `rope_mode`/opt `rope_sections`/opt `kv_dtype`/opt `kv_rot`/opt | `q`, `q_rope`, `kv`, `bt`, `length`, `sinks`w → `out`, `rope_pos`? |
| `mla_expand_gate` | `M`(range) `heads` `k_dim` `v_dim` `latent_dim` `dtype` `kv_rot`/opt | `x`, `w`w, `g` → `y` |
| `mla_expand_gate_had_quant_i8g` | `M`(range) `heads` `k_dim` `v_dim` `latent_dim` `group` `dtype` | `x`, `w`w, `g` → `q`, `scale`, `out_bf16`? |
| `mla_kv_split` | `M`(range) `heads` `k_dim` `v_dim` `rope_dim` `dtype` | `kvb`, `k_rope` → `k`, `v` |
| `mla_project_kv` | `M`(range) `heads` `k_dim` `v_dim` `latent_dim` `mode` `dtype` `kv_rot`/opt | `a`, `b`w → `y` |
| `qsa_norm_work_pool_tail` | `M`(range) `n` `ratio` `ring` `seqs` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` `work`/opt `key_eps`:f64 | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `wv`w, `wg`w, `ape`w, `gain`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout?, `key_gain`w |
| `qsa_norm_work_pool_tail_fp8` | `M`(range) `n` `ratio` `ring` `seqs` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` `work`/opt `key_eps`:f64 | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `wv`w, `wg`w, `ape`w, `gain`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout?, `key_gain`w |
| `qsa_norm_work_pool_tail_i8` | `M`(range) `n` `ratio` `ring` `seqs` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` `work`/opt `key_eps`:f64 | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `wv`w, `wg`w, `ape`w, `gain`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout?, `key_gain`w |
| `qsa_work_pool_tail` | `M`(range) `n` `ratio` `ring` `seqs` `rotary_dim` `eps`:f64 `theta`:f64 `mode` `sections`/opt `block_size`/opt `dtype` `work`/opt | `k`, `pos`, `cu`, `state`:inout, `sidx`, `bt`, `wv`w, `wg`w, `ape`w, `gain`w, `rope`? → `page`, `bpos`, `nc`, `cache`:inout? |
| `rmsnorm_ihc_junction` | `M`(range) `n` `hc` `rows` `eps`:f64 `ihc_eps`:f64/opt `hc_eps`:f64/opt `post_mag`:f64/opt `tail`/opt `dtype` `group`/opt | `a`:inout, `b`?, `w_post`w, `post`:inout, `h`:inout, `fn`w?, `scale`w?, `base`w?, `w_next`w? → `xn`?, `y`?, `x`?, `xq`?, `xs`? |
| `ar_rmsnorm_ihc_junction` | `M`(range) `n` `hc` `rows` `eps`:f64 `ihc_eps`:f64/opt `hc_eps`:f64/opt `post_mag`:f64/opt `tail`/opt `world_size` `dtype` `group`/opt `overlap`/opt | `a`:inout, `b`?, `w_post`w, `post`:inout, `h`:inout, `fn`w?, `scale`w?, `base`w?, `w_next`w? → `xn`?, `y`?, `x`?, `xq`?, `xs`? |

## Adding an Op

1. Declare the op schema in `libref` (or the owning kernel plugin) via `RadOpSchema`.
2. Add the matching row to the appropriate table above.
3. Run `tools/ops_doc_check.sh docs/OPS.md build/bin/rad-schemas build/radiance_home/kernels/*.so` (or `ctest -R ops_doc`) to verify zero disagreements.
