/* Derived from libr4d/r4d_plugin.h by the libr2d rename transform (2026-10-26);
 * see libr2d/README.md. Op schemas, row names and stored weight layouts are
 * shared with libr4d by design. Everything else in this file is libr2d's own
 * and diverges as it is measured on gfx1151. */
/* r2d_plugin.h -- what libr2d's translation units share.
 *
 * The row table (r2d_rows.cpp) and the weight layouts (r2d_layout.cpp) are pure host C++ and
 * include only this file and the ABI; the launch shims include halo.h and so <hip/hip_runtime.h>.
 * The split lets the constraint table compile and be checked without ROCm, and is why every shim
 * is declared here rather than beside its definition.
 *
 * Nothing in this header may include halo.h.
 */
#ifndef RAD_R2D_PLUGIN_H
#define RAD_R2D_PLUGIN_H

#include "r2d_args.h"


/* ================================================================== the priority ladder
 *
 * The selector ranks candidate rows by an integer priority (spec §2.1); where two rows of one op
 * can match a geometry, it decides which serves. Each group states the reason for its order.
 * Values are spaced by ten so a row can be slipped between two without renumbering.
 */
enum {
    /* A two-shot row's constraints are a superset of the one-shot's at the same world_size, so it
     * must rank higher to be reachable. Its lower bound on `numel` keeps small messages on the
     * one-shot. */
    R2D_PRIO_AR_TWOSHOT   = 70,
    R2D_PRIO_AR_ONESHOT   = 60,

    /* `attn_paged` is banded on q_len, and the decode row's bound (q_len<=10 at h256, q_len<=16 at
     * h128) is a bucket boundary, not a partition: both rows match in the low band, so decode must
     * outrank prefill. */
    R2D_PRIO_ATTN_DECODE  = 70,
    R2D_PRIO_ATTN_PREFILL = 60,
    /* A lossy prefill row (e4m3 products) matches only a caller that states `prefill_fp8`, where
     * the exact row matches too, so it ranks above it and below decode. */
    R2D_PRIO_ATTN_PREFILL_FP8 = 61,
    /* The windowed kernels (r2d_attn_paged_window.hip) serve every q_len, so where their geometry
     * meets another leg's (h256 at gqa 2) they match in both of that leg's bands and rank below
     * both: on R9700 at the 31B's shapes (window 1024, fp8 cache) the h256/gqa2 decode kernel takes
     * 0.26-0.71 of the windowed kernel's time at q_len 1..32 and its prefill kernel 0.43-0.67 at
     * 33..512, bf16 cache similar. The windowed rows keep that geometry's non-causal band past
     * q_len 32, and attn_paged_qrow, which no other kernel serves. */
    R2D_PRIO_ATTN_WINSMALL = 55,
    R2D_PRIO_ATTN_WINDOW  = 50,

    /* At M<=16 with K%256==0 both bf16 skinny rows match and the m16 (dot2) kernel is taken. The
     * m64 WMMA kernel is faster on every shape measured, so a caller wanting it at low M asks with
     * M=64 to exclude m16. */
    R2D_PRIO_GEMM_M16     = 60,
    R2D_PRIO_GEMM_SKINNY  = 50,
    /* The MXFP4 decode row outranks the MXFP4 skinny row, whose band it shares up to N = 36864. */
    R2D_PRIO_GEMM_MXDEC   = 55,
    /* The MXFP4 gemv row (one to eight rows) outranks the decode row, whose band it shares there. */
    R2D_PRIO_GEMM_MXGEMV  = 58,
    /* The decode kernel's short-K row outranks gemv_wide in the one corner of its band where the
     * decode kernel is faster (33..64 rows, N >= 8192, K <= 2560). */
    R2D_PRIO_GEMM_MXDEC_SHORTK = 59,
    /* The skinny m64 row has no upper bound on M, so the tiled bf16 row (M > 64 only) must outrank
     * it, and stays below m16, whose band it never enters. */
    R2D_PRIO_GEMM_BF16_TILED = 55,

    /* Bands already separate these from the skinny kernels (skinny is M<=64, these unbounded), so
     * this pair only decides M>64. `pf` is the newer kernel and its tuned picks fall back to the
     * tiled one, so it outranks. Not expressible here: the optimum crosses between the two kernels
     * at a shape-dependent M, and tuning varies only within a kernel. */
    R2D_PRIO_GEMM_PREFILL = 40,
    R2D_PRIO_GEMM_TILED   = 30,

    /* The block-scaled fp8 family. fp8a16 is a separate dtype and needs no ordering against these;
     * the narrow fp8a8 row's M <= 16 is a subset of the tiled row's unbounded M, so it must
     * outrank. No dtype string reaches both these and the skinny int8 GEMMs. */
    R2D_PRIO_GEMM_FP8_M16   = 60,
    R2D_PRIO_GEMM_FP8_TILED = 40,
    /* The lm_head at fp8 (and int8), above the bf16 projection, which reads twice the bytes.
     * The head's encoding, fixed at conversion, decides which rows are candidates (spec §4.3):
     * these rows' layout hooks refuse a bf16 head, and the bf16 row has no hook for a scaled
     * one. */
    R2D_PRIO_LOGITS_FP8     = 60,
    /* The bf16 head's column form, above the block-per-column row whose bytes it gives, at the
     * n_embd it is built for. */
    R2D_PRIO_LOGITS_COLS    = 55,

    /* Runtime LoRA: the tiled rows serve a subset of the scalar rows' dtypes at every M, so they
     * must outrank them to be reached; the scalar rows keep f16 / f32 activations (no exact WMMA)
     * and a coded activation whose scale group is not whole 32-wide steps, and stay reachable by
     * name. The choice never depends on M -- a row's bytes would then depend on its batch. */
    R2D_PRIO_LORA_TILED   = 60,
    R2D_PRIO_LORA_SCALAR  = 50,

    /* Exactly one candidate row per (op, geometry). The value carries no ordering; it leaves a
     * user's override plugin room above and below. */
    R2D_PRIO_ONLY         = 50,
};

/* ================================================================== the shims
 *
 * Declared here, defined in the HIP translation units. r2d_rows.cpp takes their addresses and so
 * stays free of halo.h.
 */
extern "C" {

/* -- attention (r2d_attn_*.hip) -- */
int     r2d_rad_attn_prefill_h256_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_fp8_qk8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_fp8_pv8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_fp8_qk8pv8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_fp8v4(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_fp8v4(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_fp8v4_qk8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_fp8v4_pv8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_fp8v4_qk8pv8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_v4_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_k6v4(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_k6v4(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_k6v4_qk8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_k6v4_pv8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_k6v4_qk8pv8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_k6_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_bf16 (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_bf16 (const RadArgs*, RadStream);
/* Split-KV partials of the paged prefill rows (r2d_prefill_scratch, r2d_attn_prefill_h256_gqa6.hip):
 * 0 when no launch in the band splits; a launch given less runs unsplit. */
int64_t r2d_rad_attn_prefill_h128_gqa1_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h128_gqa2_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h128_gqa8_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_gqa12_fp8v4_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_gqa12_k6v4_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_gqa12_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_gqa4_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_gqa6_fp8v4_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_gqa6_k6v4_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_gqa6_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_gqa8_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_k6_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h256_v4_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h64_gqa4_scratch(const RadArgs*);
int64_t r2d_rad_attn_decode_h256_scratch(const RadArgs*);
int64_t r2d_rad_attn_decode_h128_scratch(const RadArgs*);
/* Gemma 4 dense sliding window (r2d_attn_paged_h256_gqa2.hip): head_dim 256, 2 queries per KV
 * head. Both bands: decode (q_len*gqa <= 64, verify width 32 against the gqa6 leg's 10) and
 * windowed prefill (the gqa6 leg's r2d_attn_prefill_kernel with WIN on). */
int     r2d_rad_attn_prefill_h256_gqa2_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_gqa2_bf16 (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa2_fp8   (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa2_bf16  (const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa2_scratch(const RadArgs*);
/* Gemma 3 sliding window (r2d_attn_paged_h128_gqa2w.hip): head_dim 128, 2 queries per KV head,
 * window >= 1. Decode (q_len*gqa <= 64) and windowed prefill, as the h256/gqa2 pair above. */
int     r2d_rad_attn_prefill_h128_gqa2w_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h128_gqa2w_bf16 (const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h128_gqa2w_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h128_gqa2w_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h128_gqa2w_fp8   (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa2w_bf16  (const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa2w_scratch(const RadArgs*);
/* attn_paged_qrow on the split-KV decode kernel: the h256/gqa2 decode with q at its own pitch, and
 * head_dim 128 at gqa 8 as the gqa-4 kernel with two query groups a kv head (R2dArgs::kv_rep). */
int     r2d_rad_attn_qrow_decode_h256_gqa2_fp8   (const RadArgs*, RadStream);
int     r2d_rad_attn_qrow_decode_h256_gqa2_bf16  (const RadArgs*, RadStream);
int64_t r2d_rad_attn_qrow_decode_h256_gqa2_scratch(const RadArgs*);
int     r2d_rad_attn_qrow_h128_gqa8_fp8   (const RadArgs*, RadStream);
int     r2d_rad_attn_qrow_h128_gqa8_bf16  (const RadArgs*, RadStream);
int64_t r2d_rad_attn_qrow_h128_gqa8_scratch(const RadArgs*);
/* Paged attention at head_dim 256 and 512, 1/2/4/8 queries per KV head, any window, causal or not
 * (r2d_attn_paged_window.hip): one entry point per geometry and cache dtype, every q_len and any q
 * row pitch, so they serve both attn_paged and attn_paged_qrow. */
int     r2d_rad_attn_window_h64_gqa7_bf16 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h64_gqa7_i8   (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h128_gqa1_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h128_gqa1_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h128_gqa4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h128_gqa4_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa1_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa1_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa2_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa2_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa4_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa8_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa8_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa1_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa1_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa2_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa2_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa4_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa8_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa8_fp8 (const RadArgs*, RadStream);
int64_t r2d_rad_attn_window_h64_scratch (const RadArgs*);
int64_t r2d_rad_attn_window_h128_scratch(const RadArgs*);
int64_t r2d_rad_attn_window_h256_scratch(const RadArgs*);
int64_t r2d_rad_attn_window_h512_scratch(const RadArgs*);
/* Seven and sixteen queries per KV head at head_dim 128 (r2d_attn_paged_h128_gqa7.hip, _gqa16.hip). */
int     r2d_rad_attn_decode_h128_gqa16_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa16_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa16_i8_scratch(const RadArgs*);
int64_t r2d_rad_attn_decode_h128_gqa16_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h128_gqa7_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa7_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa7_i8_scratch(const RadArgs*);
int64_t r2d_rad_attn_decode_h128_gqa7_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h128_gqa16_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h128_gqa16_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h128_gqa16_i8_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h128_gqa16_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h128_gqa7_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h128_gqa7_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h128_gqa7_i8_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h128_gqa7_scratch(const RadArgs*);
/* attn_paged_gate_had_quant: the gated merge with the rotated int8 quantiser (GQ 3). */
int     r2d_rad_attn_decode_ghq_h256_gqa12_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa12_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa6_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa6_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa8_i8(const RadArgs*, RadStream);
/* The windowed kernels' int8 cache (KV8 2) and the forms libr4d adds on them: h128/h512 at gqa 16,
 * attn_paged_sink, attn_paged_(qrow_)ahead, attn_paged_qrow_tree and attn_paged_anchor_window. */
int     r2d_rad_attn_window_h128_gqa1_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h128_gqa4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa1_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa2_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h256_gqa8_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa1_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa2_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa8_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h128_gqa16_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h128_gqa16_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa16_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_h512_gqa16_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_sink_h128_gqa8_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_sink_h128_gqa8_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_sink_h128_gqa16_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_sink_h128_gqa16_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_ahead_h256_gqa1_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_ahead_h256_gqa1_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_ahead_h256_gqa2_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_ahead_h256_gqa2_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_ahead_h256_gqa4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_ahead_h256_gqa4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_ahead_h256_gqa8_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_ahead_h256_gqa8_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h256_gqa1_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h256_gqa1_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h256_gqa2_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h256_gqa2_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h256_gqa4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h256_gqa4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h256_gqa8_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h256_gqa8_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h512_gqa1_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h512_gqa1_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h512_gqa2_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h512_gqa2_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h512_gqa4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h512_gqa4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h512_gqa8_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_window_tree_h512_gqa8_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h128_gqa1_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h128_gqa1_i8kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h256_gqa1_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h256_gqa1_i8kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h256_gqa2_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h256_gqa2_i8kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h256_gqa4_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h256_gqa4_i8kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h256_gqa8_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h256_gqa8_i8kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h512_gqa1_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h512_gqa1_i8kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h512_gqa2_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h512_gqa2_i8kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h512_gqa4_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h512_gqa4_i8kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h512_gqa8_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_anchor_window_h512_gqa8_i8kv(const RadArgs*, RadStream);
/* attn_paged_qrow_tree on the h256/gqa2 split-KV decode (O_TREE). */
int     r2d_rad_attn_qrow_tree_decode_h256_gqa2_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_qrow_tree_decode_h256_gqa2_i8(const RadArgs*, RadStream);
/* The int8 KV cache (kv_store_i8's row, 2 * head_dim + 4 bytes): the paged attention's O_KVI8
 * forms (r2d_attn_paged_*.hip, r2d_attn_paged_gqa8.hip). */
int     r2d_rad_attn_decode_gq_h256_gqa12_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa6_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa8_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa1_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa1_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h128_gqa2_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa2_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h128_gqa2w_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa2w_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h128_gqa8_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa8_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h128_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa12_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa12_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa2_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa2_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa6_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa6_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa8_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa8_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h128_gqa1_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h128_gqa1_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h128_gqa2_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h128_gqa2_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h128_gqa2w_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h128_gqa8_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h128_gqa8_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa12_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa12_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa2_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_gqa4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa6_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa6_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa8_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa8_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h64_gqa4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h64_gqa4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_qrow_decode_h256_gqa2_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_qrow_decode_h256_gqa2_i8_scratch(const RadArgs*);
int     r2d_rad_attn_qrow_h128_gqa8_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_qrow_h128_gqa8_i8_scratch(const RadArgs*);
/* Qwen4-35B-A3B DFlash2 sliding window (h128, gqa 8, block 16, window >= 1) and QSA (h256, gqa 4/8, block 4). */
int     r2d_rad_attn_prefill_h128_gqa8w_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h128_gqa8w_i8  (const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h128_gqa8w_scratch(const RadArgs*);
int64_t r2d_rad_attn_prefill_h128_gqa8w_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h128_gqa8w_bf16 (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa8w_i8   (const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa8w_scratch   (const RadArgs*);
int64_t r2d_rad_attn_decode_h128_gqa8w_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa2_bs4_bf16(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa2_bs4_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa2_bs4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa2_bs4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa2_bs4_bf16(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa2_bs4_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa2_bs4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa2_bs4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa2_bs4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa2_bs4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa2_bs4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa2_bs4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa3_bs4_fp8(const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_gqa3_bs4_bf16(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa3_bs4_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa3_bs4_fp8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa3_bs4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa3_bs4_fp8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa3_bs4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa3_bs4_bf16(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa3_bs4_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa3_bs4_fp8v4(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa3_bs4_fp8v4_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa3_bs4_fp8v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa3_bs4_fp8v4(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa3_bs4_fp8v4_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa3_bs4_k6v4(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa3_bs4_k6v4_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa3_bs4_k6v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa3_bs4_k6v4(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa3_bs4_k6v4_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa3_bs4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa3_bs4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa3_bs4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa3_bs4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa3_bs4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa3_bs4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa4_bs4_bf16(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa4_bs4_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa4_bs4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa4_bs4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa4_bs4_bf16(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa4_bs4_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa4_bs4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa4_bs4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa4_bs4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa4_bs4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa4_bs4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa4_bs4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa8_bs4_bf16(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa8_bs4_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa8_bs4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa8_bs4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa8_bs4_bf16(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa8_bs4_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa8_bs4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_prefill_h256_gqa8_bs4_i8_scratch(const RadArgs*);
int     r2d_rad_attn_decode_h256_gqa8_bs4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa8_bs4_i8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_ghq_h256_gqa8_bs4_i8(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa8_bs4_i8_scratch(const RadArgs*);
/* Rotated int4 (i4r) and int6 (i6r) paged attention at head_dim 256, block_size 4, GQA 4/6/8/12. */
#define R2D_ROT_DECL(G, TAG)                                                                     \
int     r2d_rad_attn_prefill_h256_gqa##G##_##TAG(const RadArgs*, RadStream);                     \
int64_t r2d_rad_attn_prefill_h256_gqa##G##_##TAG##_scratch(const RadArgs*);                      \
int     r2d_rad_attn_decode_h256_gqa##G##_##TAG(const RadArgs*, RadStream);                      \
int     r2d_rad_attn_decode_gq_h256_gqa##G##_##TAG(const RadArgs*, RadStream);                   \
int     r2d_rad_attn_decode_ghq_h256_gqa##G##_##TAG(const RadArgs*, RadStream);                  \
int64_t r2d_rad_attn_decode_h256_gqa##G##_##TAG##_scratch(const RadArgs*);
R2D_ROT_DECL(3_bs4, i4r)
R2D_ROT_DECL(3_bs4, i6r)
R2D_ROT_DECL(4_bs4, i4r)
R2D_ROT_DECL(4_bs4, i6r)
R2D_ROT_DECL(6, i4r)
R2D_ROT_DECL(6, i6r)
R2D_ROT_DECL(8_bs4, i4r)
R2D_ROT_DECL(8_bs4, i6r)
R2D_ROT_DECL(12, i4r)
R2D_ROT_DECL(12, i6r)
#undef R2D_ROT_DECL
int     r2d_rad_kv_store_i8(const RadArgs*, RadStream);
int     r2d_rad_kv_store_i4r(const RadArgs*, RadStream);
/* The top-1 of a row of all-gathered (id, value) pairs, written one id a row: the vocab-sharded
 * draft head's merge (r2d_pair_argmax_f32.hip). */
/* Runtime LoRA's two halves, each row's adapter named by its slot (r2d_lora_bf16.hip): the scalar
 * rows, and the tiled rows (a WMMA shrink over row tiles with a K split fixed by K and R, its
 * partials in the op's scratch, and an expand that stages B[s] in LDS for a tile of rows). */
int     r2d_rad_lora_shrink             (const RadArgs*, RadStream);
int     r2d_rad_lora_expand             (const RadArgs*, RadStream);
int     r2d_rad_lora_shrink_wmma        (const RadArgs*, RadStream);
int64_t r2d_rad_lora_shrink_wmma_scratch(const RadArgs*);
int     r2d_rad_lora_expand_tiled       (const RadArgs*, RadStream);
int     r2d_rad_lora_expand_mm          (const RadArgs*, RadStream);
int     r2d_rad_attn_vit              (const RadArgs*, RadStream);
int     r2d_rad_attn_dense            (const RadArgs*, RadStream);
int     r2d_rad_attn_umt5             (const RadArgs*, RadStream);
/* MLA over an E4M3 latent cache, and mla_attn_paged (r2d_mla.hip). */
int     r2d_rad_mla_attn_fp8kv(const RadArgs*, RadStream);
int     r2d_rad_mla_attn_matrix_fp8kv(const RadArgs*, RadStream);
int     r2d_rad_mla_attn_paged(const RadArgs*, RadStream);
int64_t r2d_rad_mla_attn_paged_scratch(const RadArgs*);
int     r2d_rad_mla_attn_rows_fp8kv(const RadArgs*, RadStream);
/* attn_dense_h64_f32: the audio encoder's f32 causal attention (r2d_attn_dense_f32.hip). */
int     r2d_rad_attn_dense_h64_f32(const RadArgs*, RadStream);
/* Unlimited-OCR's SAM tower: windowed tiles with decomposed relative position
 * (r2d_sam_attn_bf16.hip). */
int     r2d_rad_sam_attn              (const RadArgs*, RadStream);
/* The image generator's attention (r2d_attn_gen.hip): a paged prefix and the pass's own rows, the
 * causal-capable dense form at head_dim 128 (a text encoder's prompt), and one 1152-wide head
 * (an image decoder's mid block). */
int     r2d_rad_attn_prefix_self      (const RadArgs*, RadStream);
int     r2d_rad_attn_dense_h128       (const RadArgs*, RadStream);
int     r2d_rad_attn_dense_ref_h128   (const RadArgs*, RadStream);
int     r2d_rad_attn_cross            (const RadArgs*, RadStream);
int     r2d_rad_attn_dense_wide       (const RadArgs*, RadStream);
/* The image generator's other ops (r2d_gen.hip). */
int     r2d_rad_conv2d_nhwc           (const RadArgs*, RadStream);
/* r2d_audio.hip */
int     r2d_rad_conv1d                (const RadArgs*, RadStream);
int     r2d_rad_conv_t1d              (const RadArgs*, RadStream);
/* r2d_video.hip */
/* r2d_upscaler.hip: a video latent upscaler's 3D convolution, group norm, temporal depthwise
 * convolution and resize, the patch fold and the re-noise. */
int     r2d_rad_conv3d_ndhwc          (const RadArgs*, RadStream);
/* r2d_vsa.hip: video sparse attention's selection (scratch for the tile means) and attention. */
int     r2d_rad_vsa_select            (const RadArgs*, RadStream);
int64_t r2d_rad_vsa_select_scratch    (const RadArgs*);
int     r2d_rad_attn_vsa              (const RadArgs*, RadStream);
/* r2d_quant_act_fp8.hip: E4M3 codes with a scale per column over every row (an attention's V). */
int     r2d_rad_quant_cols_fp8        (const RadArgs*, RadStream);
int64_t r2d_rad_quant_cols_fp8_scratch(const RadArgs*);
/* Eight queries per KV head (r2d_attn_paged_gqa8.hip): the routed 35B-A3B at head_dim 256 and
 * MiniCPM5-2B at 128. A decode workgroup holds 64 rows of q_len*gqa, so the verify width (the
 * row's constraint value) is 8, against the gqa6 leg's 10. */
int     r2d_rad_attn_prefill_h256_gqa8_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_gqa8_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa8_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa8_bf16 (const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa8_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h128_gqa8_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h128_gqa8_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa8_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa8_bf16 (const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa8_scratch(const RadArgs*);
/* ONE query a KV head, head_dim 128 -- plain MHA, the Unlimited-OCR decoder (10 over 10). Both
 * legs from the generic body instantiated at ratio 1 (r2d_attn_paged_h128_gqa1.hip). */
int     r2d_rad_attn_prefill_h128_gqa1_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h128_gqa1_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa1_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa1_bf16 (const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa1_scratch(const RadArgs*);
/* Four queries per KV head, head_dim 256 only (Qwen3.5-0.8B); same body, another instantiation
 * (r2d_attn_paged_h256_gqa4.hip). */
int     r2d_rad_attn_prefill_h256_gqa4_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_gqa4_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa4_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa4_bf16 (const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa4_scratch(const RadArgs*);
/* ...and its head_dim 64 prefill leg, LFM2's geometry, serving every query length. */
int     r2d_rad_attn_prefill_h64_gqa4_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h64_gqa4_bf16(const RadArgs*, RadStream);
/* Two queries per KV head at head_dim 128 (Qwen3-1.7B, Qwen3-ASR's decoder): the gqa8 body at
 * gqa 2 (r2d_attn_paged_h128_gqa2.hip). */
int     r2d_rad_attn_prefill_h128_gqa2_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h128_gqa2_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa2_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h128_gqa2_bf16 (const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h128_gqa2_scratch(const RadArgs*);
/* Twelve queries per KV head, head_dim 256 only: Qwen3.8-Flash-Next's QSA layers. Same body,
 * another instantiation (r2d_attn_paged_h256_gqa12.hip). */
int     r2d_rad_attn_prefill_h256_gqa12_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_gqa12_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa12_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa12_bf16 (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa12_fp8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa12_bf16(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa12_scratch(const RadArgs*);
/* Six queries per KV head, head_dim 256, paged block 4: the same QSA layers at four ranks, with
 * the KV head replicated across a rank pair. The verify width is 64/6 = 10 against gqa12's 5,
 * the decode rows' constraint value. */
int     r2d_rad_attn_prefill_h256_gqa6_fp8 (const RadArgs*, RadStream);
int     r2d_rad_attn_prefill_h256_gqa6_bf16(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa6_fp8  (const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa6_bf16 (const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa6_scratch(const RadArgs*);
/* The same two merges with the output gate and the quantiser, at the four-rank ratio. The body
 * instantiates these at every ratio (`R2D_ATTN_GQA` pastes them), so this needed a row, not a
 * kernel; see attn_decode_gq_h256_gqa6_fp8kv. */
int     r2d_rad_attn_decode_gq_h256_gqa6_fp8(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa6_bf16(const RadArgs*, RadStream);
/* The fp8_v4 and k6_v4 caches on both: prefill, decode, and decode with the gate and quantiser in
 * the merge (R2D_ATTN_V4 in r2d_attn_paged_gqa8.hip). */
int     r2d_rad_attn_prefill_h256_gqa12_fp8v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa12_fp8v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa12_fp8v4(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa12_fp8v4_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa12_k6v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa12_k6v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa12_k6v4(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa12_k6v4_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa6_fp8v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa6_fp8v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa6_fp8v4(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa6_fp8v4_scratch(const RadArgs*);
int     r2d_rad_attn_prefill_h256_gqa6_k6v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_h256_gqa6_k6v4(const RadArgs*, RadStream);
int     r2d_rad_attn_decode_gq_h256_gqa6_k6v4(const RadArgs*, RadStream);
int64_t r2d_rad_attn_decode_h256_gqa6_k6v4_scratch(const RadArgs*);

/* -- gated delta net (r2d_gdn_*.hip) -- */
int     r2d_rad_gdn_chunk_scan  (const RadArgs*, RadStream);
int64_t r2d_rad_gdn_chunk_scan_scratch(const RadArgs*);
int r2d_rad_gdn_conv_prep       (const RadArgs*, RadStream);
int r2d_rad_gdn_conv_update     (const RadArgs*, RadStream);
int r2d_rad_gdn_kkt_solve       (const RadArgs*, RadStream);
int r2d_rad_gdn_recurrent_update(const RadArgs*, RadStream);
/* gdn_conv_update folded into the recurrent update's prologue for the decode shape; q/k/v are
 * never written (r2d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip). */
int r2d_rad_gdn_conv_recurrent_update(const RadArgs*, RadStream);
int r2d_rad_gdn_conv_recurrent_update_had(const RadArgs*, RadStream);
int r2d_rad_gdn_gated_rmsnorm   (const RadArgs*, RadStream);
int r2d_rad_dflash_conv_had_quant_i8g(const RadArgs*, RadStream);
int r2d_rad_dflash_conv_add_rmsnorm  (const RadArgs*, RadStream);

/* -- the gated residual (r2d_hc_bf16.hip) -- */
int     r2d_rad_hc_enter       (const RadArgs*, RadStream);
int     r2d_rad_hc_project     (const RadArgs*, RadStream);
int r2d_rad_moe_mxfp4(const RadArgs*, RadStream);
int r2d_rad_layout_moe_mxfp4(const RadParam*, int, int, const RadEncoding*, const int*,
                            const RadTensor*, int, RadLayout*);
int     r2d_rad_mtp_enter      (const RadArgs*, RadStream);
int64_t r2d_rad_mtp_enter_scratch(const RadArgs*);
int     r2d_rad_hc_read_init   (const RadParam*, int, int, int, void**);
void    r2d_rad_hc_read_fini   (void*);
int     r2d_rad_hc_read        (const RadArgs*, RadStream);
int     r2d_rad_hc_wread_init  (const RadParam*, int, int, int, void**);
void    r2d_rad_hc_wread_fini  (void*);
int     r2d_rad_hc_write_read  (const RadArgs*, RadStream);
int     r2d_rad_hc_wread_ar    (const RadArgs*, RadStream);
int     r2d_rad_hc_gwread_ar   (const RadArgs*, RadStream);
int64_t r2d_rad_hc_read_scratch(const RadArgs*);
int     r2d_rad_hc_write       (const RadArgs*, RadStream);

/* -- all-reduce (r2d_ar_entry.hip) -- */
int  r2d_rad_ar_init(const RadParam*, int, int rank, int world, void** out);
int  r2d_rad_ar_coarse_init(const RadParam*, int, int rank, int world, void** out);
void r2d_rad_ar_fini(void*);
/* The same three inits with every rank's exchange buffers in pinned host memory, for the host
 * twins of the collective rows (r2d_rows.cpp); launches and fini are shared. */
int  r2d_rad_ar_host_init(const RadParam*, int, int rank, int world, void** out);
int  r2d_rad_ar_ln_host_init(const RadParam*, int, int rank, int world, void** out);
int  r2d_rad_ar_hc_wide_host_init(const RadParam*, int, int rank, int world, void** out);
int  r2d_rad_ar_oneshot_2rank_exact(const RadArgs*, RadStream);
int  r2d_rad_ar_gather_2rank       (const RadArgs*, RadStream);
/* The gather at a wide group's handshake (r2d_ar_gather_Nrank.hip launches it). */
int  r2d_rad_ar_gather_4rank       (const RadArgs*, RadStream);
int  r2d_rad_ar_gather_pack_4rank  (const RadArgs*, RadStream);
int  r2d_rad_ar_rs_4rank_exact     (const RadArgs*, RadStream);
int  r2d_rad_ar_gather_8rank       (const RadArgs*, RadStream);
int  r2d_rad_ar_oneshot_2rank_wht6 (const RadArgs*, RadStream);
int  r2d_rad_ar_oneshot_3rank_exact(const RadArgs*, RadStream);
int  r2d_rad_ar_gather_3rank       (const RadArgs*, RadStream);
int  r2d_rad_ar_oneshot_4rank_exact(const RadArgs*, RadStream);
int  r2d_rad_ar_oneshot_8rank_exact(const RadArgs*, RadStream);
int  r2d_rad_ar_twoshot_3rank_exact(const RadArgs*, RadStream);
int  r2d_rad_ar_twoshot_4rank_exact(const RadArgs*, RadStream);
int  r2d_rad_ar_twoshot_8rank_exact(const RadArgs*, RadStream);
int  r2d_rad_ar_twoshot_3rank_ti8  (const RadArgs*, RadStream);
int  r2d_rad_ar_twoshot_4rank_ti8  (const RadArgs*, RadStream);
int  r2d_rad_ar_twoshot_8rank_ti8  (const RadArgs*, RadStream);
/* The fused all-reduce + norm shares the IPC set, so it shares init/fini. */
int  r2d_rad_ar_ln_init(const RadParam*, int, int rank, int world, void** out);
int  r2d_rad_ar_ln_had_quant_i8(const RadArgs*, RadStream);
int  r2d_rad_ar_rmsnorm_quant_fp8(const RadArgs*, RadStream);
int  r2d_rad_ar_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int  r2d_rad_ar_hc_write(const RadArgs*, RadStream);
/* ar_hc_write at four ranks, exact wire only, on an instance of the wide family keyed by its own
 * M bound. */
int  r2d_rad_ar_hc_wide_init(const RadParam*, int, int rank, int world, void** out);
int  r2d_rad_ar_hc_write_4rank(const RadArgs*, RadStream);
int  r2d_rad_ar_gather_hc_write(const RadArgs*, RadStream);
int64_t r2d_rad_ar_gather_hc_write_scratch(const RadArgs*);
/* ar_gather_hc_write at four ranks, exact wire only, on an instance from the same init. */
int  r2d_rad_ar_gather_hc_write_4rank(const RadArgs*, RadStream);

/* -- GEMM (r2d_gemm_*.hip) -- */
int r2d_rad_gemm_bf16_m16   (const RadArgs*, RadStream);
int r2d_rad_gemm_bf16_m64   (const RadArgs*, RadStream);
int r2d_rad_gemm_bf16_tiled (const RadArgs*, RadStream);
int r2d_rad_gemm_w4a16_m64  (const RadArgs*, RadStream);
int r2d_rad_gemm_w5a16_m64  (const RadArgs*, RadStream);
int r2d_rad_gemm_w4a16asym_m64(const RadArgs*, RadStream);
int r2d_rad_gemm_w4a8i8_tiled(const RadArgs*, RadStream);
int r2d_rad_gemm_w5a8i8_tiled(const RadArgs*, RadStream);
int r2d_rad_givens_dense_quant(const RadArgs*, RadStream);
int r2d_rad_gemm_w8a16_m64  (const RadArgs*, RadStream);
int r2d_rad_gemm_w4a8_m64   (const RadArgs*, RadStream);
int r2d_rad_gemm_w4a8_tiled (const RadArgs*, RadStream);
int r2d_rad_gemm_w4a8_prefill(const RadArgs*, RadStream);
int r2d_rad_gemm_w8a8_m64   (const RadArgs*, RadStream);
int r2d_rad_gemm_w8a8_tiled (const RadArgs*, RadStream);
int r2d_rad_gemm_w2a8       (const RadArgs*, RadStream);
int r2d_rad_gemm_mxfp4a8_m64(const RadArgs*, RadStream);
int r2d_rad_gemm_mxfp4a8_tiled(const RadArgs*, RadStream);
int64_t r2d_rad_gemm_mxfp4a8_tiled_scratch(const RadArgs*);
int64_t r2d_rad_gemm_mxfp4a8_tiled_plane_scratch(const RadArgs*);
int r2d_rad_gemm_mxfp4a8_decode(const RadArgs*, RadStream);
int64_t r2d_rad_gemm_mxfp4a8_decode_scratch(const RadArgs*);
int r2d_rad_gemm_mxfp4a8_gemv(const RadArgs*, RadStream);
int r2d_rad_gemm_mxfp4a8_gated(const RadArgs*, RadStream);
int64_t r2d_rad_gemm_mxfp4a8_gated_scratch(const RadArgs*);
int r2d_rad_rowtopk         (const RadArgs*, RadStream);
int64_t r2d_rad_rowtopk_scratch(const RadArgs*);
int r2d_rad_rowtopk_merge   (const RadArgs*, RadStream);
int r2d_rad_logit_rerank    (const RadArgs*, RadStream);
int r2d_rad_logit_rerank_i8 (const RadArgs*, RadStream);

/* -- the routed mixture of experts (r2d_moe.hip) --
 *
 * `moe_gemm_q`'s weight operands are tables (RAD_OPD_WTAB): the core resolves a run of declared
 * weights to a device array of per-expert pointers, since after placement a layer's experts are
 * not contiguous. See abi/rad_runtime.h. */
int     r2d_rad_router_topk        (const RadArgs*, RadStream);
int     r2d_rad_moe_scatter        (const RadArgs*, RadStream);
int     r2d_rad_router_topk_scatter(const RadArgs*, RadStream);
/* The router GEMM, selection and sort in one launch, optionally with the shared gate. init takes
 * the instance's arrival counter (r2d_moe.hip, "the arrival counter") and fini returns it; a
 * launch with no instance is refused. */
int  r2d_rad_router_gemm_topk_scatter_init(const RadParam*, int, int rank, int world, void** out);
void r2d_rad_router_gemm_topk_scatter_fini(void*);
int     r2d_rad_router_gemm_topk_scatter(const RadArgs*, RadStream);
int64_t r2d_rad_moe_scatter_scratch(const RadArgs*);
int     r2d_rad_moe_gemm_q         (const RadArgs*, RadStream);
/* Scratch for the run map that aligns the prefill form. Zero in the decode band and for a shape
 * whose parameters do not describe one, so a caller that never asks still gets a correct uniform
 * grid. */
int64_t r2d_rad_moe_gemm_q_scratch (const RadArgs*);
int64_t r2d_rad_moe_gemm_w4a8_scratch(const RadArgs*);
/* The same grouped GEMM with a 4-bit expert weight: same operands, schema and inner loop; only the
 * LDS staging and scale grid differ. See r2d_layout.cpp's moe w4 section for the stored plane. */
int     r2d_rad_moe_gemm_w4a8      (const RadArgs*, RadStream);
/* `moe_gemm_q_mod4`: the same two kernels over four classes of experts, by the expert's number
 * mod 4. The scratch hooks are the two-class ones. */
int     r2d_rad_moe_gemm_q_mod4    (const RadArgs*, RadStream);
int     r2d_rad_moe_gemm_w4a8_mod4 (const RadArgs*, RadStream);
int     r2d_rad_moe_gemm_i8a8        (const RadArgs*, RadStream);
int     r2d_rad_moe_gemm_i8a8_mod4   (const RadArgs*, RadStream);
int     r2d_rad_moe_gemm_w4a8i8      (const RadArgs*, RadStream);
int     r2d_rad_moe_gemm_w4a8i8_mod4 (const RadArgs*, RadStream);
/* IQR weights (r2d_gemm_iqr.hip, r2d_moe_iqr.hip) and their layouts (r2d_iqr_layout.cpp). */
int     r2d_init_iqr_wcache    (const RadParam*, int, int, int, void**);
void    r2d_fini_iqr_wcache    (void*);
int     r2d_rad_gemm_iqr_m64   (const RadArgs*, RadStream);
int     r2d_rad_gemm_iqr_multi (const RadArgs*, RadStream);
int     r2d_rad_gemm_iqr_tiled (const RadArgs*, RadStream);
int64_t r2d_rad_gemm_iqr_multi_scratch(const RadArgs*);
int64_t r2d_rad_gemm_iqr_scratch(const RadArgs*);
int     r2d_rad_gemm_iqr_gated (const RadArgs*, RadStream);
int64_t r2d_rad_gemm_iqr_gated_scratch(const RadArgs*);
int     r2d_rad_layout_iqr_multi(const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, RadLayout*);
int     r2d_rad_relayout_iqr_multi(const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, void*, int64_t);
int     r2d_rad_unrelayout_iqr_multi(const RadParam*, int, int, const RadEncoding*, const int*,
                                     const void*, int64_t, const RadTensor*, int);
int     r2d_rad_moe_gemm_iqr      (const RadArgs*, RadStream);
int     r2d_rad_moe_gemm_iqr_mod4 (const RadArgs*, RadStream);
int64_t r2d_rad_moe_gemm_iqr_scratch(const RadArgs*);
/* `moe_gemm` at bf16: one weight table of the checkpoint's row-major planes, no scales. Same
 * grouping and three forms; its scratch hook sizes the same run map. */
int     r2d_rad_moe_gemm_bf16      (const RadArgs*, RadStream);
int64_t r2d_rad_moe_gemm_bf16_scratch(const RadArgs*);
int     r2d_rad_moe_gather         (const RadArgs*, RadStream);
int     r2d_rad_scale_rows         (const RadArgs*, RadStream);
int64_t r2d_rad_moe_gather_scratch (const RadArgs*);

/* -- quantisation, norms and the fusions (r2d_*quant*.hip, r2d_qk_norm_rope_gate.hip) -- */
int r2d_rad_add_rmsnorm           (const RadArgs*, RadStream);
int r2d_rad_prefetch              (const RadArgs*, RadStream);
int r2d_rad_layout_any(const RadParam*, int, int, const RadEncoding*, const int*,
                       const RadTensor*, int, RadLayout*);
int r2d_rad_ar_rmsnorm_quant_i8   (const RadArgs*, RadStream);
int r2d_rad_ar_rmsnorm_quant_i8g(const RadArgs*, RadStream);
int r2d_rad_ar_rmsnorm_quant_i8_4rank(const RadArgs*, RadStream);
int r2d_rad_rmsnorm_quant_i8      (const RadArgs*, RadStream);
int r2d_rad_rmsnorm_quant_i8g(const RadArgs*, RadStream);
int r2d_rad_qk_norm_rope_gate     (const RadArgs*, RadStream);
int r2d_rad_qk_norm_rope_gate_kv_store(const RadArgs*, RadStream);
int r2d_rad_qk_norm_rope_gate_kv_store_streamed(const RadArgs*, RadStream);
int r2d_rad_qk_norm_rope_gate_kv_store_fp8v4(const RadArgs*, RadStream);
int r2d_rad_qk_norm_rope_gate_kv_store_k6v4(const RadArgs*, RadStream);
int r2d_rad_rope_table            (const RadArgs*, RadStream);

/* -- block-scaled fp8, and the device sampler (r2d_gemm_fp8*.hip / r2d_fp8_layout.cpp) --
 *
 * These return a negative code instead of throwing, unlike the rest of libr2d's GEMMs, so their
 * shims carry no R2D_TRY. */
int r2d_rad_gemm_fp8a16_m1  (const RadArgs*, RadStream);
int r2d_rad_gemm_fp8a8_m16  (const RadArgs*, RadStream);
int r2d_rad_gemm_fp8a8_gated_m16(const RadArgs*, RadStream);
int64_t r2d_rad_gemm_fp8a8_gated_m16_scratch(const RadArgs*);
int r2d_rad_gemm_fp8a8_bias_m16(const RadArgs*, RadStream);
int64_t r2d_rad_gemm_fp8a8_m16_scratch(const RadArgs*);
int64_t r2d_rad_gemm_fp8a8_tiled_scratch(const RadArgs*);
int64_t r2d_rad_gemm_mxfp4a8_m64_scratch(const RadArgs*);
int r2d_rad_gemm_fp8a8_tiled(const RadArgs*, RadStream);
int r2d_rad_gemm_i8a8_m16  (const RadArgs*, RadStream);
int64_t r2d_rad_gemm_i8a8_m16_scratch(const RadArgs*);
int r2d_rad_logits_gemm_i8(const RadArgs*, RadStream);
int r2d_rad_logits_gemm_iqr(const RadArgs*, RadStream);
/* `logits_gemm_vocab`: the head as width classes of the vocabulary's rows (r2d_logits_vocab.hip). */
int r2d_rad_logits_gemm_vocab(const RadArgs*, RadStream);
int64_t r2d_rad_logits_gemm_vocab_scratch(const RadArgs*);
int r2d_rad_logit_rerank_iqr(const RadArgs*, RadStream);
int r2d_rad_gemm_i8a8_tiled(const RadArgs*, RadStream);
int r2d_rad_gemm_i8a8_rb8_tiled(const RadArgs*, RadStream);
int r2d_rad_gemm_i8a8_rb32_tiled(const RadArgs*, RadStream);
int r2d_rad_quant_act_i8g(const RadArgs*, RadStream);
int r2d_rad_had_quant_act_i8g(const RadArgs*, RadStream);
int r2d_rad_quant_act_fp8   (const RadArgs*, RadStream);
int r2d_rad_had_quant_act_fp8 (const RadArgs*, RadStream);
int r2d_rad_givens_rotate (const RadArgs*, RadStream);
int r2d_rad_rmsnorm_quant_fp8(const RadArgs*, RadStream);
int r2d_rad_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int r2d_rad_rmsnorm_post_had_quant_i8g(const RadArgs*, RadStream);
int r2d_rad_gated_quant_fp8 (const RadArgs*, RadStream);
int r2d_rad_gated_had_quant_fp8(const RadArgs*, RadStream);
int r2d_rad_gated_had_quant_i8g(const RadArgs*, RadStream);
int r2d_rad_gate_quant_fp8  (const RadArgs*, RadStream);
int r2d_rad_gate_had_quant_i8g(const RadArgs*, RadStream);
int r2d_rad_qsa_score       (const RadArgs*, RadStream);
int r2d_rad_qsa_select      (const RadArgs*, RadStream);
int64_t r2d_rad_qsa_select_scratch(const RadArgs*);
int r2d_rad_kv_store_streamed(const RadArgs*, RadStream);
int r2d_rad_qsa_work_bkey_tail(const RadArgs*, RadStream);
int r2d_rad_logits_gemm_fp8 (const RadArgs*, RadStream);

/* -- what each weight-reading kernel stores, from a weight's canonical planes --
 *
 * RadLayoutFn / RadRelayoutFn / RadUnrelayoutFn (rad_abi.h, spec §4.3). r2d_fp8_layout.cpp holds
 * the fp8 families (block-fp8 codes in fragment order; the lm_head, hyper-connection and MTP rows
 * with scales in each row's tail), r2d_layout.cpp the packed integer ones. Each refuses an
 * encoding its kernel does not read. A family whose kernel reads the canonical plane unchanged
 * (the row-major fp8 matvec, the fp8 experts) has only the layout hook, to check its input. */
#define R2D_HOOKS(name)                                                                         \
    int r2d_rad_layout_##name(const RadParam*, int, int, const RadEncoding*, const int*,       \
                              const RadTensor*, int, RadLayout*);                              \
    int r2d_rad_relayout_##name(const RadParam*, int, int, const RadEncoding*, const int*,     \
                                const RadTensor*, int, void*, int64_t);                        \
    int r2d_rad_unrelayout_##name(const RadParam*, int, int, const RadEncoding*, const int*,   \
                                  const void*, int64_t, const RadTensor*, int);
R2D_HOOKS(fp8_block)
R2D_HOOKS(i8_block)
R2D_HOOKS(iqr)
R2D_HOOKS(iqr_logits)
R2D_HOOKS(iqr_vocab)
R2D_HOOKS(moe_iqr)
R2D_HOOKS(moe_iqr_mod4)
R2D_HOOKS(fp8_logits)
R2D_HOOKS(i8_logits)
R2D_HOOKS(hc_e4m3)
R2D_HOOKS(mtp_e4m3)
R2D_HOOKS(w4)
R2D_HOOKS(w2a8)
R2D_HOOKS(moe_w4)
R2D_HOOKS(moe_w4_mod4)
#undef R2D_HOOKS
int r2d_rad_layout_fp8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, RadLayout*);
int r2d_rad_layout_embed_q(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, RadLayout*);
int r2d_rad_layout_moe_fp8(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, RadLayout*);
int r2d_rad_layout_moe_fp8_mod4(const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, RadLayout*);
int r2d_rad_layout_moe_i8(const RadParam*, int, int, const RadEncoding*, const int*,
                          const RadTensor*, int, RadLayout*);
int r2d_rad_layout_moe_i8_mod4(const RadParam*, int, int, const RadEncoding*, const int*,
                               const RadTensor*, int, RadLayout*);
int r2d_rad_layout_i8_rowmajor(const RadParam*, int, int, const RadEncoding*, const int*,
                               const RadTensor*, int, RadLayout*);
int r2d_rad_layout_w8a16(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, RadLayout*);
int r2d_rad_layout_w8a8(const RadParam*, int, int, const RadEncoding*, const int*,
                        const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_w8a16(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, void*, int64_t);
int r2d_rad_relayout_w8a8(const RadParam*, int, int, const RadEncoding*, const int*,
                          const RadTensor*, int, void*, int64_t);
int r2d_rad_layout_w5(const RadParam*, int, int, const RadEncoding*, const int*,
                      const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_w5(const RadParam*, int, int, const RadEncoding*, const int*,
                        const RadTensor*, int, void*, int64_t);
int r2d_rad_unrelayout_w5(const RadParam*, int, int, const RadEncoding*, const int*,
                          const void*, int64_t, const RadTensor*, int);
int r2d_rad_layout_gdense(const RadParam*, int, int, const RadEncoding*, const int*,
                          const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_gdense(const RadParam*, int, int, const RadEncoding*, const int*,
                            const RadTensor*, int, void*, int64_t);
/* conv2d_nhwc's weight, PyTorch's [cout][cin][k][k] stored tap-major [cout][k][k][cin]
 * (r2d_layout.cpp). */
int r2d_rad_layout_conv_tap(const RadParam*, int, int, const RadEncoding*, const int*,
                            const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_conv_tap(const RadParam*, int, int, const RadEncoding*, const int*,
                              const RadTensor*, int, void*, int64_t);
int r2d_rad_unrelayout_conv_tap(const RadParam*, int, int, const RadEncoding*, const int*,
                                const void*, int64_t, const RadTensor*, int);
/* conv3d_ndhwc's weight, PyTorch's [cout][cin][kt][k][k] stored tap-major [cout][kt][k][k][cin]
 * (r2d_layout.cpp). */
int r2d_rad_layout_conv3d_tap(const RadParam*, int, int, const RadEncoding*, const int*,
                              const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_conv3d_tap(const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, void*, int64_t);
int r2d_rad_unrelayout_conv3d_tap(const RadParam*, int, int, const RadEncoding*, const int*,
                                  const void*, int64_t, const RadTensor*, int);
/* conv1d's weight, PyTorch's [cout][cin][k] stored [cout][k][cin], and conv_t1d's, PyTorch's
 * [cin][cout][2s] stored [s][cout][2][cin] (r2d_layout.cpp). */
int r2d_rad_layout_conv1d_tap(const RadParam*, int, int, const RadEncoding*, const int*,
                              const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_conv1d_tap(const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, void*, int64_t);
int r2d_rad_unrelayout_conv1d_tap(const RadParam*, int, int, const RadEncoding*, const int*,
                                  const void*, int64_t, const RadTensor*, int);
int r2d_rad_layout_convt_phase(const RadParam*, int, int, const RadEncoding*, const int*,
                               const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_convt_phase(const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, void*, int64_t);
int r2d_rad_unrelayout_convt_phase(const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);
int r2d_rad_layout_mxfp4(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_mxfp4(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, void*, int64_t);
int r2d_rad_layout_mxfp4_gated(const RadParam*, int, int, const RadEncoding*, const int*,
                               const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_mxfp4_gated(const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, void*, int64_t);
int r2d_rad_layout_givens_pairs(const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_givens_pairs(const RadParam*, int, int, const RadEncoding*, const int*,
                                  const RadTensor*, int, void*, int64_t);
int r2d_rad_unrelayout_givens_pairs(const RadParam*, int, int, const RadEncoding*, const int*,
                                    const void*, int64_t, const RadTensor*, int);

/* -- the small bf16 model ops (r2d_model_bf16.hip) --
 *
 * The embedding gather, norm, adds, rotary and KV scatter. Required because the buffers are in
 * VRAM and an op with no device launch is a fatal issue. `logits_gemm` is declared with them. */
int r2d_rad_embed_lookup    (const RadArgs*, RadStream);
/* The quantised gather (embed_lookup_q) for the n-gram table, read from VRAM or from pinned host
 * memory over the link. */
int r2d_rad_embed_lookup_q  (const RadArgs*, RadStream);
int r2d_rad_cast            (const RadArgs*, RadStream);
int r2d_rad_gather_rows     (const RadArgs*, RadStream);
int r2d_rad_gather_rows_u8  (const RadArgs*, RadStream);
int r2d_rad_scatter_rows_u8 (const RadArgs*, RadStream);
int r2d_rad_scatter_rows_bf16(const RadArgs*, RadStream);
int r2d_rad_rmsnorm         (const RadArgs*, RadStream);
int r2d_rad_rmsnorm_p       (const RadArgs*, RadStream);
int r2d_rad_add             (const RadArgs*, RadStream);
int r2d_rad_mul             (const RadArgs*, RadStream);
int r2d_rad_mul_weight      (const RadArgs*, RadStream);
int r2d_rad_softmax2(const RadArgs*, RadStream);
int r2d_rad_sigmoid         (const RadArgs*, RadStream);
int r2d_rad_fill            (const RadArgs*, RadStream);
int r2d_rad_logit_softcap   (const RadArgs*, RadStream);
int r2d_rad_scale           (const RadArgs*, RadStream);
int r2d_rad_silu_mul        (const RadArgs*, RadStream);
/* SiTU over a fused gate_up (r2d_situ.hip). */
/* Inkling 2's per-group L2 clip (r2d_l2_clip_bf16.hip). */
/* Block attention residuals (r2d_attn_res.hip). */
/* Inkling 2's attn_paged_rel: a relative-position bias and a sink logit per row (r2d_attn_rel.hip),
 * head_dim 128, a bf16 or int8 cache. */
int     r2d_rad_attn_rel_h128_bf16kv(const RadArgs*, RadStream);
int     r2d_rad_attn_rel_h128_i8kv  (const RadArgs*, RadStream);
int64_t r2d_rad_attn_rel_scratch    (const RadArgs*);
int r2d_shape_attn_paged_rel (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_rad_fp8_f32scale(const RadArgs*, RadStream);
int r2d_rad_moe_fp8_f32scale(const RadArgs*, RadStream);
int r2d_layout_fp8_f32scale(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, RadLayout*);
int r2d_rad_gemm_nt_f32(const RadArgs*, RadStream);
int r2d_shape_gemm_nt_f32(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_mla_project(const RadArgs*, RadStream);
int r2d_shape_mla_project(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_dsa_score(const RadArgs*, RadStream);
int r2d_shape_dsa_score(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_mla_attn(const RadArgs*, RadStream);
int64_t r2d_rad_mla_attn_scratch(const RadArgs*);
int r2d_rad_mla_attn_matrix(const RadArgs*, RadStream);
int64_t r2d_rad_mla_attn_matrix_scratch(const RadArgs*);
int r2d_rad_mla_attn_rows(const RadArgs*, RadStream);
int r2d_shape_mla_attn(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_router_sigmoid_topk(const RadArgs*, RadStream);
int r2d_shape_router_sigmoid_topk(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_router_sigmoid_topk_scatter(const RadArgs*, RadStream);
int r2d_rad_moe_scatter_inv(const RadArgs*, RadStream);
int r2d_shape_moe_scatter_inv(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_moe_gather_inv(const RadArgs*, RadStream);
int r2d_shape_moe_gather_inv(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_router_sigmoid_topk_scatter(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_gelu_mul        (const RadArgs*, RadStream);
/* -- the vision tower's ops (r2d_vit_bf16.hip) -- */
int r2d_rad_gemm_nt_bias    (const RadArgs*, RadStream);
/* gemm_nt_bias at f32 (r2d_gemm_f32_nt_bias.hip). */
int r2d_rad_kv_store        (const RadArgs*, RadStream);
int r2d_rad_kv_store_fp8    (const RadArgs*, RadStream);
int r2d_rad_kv_store_fp8v4  (const RadArgs*, RadStream);
int r2d_rad_kv_store_k6v4   (const RadArgs*, RadStream);
int r2d_rad_logits_gemm     (const RadArgs*, RadStream);
int r2d_rad_logits_gemm_cols(const RadArgs*, RadStream);

/* -- operand descriptions (r2d_shapes.cpp, pure host) --
 *
 * `RadKernelInfo::opd_shape`: the size and allowed contents of operand i of this op at this
 * geometry. One function per op, not per row, because the description belongs to the operand list,
 * not the tiling: all six `attn_paged` rows share one and read the cache width off `kv_dtype`.
 * Where rows genuinely differ they take different functions, or carry NULL and are skipped by name
 * (`logits_gemm`'s fp8 row). r2d_shapes.cpp's header lists every decline and its reason.
 *
 * Pure host code called before allocation, so like r2d_rows.cpp and r2d_layout.cpp it includes
 * neither halo.h nor <hip/hip_runtime.h>. */
int r2d_shape_embed_lookup   (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_embed_lookup_q (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gather_rows    (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gather_rows_u8 (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_scatter_rows_u8(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_cast           (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_rmsnorm        (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_hc_enter       (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_moe_mxfp4(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_mtp_enter      (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_hc_read        (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_hc_write_read  (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_hc_gather_write_read(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_hc_write       (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_hc_project     (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_binary         (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_mul_weight     (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_scatter_rows_bf16(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gemm_nt_bias   (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_unary          (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_fill           (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_silu_mul       (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_rope           (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_kv_store       (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_kv_store_streamed (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_logits_gemm    (const RadParam*, int, int operand, RadOpdDesc*);

int r2d_shape_attn_paged        (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_attn_paged_sink   (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_mla_attn_paged(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_attn_paged_gate_quant(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_qk_norm_rope_gate (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_qk_norm_rope_gate_kv_store(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_add_rmsnorm(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_qk_norm_rope_gate_kv_store_streamed(const RadParam*, int, int operand,
                                                  RadOpdDesc*);
int r2d_shape_rope_table        (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gdn_gated_rmsnorm (const RadParam*, int, int operand, RadOpdDesc*);

int r2d_shape_all_reduce           (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_all_gather           (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_all_gather_pack      (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_ar_reduce_scatter    (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_ar_ln_had_quant_i8   (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_ar_rmsnorm_quant_fp8 (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_ar_rmsnorm_had_quant_i8g (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_ar_hc_write          (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_ar_gather_hc_write   (const RadParam*, int, int operand, RadOpdDesc*);

int r2d_shape_gemm_nt        (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gemm_nt_q      (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gemm_nt_q_bias (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gemm_nt_q_gated(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_row_topk       (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_router_topk    (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_router_topk_scatter(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_router_gemm_topk_scatter(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_moe_scatter    (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_moe_gemm_q     (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_moe_gemm_q_mod4(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_moe_gemm_i8     (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_moe_gemm_i8_mod4(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_moe_gather     (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_scale_rows     (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_scale          (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_row_topk_merge (const RadParam*, int, int operand, RadOpdDesc*);

int r2d_shape_quant_act_fp8      (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_rmsnorm_quant_fp8  (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gated_quant_fp8    (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_rmsnorm_had_quant_i8g (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_rmsnorm_post_had_quant_i8g (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gated_had_quant_i8g   (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_gate_quant_fp8     (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_qsa_score          (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_qsa_select         (const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_qsa_work_bkey_tail (const RadParam*, int, int operand, RadOpdDesc*);

int r2d_shape_dflash_conv_had_quant_i8g(const RadParam*, int, int operand, RadOpdDesc*);
int r2d_shape_dflash_conv_add_rmsnorm  (const RadParam*, int, int operand, RadOpdDesc*);

/* -- declared fusions (r2d_fuse.cpp, pure host) --
 *
 * `RadKernelInfo::replaces`: the chain of conventional ops this kernel computes in one launch, so a
 * tool can run the chain on this plugin's own unfused rows and compare bytes. One function per
 * fused row, not per op: two rows of one op could fold different things.
 *
 * Only some rows declare one. r2d_fuse.cpp's header lists each decline with the libr2d line that
 * decides it: the int8 rotated family runs its Hadamard before the norm closes and keeps the
 * product in f32, so `silu_mul` + `had_quant_act_i8` is a different function, and
 * `ar_ln_had_quant_i8` reduces without the bf16 round its unfused pair stores. A chain that is only
 * close publishes no hook, because a false failure is worse than a skip.
 *
 * Pure host code, like r2d_rows.cpp, r2d_layout.cpp and r2d_shapes.cpp. */
int r2d_fuse_rmsnorm_quant_fp8   (const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_gated_quant_fp8     (const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_router_sigmoid_topk_scatter(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_gate_quant_fp8      (const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_gemm_nt_q_gated     (const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_gemm_nt_q_gated_mx  (const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_gdn_conv_recurrent_update(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_qk_norm_rope_gate_kv_store(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_add_rmsnorm(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_qk_norm_rope_gate_kv_store_streamed(const RadParam*, int, uint64_t, int,
                                                 RadFuseStep*);
int r2d_fuse_ar_rmsnorm_quant_fp8(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_ar_gather_hc_write  (const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_attn_paged_gate_quant(const RadParam*, int, uint64_t, int, RadFuseStep*);
int r2d_fuse_attn_paged_gate_had_quant(const RadParam*, int, uint64_t, int, RadFuseStep*);

/* -- libr4d's model-specific and media rows, ported (2026-11-17) --
 * Nemotron / embed_attn seam (r2d_nemotron_bf16.hip). */
int r2d_rad_embed_attn(const RadArgs*, RadStream);
int64_t r2d_nemotron_scratch(const RadArgs*);
/* The video encoder's tiling (r2d_video.hip) and the upscaler's conditioning noise. */
/* ple_conv's bias form, the short-row op names, the segment pools. */
int r2d_rad_rmsnorm_rows    (const RadArgs*, RadStream);
int r2d_rad_rope_rows       (const RadArgs*, RadStream);

int     r2d_rad_attn_dense_rope_h64   (const RadArgs*, RadStream);
int     r2d_rad_attn_window_small_h64_gqa7_bf16(const RadArgs*, RadStream);
int     r2d_rad_ngram_ids             (const RadArgs*, RadStream);

int     r2d_rad_ar_mhc_wide_init      (const RadParam*, int, int rank, int world, void** out);
int     r2d_rad_ar_mhc_wide_host_init (const RadParam*, int, int rank, int world, void** out);
int     r2d_rad_ar_mhc_post_collapse_rmsnorm(const RadArgs*, RadStream);
int     r2d_rad_ar_mhc_post_3rank     (const RadArgs*, RadStream);
int     r2d_rad_ar_mhc_post_4rank     (const RadArgs*, RadStream);
int     r2d_shape_mhc_post            (const RadParam*, int, int operand, RadOpdDesc*);
int     r2d_shape_ar_mhc_post_collapse_rmsnorm(const RadParam*, int, int operand, RadOpdDesc*);
int     r2d_fuse_ar_mhc_post_collapse_rmsnorm (const RadParam*, int, uint64_t, int, RadFuseStep*);

#include "r2d_ds41_elem.h"
#include "r2d_ds41_sparse.h"
#include "r2d_ds41_ggml.h"
#include "r2d_ds41_walk.h"

/* Mistral 5 / NemoChonk wave32 kernels (r2d_nemochonk.hip). */
int r2d_rad_wide_res_init        (const RadArgs*, RadStream);
int r2d_rad_wide_res_read_rmsnorm(const RadArgs*, RadStream);
int r2d_rad_wide_res_write       (const RadArgs*, RadStream);
int r2d_rad_clamped_relu2        (const RadArgs*, RadStream);
int r2d_rad_gdp_conv_step        (const RadArgs*, RadStream);
int r2d_rad_gdp_recurrence       (const RadArgs*, RadStream);
int r2d_rad_gdp_rmsnorm_gated    (const RadArgs*, RadStream);
int r2d_rad_quant_fp8_pow2       (const RadArgs*, RadStream);
int r2d_rad_dsa_index_store      (const RadArgs*, RadStream);
int r2d_rad_dsa_token_score      (const RadArgs*, RadStream);
int r2d_rad_dsa_token_select     (const RadArgs*, RadStream);
int r2d_rad_sparse_mqa_attn      (const RadArgs*, RadStream);
int64_t r2d_rad_sparse_mqa_attn_scratch(const RadArgs*);
/* Hy4 / Hy4.1-flash ops ported from libr4d */
int     r2d_rad_engram_norm               (const RadArgs*, RadStream);
int     r2d_rad_engram_gate               (const RadArgs*, RadStream);
int     r2d_rad_engram_gate_ihc_attn      (const RadArgs*, RadStream);
int     r2d_rad_ihc_pre                   (const RadArgs*, RadStream);
int     r2d_rad_ihc_post                  (const RadArgs*, RadStream);
int     r2d_rad_rmsnorm_ihc_junction      (const RadArgs*, RadStream);
int     r2d_rad_gate_mul                  (const RadArgs*, RadStream);
int     r2d_rad_idx_pool_gated            (const RadArgs*, RadStream);
int     r2d_rad_idx_pool_gated_fp8        (const RadArgs*, RadStream);
int     r2d_rad_idx_pool_gated_i8         (const RadArgs*, RadStream);
int     r2d_rad_idx_score                 (const RadArgs*, RadStream);
int     r2d_rad_mla_project_kv            (const RadArgs*, RadStream);
int     r2d_rad_mla_expand_gate           (const RadArgs*, RadStream);
int     r2d_rad_mla_expand_gate_had_quant_i8g(const RadArgs*, RadStream);
int     r2d_rad_mla_kv_split              (const RadArgs*, RadStream);
int     r2d_rad_mla_attn_paged_sink       (const RadArgs*, RadStream);
int64_t r2d_rad_mla_attn_paged_sink_scratch(const RadArgs*);
int     r2d_rad_mla_attn_sel_sink         (const RadArgs*, RadStream);
int64_t r2d_rad_mla_attn_sel_sink_scratch (const RadArgs*);
int     r2d_rad_attn_kv_sink_h256         (const RadArgs*, RadStream);
int     r2d_rad_swiglu_clamped_had_quant_i8g(const RadArgs*, RadStream);
int     r2d_shape_attn_kv_sink            (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_engram_gate             (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_engram_gate_ihc_attn    (const RadParam*, int, int, RadOpdDesc*);
int     r2d_rad_dfly_sel                  (const RadArgs*, RadStream);
int     r2d_shape_dfly_sel                (const RadParam*, int, int, RadOpdDesc*);
int     r2d_rad_engram_ids                (const RadArgs*, RadStream);
int     r2d_rad_engram_ids_multi          (const RadArgs*, RadStream);
int     r2d_shape_engram_ids              (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_engram_ids_multi        (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_engram_norm             (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_gate_mul                (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_ihc_post                (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_ihc_pre                 (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_mla_attn_paged_sink     (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_mla_attn_sel_sink       (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_mla_expand_gate         (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_mla_expand_gate_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_mla_kv_split            (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_mla_project_kv          (const RadParam*, int, int, RadOpdDesc*);
int     r2d_shape_rmsnorm_ihc_junction    (const RadParam*, int, int, RadOpdDesc*);

}  /* extern "C" */

#endif /* RAD_R2D_PLUGIN_H */
