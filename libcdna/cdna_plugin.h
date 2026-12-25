/* cdna_plugin.h -- declarations shared between cdna_rows.cpp, cdna_shapes.cpp, and the .hip shims.
 *
 * Host C++ only: does not include hip_runtime.h.
 */
#ifndef CDNA_PLUGIN_H
#define CDNA_PLUGIN_H

#include "rad_abi.h"
#include "rad_plugin.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    CDNA_PRIO_ONLY            = 10,
    CDNA_PRIO_ATTN_PREFILL    = 10,
    CDNA_PRIO_ATTN_DECODE     = 20,
    CDNA_PRIO_GEMM_TILED      = 10,
    CDNA_PRIO_GEMM_M16        = 20,
    CDNA_PRIO_GEMM_SKINNY     = 20,
    CDNA_PRIO_GEMM_FP8_TILED  = 10,
    CDNA_PRIO_GEMM_FP8_M16    = 20,
};

enum {
    CDNA_FP8_BLOCK     = 128,
    CDNA_I8_GROUP      = 128,
    CDNA_I8_GROUP_WIDE = 256,
    CDNA_W2_GROUP      = 128,
    CDNA_W4_GROUP      = 128,
};

struct CdnaGemmCfg  { int sk, kb, nt, impl; };
struct CdnaSplitCfg { int splits; };
struct CdnaMvCfg    { int rb; };

void cdna_cfg_gemm (const RadArgs* a, CdnaGemmCfg*  out);
void cdna_cfg_split(const RadArgs* a, CdnaSplitCfg* out);
void cdna_cfg_mv   (const RadArgs* a, CdnaMvCfg*    out);

/* ---- RadLaunchFn / RadScratchFn / RadLayoutFn / RadRelayoutFn entry points ------------------ */

/* cdna_model_bf16.hip */
int cdna_rad_rmsnorm_quant_fp8    (const RadArgs*, RadStream);
int cdna_rad_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);

/* cdna_gdn_*.hip */
int cdna_rad_gdn_conv_update           (const RadArgs*, RadStream);
int cdna_rad_gdn_kkt_solve             (const RadArgs*, RadStream);
int cdna_rad_gdn_chunk_scan            (const RadArgs*, RadStream);
int cdna_rad_gdn_recurrent_update      (const RadArgs*, RadStream);
int cdna_rad_gdn_conv_recurrent_update (const RadArgs*, RadStream);
int64_t cdna_rad_gdn_conv_recurrent_update_scratch(const RadArgs*);

/* cdna_gdp*.hip (NemoChonk's gated DeltaProduct mixer) */
int cdna_rad_gdp_update  (const RadArgs*, RadStream);
int cdna_rad_gdp_chunk   (const RadArgs*, RadStream);
int cdna_rad_ple_conv_w4 (const RadArgs*, RadStream);
int cdna_rad_gdp_gate_norm_had_quant_i8g(const RadArgs*, RadStream);
int cdna_rad_relu2_clamped_quant_fp8(const RadArgs*, RadStream);
int cdna_rad_relu2_clamped_had_quant_i8g(const RadArgs*, RadStream);
int cdna_rad_gate_had_quant_i8g(const RadArgs*, RadStream);
int cdna_rad_attn_paged_rel_h128_gqa3(const RadArgs*, RadStream);
int cdna_rad_sconv_res(const RadArgs*, RadStream);
int cdna_rad_sconv_res_add(const RadArgs*, RadStream);
int cdna_rad_attn_res_mix(const RadArgs*, RadStream);
int64_t cdna_rad_loop_ctl_scratch(const RadArgs*);
int cdna_rad_loop_ctl(const RadArgs*, RadStream);
int cdna_rad_loop_ctl_blend(const RadArgs*, RadStream);
int cdna_rad_plane_copy(const RadArgs*, RadStream);
int cdna_rad_kv_clip_norm_store(const RadArgs*, RadStream);
int cdna_rad_qr_l2_clip(const RadArgs*, RadStream);
int cdna_rad_attn_res_mix3(const RadArgs*, RadStream);
int cdna_shape_loop_ctl(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_loop_ctl_blend(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_kv_clip_norm_store(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_qr_l2_clip(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_attn_res_mix3(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_attn_res_mix4(const RadParam*, int, int, RadOpdDesc*);
int cdna_rad_attn_res_mix4(const RadArgs*, RadStream);
int64_t cdna_rad_attn_paged_rel_h128_gqa3_scratch(const RadArgs*);
int cdna_shape_relu2_clamped_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int cdna_rad_gemm_nt_q_quant_fp8(const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_relu2_had_i8g(const RadArgs*, RadStream);
int64_t cdna_rad_gemm_nt_q_epi_scratch(const RadArgs*);
int cdna_rad_wres_read_had_quant_i8g(const RadArgs*, RadStream);
int cdna_rad_wres_read_had_quant_i8g_dual(const RadArgs*, RadStream);
int cdna_shape_wres_read_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_wres_read_had_quant_i8g_dual(const RadParam*, int, int, RadOpdDesc*);
int cdna_rad_router_sigmoid_topk_scatter(const RadArgs*, RadStream);
int cdna_rad_router_sigmoid_gemm_topk_scatter(const RadArgs*, RadStream);
int64_t cdna_rad_gdp_update_scratch(const RadArgs*);

/* cdna_quant.hip */
int cdna_rad_quant_act_fp8      (const RadArgs*, RadStream);
int cdna_rad_quant_act_i8g      (const RadArgs*, RadStream);
int cdna_rad_gated_quant_fp8    (const RadArgs*, RadStream);
int cdna_rad_had_quant_act_i8g  (const RadArgs*, RadStream);
int cdna_rad_gated_had_quant_i8g(const RadArgs*, RadStream);
int cdna_rad_dequant            (const RadArgs*, RadStream);
int cdna_layout_dequant         (const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, RadLayout*);
int cdna_relayout_dequant       (const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, void*, int64_t);

/* cdna_vocab_bf16.hip & cdna_gemm_bf16.hip */
int cdna_rad_logits_gemm_bf16  (const RadArgs*, RadStream);
int cdna_rad_logit_rerank      (const RadArgs*, RadStream);
int cdna_rad_hc_enter          (const RadArgs*, RadStream);
int cdna_rad_hc_write          (const RadArgs*, RadStream);
int cdna_rad_moe_scatter       (const RadArgs*, RadStream);
int cdna_rad_moe_gather        (const RadArgs*, RadStream);
int64_t cdna_rad_moe_gather_scratch(const RadArgs*);
int cdna_rad_qsa_score         (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_bf16_smalln(const RadArgs*, RadStream);
int cdna_rad_router_gemm_topk_scatter(const RadArgs*, RadStream);
int cdna_rad_hc_read           (const RadArgs*, RadStream);
int cdna_rad_moe_gemm_w4nl     (const RadArgs*, RadStream);
int cdna_rad_moe_gemm_mxfp4    (const RadArgs*, RadStream);
int cdna_layout_moe_mxfp4      (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int64_t cdna_rad_moe_gemm_w4nl_scratch(const RadArgs*);
int cdna_layout_moe_cb   (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int cdna_relayout_moe_cb (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_moe_cb(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int64_t cdna_rad_hc_read_scratch(const RadArgs*);
int  cdna_rad_hc_write_read(const RadArgs*, RadStream);
int cdna_rad_mtp_enter         (const RadArgs*, RadStream);
int64_t cdna_rad_mtp_enter_scratch(const RadArgs*);
int cdna_layout_hc_mix   (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int cdna_relayout_hc_mix (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_hc_mix(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int cdna_unrelayout_mtp_fc(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int cdna_layout_mtp_fc   (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int cdna_relayout_mtp_fc (const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
#ifdef __cplusplus
}  /* extern "C" */
int cdna_joined_gemm(const void* x, long long ldx, const void* joined, void* y, long long ldy,
                     int M, int N, int K, int y_f32, RadStream s);
int cdna_joined_gemm_splitk(const void* x, long long ldx, const void* joined, void* y, long long ldy,
                            int M, int N, int K, int y_f32, int kz, long long kz_y, RadStream s);
int cdna_layout_scaled_rows(int operand, int opd_a, int opd_b, const RadEncoding* enc,
                            const int* sel, const RadTensor* planes, int n, RadLayout* out);
int cdna_relayout_scaled_rows(int operand, int opd_a, int opd_b, const RadEncoding* enc,
                              const int* sel, const RadTensor* planes, int n_planes, void* dst,
                              int64_t dst_bytes);
#endif
#ifdef __cplusplus
extern "C" {
#endif
int cdna_rad_gemm_nt_bf16_m16  (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_bf16_tiled(const RadArgs*, RadStream);
int cdna_rad_gemm_nt_bias      (const RadArgs*, RadStream);
int64_t cdna_rad_gemm_nt_bf16_m16_scratch(const RadArgs*);
int cdna_layout_logits_head    (const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, RadLayout*);
int cdna_relayout_logits_head  (const RadParam*, int, int, const RadEncoding*, const int*,
                                const RadTensor*, int, void*, int64_t);

/* cdna_gemm_q.hip */
int cdna_rad_gemm_nt_q_fp8a16_m1  (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_fp8a8_m16  (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_fp8a8_tiled(const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_i8a8_m16   (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_i8a8_tiled (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_w4a16_m64  (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_w4a8i8     (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_w4a8       (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_w2a8       (const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_mxfp4a8   (const RadArgs*, RadStream);
int cdna_layout_gemm_nt_q_mxfp4  (const RadParam*, int, int, const RadEncoding*, const int*,
                                  const RadTensor*, int, RadLayout*);
int64_t cdna_rad_gemm_nt_q_fp8a8_m16_scratch(const RadArgs*);
int cdna_layout_gemm_nt_q_fp8_rowmajor  (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, RadLayout*);
int cdna_layout_gemm_nt_q_i8_rowmajor   (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, RadLayout*);
int cdna_relayout_gemm_nt_q_i8_rowmajor (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, void*, int64_t);
int cdna_layout_gemm_nt_q_w4            (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, RadLayout*);
int cdna_relayout_gemm_nt_q_w4          (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_gemm_nt_q_w4        (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const void*, int64_t, const RadTensor*, int);
int cdna_layout_gemm_nt_q_w4s           (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, RadLayout*);
int cdna_relayout_gemm_nt_q_w4s         (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_gemm_nt_q_w4s       (const RadParam*, int, int, const RadEncoding*, const int*,
                                         const void*, int64_t, const RadTensor*, int);

/* cdna_vae2d.hip */
int cdna_rad_conv2d_nhwc (const RadArgs*, RadStream);
int cdna_shape_conv2d_nhwc(const RadParam*, int, int, RadOpdDesc*);

/* cdna_sdsa.hip, cdna_dsa_index.hip: NemoChonk's sparse attention and the DSA indexer */
int cdna_rad_dsa_quant_pow2   (const RadArgs*, RadStream);
int cdna_rad_kv_store_fp8ds   (const RadArgs*, RadStream);
int cdna_rad_dsa_index_store  (const RadArgs*, RadStream);
int cdna_rad_mqa_attn_sparse  (const RadArgs*, RadStream);
int64_t cdna_rad_mqa_attn_sparse_scratch(const RadArgs*);
int cdna_rad_dsa_token_score  (const RadArgs*, RadStream);
int cdna_rad_dsa_token_select (const RadArgs*, RadStream);
int64_t cdna_rad_dsa_token_select_scratch(const RadArgs*);

/* cdna_attn_cross.hip */
int cdna_rad_attn_cross(const RadArgs*, RadStream);
int cdna_rad_attn_dense_mfma(const RadArgs*, RadStream);
int cdna_rad_attn_prefix_self(const RadArgs*, RadStream);

/* cdna_filter_ops.hip */
int cdna_rad_add_scaled     (const RadArgs*, RadStream);
int cdna_rad_pixel_unshuffle(const RadArgs*, RadStream);
int cdna_rad_pixel_shuffle  (const RadArgs*, RadStream);

/* cdna_dat_ops.hip */
int cdna_rad_conv2d_dw     (const RadArgs*, RadStream);
int cdna_rad_attn_swin     (const RadArgs*, RadStream);
int cdna_rad_attn_xca_map  (const RadArgs*, RadStream);
int cdna_rad_attn_xca_apply(const RadArgs*, RadStream);
int cdna_rad_gate_mix      (const RadArgs*, RadStream);
int cdna_rad_pool_rows_wide(const RadArgs*, RadStream);

/* cdna_lora.hip */
int cdna_rad_lora_shrink   (const RadArgs*, RadStream);
int cdna_rad_lora_expand   (const RadArgs*, RadStream);
int cdna_rad_lora_expand_mm (const RadArgs*, RadStream);

/* cdna_gemm_iqr.hip */
int cdna_rad_gemm_nt_q_iqr        (const RadArgs*, RadStream);
int64_t cdna_rad_gemm_nt_q_iqr_scratch(const RadArgs*);
int cdna_layout_gemm_nt_q_iqr     (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, RadLayout*);
int cdna_relayout_gemm_nt_q_iqr   (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_gemm_nt_q_iqr (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);
int cdna_rad_moe_gemm_iqr         (const RadArgs*, RadStream);
int cdna_rad_moe_gemm_iqr_mod4    (const RadArgs*, RadStream);
int64_t cdna_rad_moe_gemm_iqr_scratch(const RadArgs*);
int cdna_layout_moe_iqr           (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, RadLayout*);
int cdna_relayout_moe_iqr         (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_moe_iqr       (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);
int cdna_layout_moe_iqr_mod4      (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, RadLayout*);
int cdna_relayout_moe_iqr_mod4    (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_moe_iqr_mod4  (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);
int cdna_rad_embed_lookup_iqr     (const RadArgs*, RadStream);
int cdna_layout_embed_iqr         (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, RadLayout*);
int cdna_relayout_embed_iqr       (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_embed_iqr     (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);
int cdna_rad_logits_gemm_vocab_iqr(const RadArgs*, RadStream);
int cdna_rad_gemm_nt_q_gated_iqr  (const RadArgs*, RadStream);
int64_t cdna_rad_gemm_nt_q_gated_iqr_scratch(const RadArgs*);
int64_t cdna_rad_logits_gemm_vocab_iqr_scratch(const RadArgs*);
int cdna_layout_vocab_iqr         (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, RadLayout*);
int cdna_relayout_vocab_iqr       (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const RadTensor*, int, void*, int64_t);
int cdna_unrelayout_vocab_iqr     (const RadParam*, int, int, const RadEncoding*, const int*,
                                   const void*, int64_t, const RadTensor*, int);

/* cdna_attn_paged.hip */
#define CDNA_WIN_DECL(hd, gqa)                                                                 \
    int     cdna_rad_attn_win_h##hd##_gqa##gqa        (const RadArgs*, RadStream);             \
    int     cdna_rad_attn_qrow_h##hd##_gqa##gqa       (const RadArgs*, RadStream);             \
    int     cdna_rad_attn_ahead_h##hd##_gqa##gqa      (const RadArgs*, RadStream);             \
    int     cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa (const RadArgs*, RadStream);             \
    int64_t cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch(const RadArgs*);

CDNA_WIN_DECL(128, 1)
CDNA_WIN_DECL(128, 2)
CDNA_WIN_DECL(128, 4)
CDNA_WIN_DECL(128, 8)
CDNA_WIN_DECL(128, 6)
CDNA_WIN_DECL(128, 12)
CDNA_WIN_DECL(128, 16)
CDNA_WIN_DECL(256, 1)
CDNA_WIN_DECL(256, 2)
CDNA_WIN_DECL(256, 4)
CDNA_WIN_DECL(256, 8)
CDNA_WIN_DECL(256, 6)
CDNA_WIN_DECL(256, 12)
CDNA_WIN_DECL(256, 16)
CDNA_WIN_DECL(512, 1)
CDNA_WIN_DECL(512, 2)
CDNA_WIN_DECL(512, 4)
CDNA_WIN_DECL(512, 8)
CDNA_WIN_DECL(512, 16)

#undef CDNA_WIN_DECL

int cdna_rad_attn_dense(const RadArgs*, RadStream);

/* ---- RadShapeFn declarations (cdna_shapes.cpp) ---------------------------------------------- */
int cdna_shape_rmsnorm_quant_fp8    (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_rmsnorm_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gdp_gate_norm_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_unary(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_relu2_clamped_quant_fp8(const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_embed_lookup         (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gemm_nt_bias         (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_attn_dense           (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_attn_cross           (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_quant_act_fp8        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_quant_act_i8g        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gated_quant_fp8      (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gated_had_quant_i8g  (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_dequant              (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_logits_gemm          (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gemm_nt              (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gemm_nt_q_fp8        (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_gemm_nt_q_i8a8       (const RadParam*, int, int, RadOpdDesc*);
int cdna_shape_attn_paged           (const RadParam*, int, int, RadOpdDesc*);


/* NemoChonk (mistrallarge5) elementwise ops: cdna_nemochonk_elem.hip, ported from libr4d. */
int cdna_rad_relu2_clamped(const RadArgs*, RadStream);
int cdna_rad_embed_attn(const RadArgs*, RadStream);
int cdna_rad_gemm_nt_f32(const RadArgs*, RadStream);
int cdna_rad_router_sigmoid_topk(const RadArgs*, RadStream);
int cdna_rad_wres_read(const RadArgs*, RadStream);
int cdna_rad_wres_write(const RadArgs*, RadStream);
int cdna_rad_wres_write_read_rmsnorm(const RadArgs*, RadStream);
int cdna_shape_wres_read(const RadParam*, int, int operand, RadOpdDesc*);
int cdna_shape_wres_write(const RadParam*, int, int operand, RadOpdDesc*);
int cdna_shape_wres_write_read_rmsnorm(const RadParam*, int, int operand, RadOpdDesc*);

#ifdef __cplusplus
}
#endif

#endif /* CDNA_PLUGIN_H */
