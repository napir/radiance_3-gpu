/* r2d_plugin.h -- C entry-point declarations shared by libr2d's row table and HIP units. */
#ifndef R2D_PLUGIN_H
#define R2D_PLUGIN_H

#include "rad_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --- GEMM (r2d_gemm_bf16.hip) --- */
int r2d_rad_gemm_bf16(const RadArgs*, RadStream);
int r2d_shape_gemm_bf16(const RadParam*, int, int, RadOpdDesc*);

/* --- the w8a8 trunk GEMM (r2d_gemm_i8a8h.hip, r2d_layout.cpp) --- */
int r2d_rad_gemm_i8a8h(const RadArgs*, RadStream);
int r2d_rad_gemm_i8a8h_g128(const RadArgs*, RadStream);
int r2d_shape_gemm_i8a8h(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_layout_iq8r(const RadParam*, int, int, const RadEncoding*, const int*,
                        const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_iq8r(const RadParam*, int, int, const RadEncoding*, const int*,
                          const RadTensor*, int, void*, int64_t);

/* --- the biased GEMM the vision tower is built from (r2d_gemm_bias_bf16.hip) --- */
int r2d_rad_gemm_nt_bias(const RadArgs*, RadStream);
int r2d_shape_gemm_nt_bias(const RadParam*, int, int, RadOpdDesc*);

/* --- the grouped GEMM over one unquantised weight table (r2d_moe_gemm.hip) --- */
int r2d_rad_moe_gemm_bf16(const RadArgs*, RadStream);

/* --- the same GEMM at int8 codes, over two tables by parity (r2d_moe_i8.hip) --- */
int r2d_rad_moe_gemm_q_i8(const RadArgs*, RadStream);
int r2d_shape_moe_gemm_q_i8(const RadParam*, int, int, RadOpdDesc*);

/* --- the same GEMM at an IQR computed trellis (r2d_moe_iqr.hip, r2d_iqr_layout.cpp). The weight
 * declares dtype `i8a8h` like the int8 row's, so the two are separated by the LAYOUT HOOK and not
 * by a constraint: a trellis expert selects five planes and an int8 one two, and weight_refusal
 * refuses each row at the other's form by name (a hookless device row reads one plane as stored,
 * core/plugin/select.cpp's weight_refusal). --- */
int r2d_rad_moe_gemm_iqr(const RadArgs*, RadStream);
int r2d_rad_layout_moe_iqr(const RadParam*, int, int, const RadEncoding*, const int*,
                           const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_moe_iqr(const RadParam*, int, int, const RadEncoding*, const int*,
                             const RadTensor*, int, void*, int64_t);
int r2d_rad_unrelayout_moe_iqr(const RadParam*, int, int, const RadEncoding*, const int*,
                               const void*, int64_t, const RadTensor*, int);

/* --- the same GEMM at the w4nl codebook (r2d_moe_w4nl.hip, r2d_w4nl_layout.cpp), which is a
 * distinct dtype string (`w4nl64a8i8h`), so a constraint alone routes it. --- */
int r2d_rad_moe_gemm_w4nl64i8(const RadArgs*, RadStream);
int r2d_rad_layout_moe_w4nl(const RadParam*, int, int, const RadEncoding*, const int*,
                            const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_moe_w4nl(const RadParam*, int, int, const RadEncoding*, const int*,
                              const RadTensor*, int, void*, int64_t);
int r2d_rad_unrelayout_moe_w4nl(const RadParam*, int, int, const RadEncoding*, const int*,
                                const void*, int64_t, const RadTensor*, int);

/* --- the grouped GEMM over llama.cpp's native GGUF blocks (r2d_moe_ggml.hip, r2d_ggml_layout.cpp)
 * for DeepSeek-V4.1 routed experts (iq1_s, iq2_xxs, iq3_xxs, iq4_nl, q5_K, q6_K, q8_0). --- */
int r2d_rad_moe_gemm_ggml(const RadArgs*, RadStream);
int r2d_shape_moe_gemm_ggml(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_layout_ggml(const RadParam*, int, int, const RadEncoding*, const int*,
                        const RadTensor*, int, RadLayout*);
int r2d_rad_relayout_ggml(const RadParam*, int, int, const RadEncoding*, const int*,
                          const RadTensor*, int, void*, int64_t);
int r2d_rad_unrelayout_ggml(const RadParam*, int, int, const RadEncoding*, const int*,
                            const void*, int64_t, const RadTensor*, int);

/* --- paged attention (r2d_attn_paged.hip) --- */
int r2d_rad_attn_paged(const RadArgs*, RadStream);
int r2d_rad_attn_paged_i8(const RadArgs*, RadStream);
int r2d_shape_attn_paged(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_attn_paged_i8(const RadParam*, int, int, RadOpdDesc*);

/* --- dense attention (r2d_attn_dense.hip, r2d_attn_dense_q.hip) --- */
int r2d_rad_attn_dense(const RadArgs*, RadStream);
int r2d_rad_attn_dense_q(const RadArgs*, RadStream);

/* --- the SAM tower's windowed attention with decomposed relative position (r2d_sam_attn.hip) --- */
int r2d_rad_sam_attn(const RadArgs*, RadStream);
int r2d_shape_sam_attn(const RadParam*, int, int, RadOpdDesc*);

/* --- the routed slots' stable counting sort (r2d_moe_scatter.hip) --- */
int r2d_rad_moe_scatter(const RadArgs*, RadStream);
int64_t r2d_rad_moe_scatter_scratch(const RadArgs*);
int r2d_shape_moe_scatter(const RadParam*, int, int, RadOpdDesc*);

/* --- the router, its top-k and its sort as one op (r2d_router.hip) --- */
int r2d_rad_router_gemm_topk_scatter(const RadArgs*, RadStream);
int r2d_shape_router_gemm_topk_scatter(const RadParam*, int, int, RadOpdDesc*);

/* --- lm head (r2d_logits.hip, r2d_logits_i8.hip, r2d_layout_i8.cpp) --- */
int r2d_rad_logits_gemm(const RadArgs*, RadStream);
int r2d_shape_logits_gemm(const RadParam*, int, int, RadOpdDesc*);
int r2d_rad_logits_gemm_i8(const RadArgs*, RadStream);
int r2d_layout_i8_head(const RadParam*, int, int, const RadEncoding*, const int*,
                       const RadTensor*, int, RadLayout*);
int r2d_relayout_i8_head(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, void*, int64_t);
int r2d_unrelayout_i8_head(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                           int64_t, const RadTensor*, int);

/* --- the routed mixture of experts (r2d_moe_gather.hip) --- */
int r2d_rad_moe_gather(const RadArgs*, RadStream);
int r2d_shape_moe_gather(const RadParam*, int, int, RadOpdDesc*);

/* --- gated delta net (r2d_gdn.hip, r2d_gdn_recurrent.hip) --- */
int r2d_rad_gdn_kkt_solve(const RadArgs*, RadStream);
int r2d_rad_gdn_chunk_scan(const RadArgs*, RadStream);
int r2d_rad_gdn_recurrent_update(const RadArgs*, RadStream);

/* --- the rotated int8 producers of a w8a8 trunk (r2d_quant_had.hip) --- */
int r2d_rad_rmsnorm_had_quant_i8g(const RadArgs*, RadStream);
int r2d_rad_had_quant_act_i8g(const RadArgs*, RadStream);
int r2d_rad_gated_had_quant_i8g(const RadArgs*, RadStream);
int r2d_rad_gate_had_quant_i8g(const RadArgs*, RadStream);
int r2d_shape_rmsnorm_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_had_quant_act_i8g(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_gated_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
int r2d_shape_gate_had_quant_i8g(const RadParam*, int, int, RadOpdDesc*);
/* --- the same step with the convolution fused in front of it (r2d_gdn_conv_recurrent.hip) --- */
int r2d_rad_gdn_conv_recurrent_update(const RadArgs*, RadStream);
int r2d_rad_gdn_conv_recurrent_update_had(const RadArgs*, RadStream);
int64_t r2d_rad_gdn_conv_recurrent_scratch(const RadArgs*);
int r2d_shape_gdn_conv_recurrent_had(const RadParam*, int, int, RadOpdDesc*);
int r2d_fuse_gdn_conv_recurrent_update_had(const RadParam*, int, uint64_t, int, RadFuseStep*);

/* --- the rotated int8 group quantiser (r2d_had_quant_i8.hip) --- */

#ifdef __cplusplus
}
#endif

#endif /* R2D_PLUGIN_H */
