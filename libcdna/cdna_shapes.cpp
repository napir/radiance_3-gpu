/* cdna_shapes.cpp -- libcdna RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h; only the CDNA-specific
 * shape hooks (dense/cross attention, i8g/dequant, and fp8a8f32/i8a8 GEMMs) live below.
 */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "cdna_plugin.h"
#include "rad_sample.h"

static inline const char* cdna_pgets(const RadParam* p, int n_p, const char* k)
{
    return rad_param_gets(p, n_p, k, nullptr);
}

#define RAD_SHAPES_PFX    cdna
#define RAD_SHAPES_UPFX   CDNA
#define RAD_SHAPES_IS_R4D 0

#include "rad_gpu_shapes.h"

namespace {

inline int64_t cdna_scale_groups(int64_t n, int64_t group)
{
    if (n <= 0) return 0;
    if (group <= 0) return 1;
    return (n + group - 1) / group;
}

}  // namespace

extern "C" {

int cdna_shape_attn_dense(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = pi(p, n_p, "M", 0);
    const int64_t hd  = pi(p, n_p, "head_dim", 0);
    const int64_t gqa = pi(p, n_p, "gqa", 1);
    if (M <= 0 || hd <= 0 || gqa <= 0) return RAD_E_UNSUPPORTED;
    if (pi(p, n_p, "cu_div", 1) != 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t S = 1;
    const RadOpdDesc list[] = {
        opd(D, M, gqa, hd),
        opd(D, M, 1, hd),
        opd(D, M, 1, hd),
        opd_idx(S + 1, 0, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd(D, M, gqa, hd)
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_attn_cross(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M   = pi(p, n_p, "M", 0);
    const int64_t hd  = pi(p, n_p, "head_dim", 0);
    const int64_t gqa = pi(p, n_p, "gqa", 1);
    if (M <= 0 || hd <= 0 || gqa <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t S = 1;
    const RadOpdDesc list[] = {
        opd(D, M, gqa, hd),
        opd(D, M, 1, hd),
        opd(D, M, 1, hd),
        opd_idx(S + 1, 0, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd_idx(S + 1, 0, 0, -1, (uint32_t)RAD_OPD_F_IDX_CU),
        opd(D, M, gqa, hd)
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t M = pi(p, n_p, "M", 0), n = pi(p, n_p, "n", 0);
    const int64_t ng = cdna_scale_groups(n, pi(p, n_p, "group", 0));
    const RadOpdDesc list[] = {
        opd(D, M, n), opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng)
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_dequant(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = pi(p, n_p, "M", 0), n = pi(p, n_p, "n", 0);
    const int64_t g = pi(p, n_p, "group", 0);
    const uint32_t qd = rad_dtype_parse(cdna_pgets(p, n_p, "dtype"));
    const uint32_t Q  = qd == (uint32_t)RAD_DT_INVALID ? (uint32_t)RAD_I8 : qd;
    const RadOpdDesc list[] = {
        opd(Q, M, n),
        in_unit(opd((uint32_t)RAD_F32, M, cdna_scale_groups(n, g))),
        opd((uint32_t)RAD_BF16, M, n)
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_gemm_nt_q_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = pi(p, n_p, "M", 0), N = pi(p, n_p, "N", 0), K = pi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    int64_t group = pi(p, n_p, "group", 0);
    if (group <= 0) group = CDNA_FP8_BLOCK;
    const int64_t kb = (K + group - 1) / group, nb = (N + group - 1) / group;
    const char* q = cdna_pgets(p, n_p, "dtype");
    const bool i8a8 = q && !std::strcmp(q, "i8a8");
    const bool a8   = q && (!std::strcmp(q, "fp8a8") || !std::strcmp(q, "fp8a8f32") || i8a8);
    const RadOpdDesc list[] = {
        opd(i8a8 ? (uint32_t)RAD_I8 : (a8 ? (uint32_t)RAD_F8E4M3 : (uint32_t)RAD_BF16), M, K),
        a8 ? in_unit(opd((uint32_t)RAD_F32, M, kb)) : opd_none(),
        opd(i8a8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3, N, K),
        in_unit(opd((uint32_t)RAD_F32, i8a8 ? N : nb, kb)),
        opd((uint32_t)RAD_BF16, M, N),
        opd_none(),
        opd_none(),
    };
    RAD_SHAPE_PICK(list);
}

int cdna_shape_gemm_nt_q_i8a8(const RadParam* p, int n_p, int operand, RadOpdDesc* out)
{
    const int64_t M = pi(p, n_p, "M", 0), N = pi(p, n_p, "N", 0), K = pi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    int64_t group = pi(p, n_p, "group", 0);
    if (group <= 0) group = CDNA_I8_GROUP;
    if (K % group) return RAD_E_UNSUPPORTED;
    const int64_t kb = K / group;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_I8, M, K),
        in_unit(opd((uint32_t)RAD_F32, M, kb)),
        opd((uint32_t)RAD_I8, N, K),
        in_unit(opd((uint32_t)RAD_BF16, N, kb)),
        opd((uint32_t)RAD_BF16, M, N),
        opd_none(),
        opd_none(),
    };
    RAD_SHAPE_PICK(list);
}

}  // extern "C"

/* NemoChonk's wide-residual ports (libr4d/r4d_shapes.cpp's, for cdna_nemochonk_elem.hip). */
extern "C" int cdna_shape_wres_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}
extern "C" int cdna_shape_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, s),
                             opd((uint32_t)RAD_F32, s), opd(D, M, s * n) };
    RAD_SHAPE_PICK(l);
}
extern "C" int cdna_shape_wres_write_read_rmsnorm(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const uint32_t F = (uint32_t)RAD_F32;
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd(F, s), opd(F, s), opd(D, M, s * n),
                             opd(F, s), opd(F, n), opd(D, M, n), opd(F, s), opd(F, n),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}
/* gdp_gate_norm_had_quant_i8g (libr4d/r4d_shapes.cpp's, for cdna_quant.hip). */
extern "C" int cdna_shape_gdp_gate_norm_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const RadOpdDesc l[] = { opd(D, M, n), opd(D, M, n), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, n / g),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}
extern "C" int cdna_shape_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand,
                                                  RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 32);
    if (M <= 0 || n <= 0 || g <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = (n + g - 1) / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_F8E4M3, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
                             opd((uint32_t)RAD_I32, 1) };
    RAD_SHAPE_PICK(l);
}
extern "C" int cdna_shape_wres_read_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, s * n), opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
                             opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng),
                             opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

extern "C" int cdna_shape_wres_read_had_quant_i8g_dual(const RadParam* p, int n_p, int operand,
                                                      RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), s = pi(p, n_p, "streams"),
                  g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || s <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = {
        opd(D, M, s * n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_F32, s), opd((uint32_t)RAD_F32, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
        opd((uint32_t)RAD_I8, M, n), opd((uint32_t)RAD_F32, M, ng), opd(D, M, n),
    };
    RAD_SHAPE_PICK(l);
}
extern "C" int cdna_shape_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                     RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), n = pi(p, n_p, "n"), g = pi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = dt_act(p, n_p, "dtype");
    const int64_t ng = n / g;
    const RadOpdDesc l[] = { opd(D, M, n), opd((uint32_t)RAD_I8, M, n),
                             opd((uint32_t)RAD_F32, M, ng), opd(D, M, n) };
    RAD_SHAPE_PICK(l);
}

