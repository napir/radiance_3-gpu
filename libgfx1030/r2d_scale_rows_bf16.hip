/* Derived from libr4d/r4d_moe.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_scale_rows_bf16.hip -- the shared expert's one-scalar row gate, gfx1151.
//
// y[m, i] = x[m, i] * act(s[m]); with the optional `ad`, the fused gate-and-add form
// y = bf16(x * act(s)) + ad. No fragment, no LDS: one workgroup per row, the scalar read once.
// Extracted from libr4d's r4d_moe.hip, which other lanes own.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_emit.h"
#include "r2d_common.h"

#include <cstdint>
#include <cstring>

namespace {

/* This unit's own error check: libr4d's R4D_MOE_CHK returns a raw negative hipError_t, the halo
 * rows answer RAD_E_* codes. */
#define R2D_SR_CHK() do { hipError_t e_ = hipGetLastError();                    \
                           if (e_ != hipSuccess) return R2D_NO(RAD_E_DEVICE); } while (0)

/* ================================================================== scale_rows
 *
 * y[m, i] = x[m, i] * act(s[m]). One workgroup per row, grid-strided along it, with the scalar read
 * once. Used only for the shared expert's gate; docs/OPS.md explains why `mul` cannot serve it. */
/* With `ad`, the fused gate-and-add form `y = bf16(x * act(s)) + ad`. The middle narrow matches the
 * unfused pair, which stores the product as bf16 before adding; an f32 product would change the
 * last bit of every channel. */
template <uint32_t NTHR>
__global__ __launch_bounds__(NTHR) void scale_rows_kernel(
    const uint16_t* x, const uint16_t* __restrict__ sc,
    const uint16_t* ad, uint16_t* y,
    uint32_t M, uint32_t n, uint32_t x_ld, uint32_t s_ld, uint32_t a_ld, uint32_t y_ld, int sig) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float v0 = bf16_to_f32(sc[(size_t)m * s_ld]);
    const float v  = sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
    for (uint32_t i = threadIdx.x; i < n; i += NTHR) {
        const uint16_t p = f32_to_bf16(bf16_to_f32(x[(size_t)m * x_ld + i]) * v);
        y[(size_t)m * y_ld + i] =
            ad ? f32_to_bf16(bf16_to_f32(p) + bf16_to_f32(ad[(size_t)m * a_ld + i])) : p;
    }
}


template <uint32_t NTHR>
__global__ __launch_bounds__(NTHR) void scale_rows_vec8_kernel(
    const uint16_t* x, const uint16_t* __restrict__ sc,
    const uint16_t* ad, uint16_t* y,
    uint32_t M, uint32_t n8, uint32_t x_ld8, uint32_t s_ld, uint32_t a_ld8, uint32_t y_ld8, int sig) {
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float v0 = bf16_to_f32(sc[(size_t)m * s_ld]);
    const float v  = sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
    const uint4* xp = (const uint4*)x + (size_t)m * x_ld8;
    const uint4* ap = ad ? ((const uint4*)ad + (size_t)m * a_ld8) : nullptr;
    uint4* yp = (uint4*)y + (size_t)m * y_ld8;
    for (uint32_t i = threadIdx.x; i < n8; i += NTHR) {
        const uint4 xv = xp[i];
        const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
        uint32_t ow[4];
        if (ap) {
            const uint4 av = ap[i];
            const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint16_t p0 = f32_to_bf16(bf16_to_f32((uint16_t)xw[e]) * v);
                const uint16_t p1 = f32_to_bf16(bf16_to_f32((uint16_t)(xw[e] >> 16)) * v);
                const uint16_t o0 = f32_to_bf16(bf16_to_f32(p0) + bf16_to_f32((uint16_t)aw[e]));
                const uint16_t o1 = f32_to_bf16(bf16_to_f32(p1) + bf16_to_f32((uint16_t)(aw[e] >> 16)));
                ow[e] = (uint32_t)o0 | ((uint32_t)o1 << 16);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint16_t p0 = f32_to_bf16(bf16_to_f32((uint16_t)xw[e]) * v);
                const uint16_t p1 = f32_to_bf16(bf16_to_f32((uint16_t)(xw[e] >> 16)) * v);
                ow[e] = (uint32_t)p0 | ((uint32_t)p1 << 16);
            }
        }
        yp[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}

}  /* namespace */

extern "C" int r2d_rad_scale_rows(const RadArgs* a, RadStream s) {
    const RadTensor* x  = r2d_opt(a, 0);
    const RadTensor* sc = r2d_opt(a, 1);
    const RadTensor* ad = r2d_opt(a, 2);          /* optional: the fused gate-and-add form */
    const RadTensor* y  = r2d_opt(a, 3);
    if (!x || !sc || !y || !x->data || !sc->data || !y->data) return R2D_NO(RAD_E_INVAL);
    if (ad && !ad->data) ad = nullptr;
    if (x->dtype != RAD_BF16 || sc->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    if (ad && ad->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    const long long n = r2d_geti_or(a, "n", 0);
    if (n <= 0) return R2D_NO(RAD_E_SHAPE);
    /* Read as a name, not via r2d_act_code (whose vocabulary is silu/sigmoid, not sigmoid/none), so
     * "none" is distinguishable from a typo. An unknown name is refused. */
    const char* act = r2d_gets(a, "act");
    const int sig = (act && !std::strcmp(act, "sigmoid")) ? 1 : 0;
    if (act && std::strcmp(act, "sigmoid") && std::strcmp(act, "none")) return R2D_NO(RAD_E_INVAL);

    long long M = 0;
    const long long y_ld = r2d_rows_pitch(y, n, &M);
    if (y_ld < 0 || M <= 0) return R2D_NO(RAD_E_STRIDE);
    long long Mx = 0;
    const long long x_ld = r2d_rows_pitch(x, n, &Mx);
    if (x_ld < 0 || Mx < M) return R2D_NO(RAD_E_STRIDE);
    if (r2d_numel(sc) < M) return R2D_NO(RAD_E_SHAPE);
    long long a_ld = 0;
    if (ad) {
        long long Ma = 0;
        a_ld = r2d_rows_pitch(ad, n, &Ma);
        if (a_ld < 0 || Ma < M) return R2D_NO(RAD_E_STRIDE);
    }
    /* One scalar per row, as [M] or [M, 1]; the row stride is dim 0's in both. */
    const long long s_ld = r2d_stride(sc, 0) > 0 ? r2d_stride(sc, 0) : 1;

    const bool vec8 = (n & 7LL) == 0 && (x_ld & 7LL) == 0 && (y_ld & 7LL) == 0 &&
                      (!ad || (a_ld & 7LL) == 0) &&
                      (((uintptr_t)x->data | (uintptr_t)y->data |
                        (ad ? (uintptr_t)ad->data : (uintptr_t)0)) & 15u) == 0u;
    if (vec8) {
        hipLaunchKernelGGL((scale_rows_vec8_kernel<256>), dim3((unsigned)M), dim3(256), 0, (hipStream_t)s,
                           (const uint16_t*)x->data, (const uint16_t*)sc->data,
                           ad ? (const uint16_t*)ad->data : nullptr, (uint16_t*)y->data,
                           (uint32_t)M, (uint32_t)(n >> 3), (uint32_t)(x_ld >> 3),
                           (uint32_t)(s_ld ? s_ld : 1), (uint32_t)(a_ld >> 3), (uint32_t)(y_ld >> 3), sig);
    } else {
        hipLaunchKernelGGL((scale_rows_kernel<256>), dim3((unsigned)M), dim3(256), 0, (hipStream_t)s,
                           (const uint16_t*)x->data, (const uint16_t*)sc->data,
                           ad ? (const uint16_t*)ad->data : nullptr, (uint16_t*)y->data,
                           (uint32_t)M, (uint32_t)n, (uint32_t)x_ld, (uint32_t)(s_ld ? s_ld : 1),
                           (uint32_t)a_ld, (uint32_t)y_ld, sig);
    }
    R2D_SR_CHK();
    return RAD_OK;
}
