/* cdna_nemochonk_elem.hip -- NemoChonk-Nano's (mistrallarge5) elementwise ops on bf16 rows:
 *
 *   relu2_clamped   y = max(limit tanh(x / limit), 0)^2, the experts' and dense FFN's activation
 *   wres_read       y = sum_k round(sigmoid(r_k)) s_k over the packed wide-residual streams
 *   wres_write      s_k = round(round(s_k gamma_k) + U beta_k), in place
 *   wres_write_read_rmsnorm   a junction: the write (optional), then one or two read ports and
 *                   their RMS norms, one workgroup a row (below)
 *
 * The arithmetic and every rounding point are libref's (ref_elementwise.cpp ref_relu2_clamped,
 * ref_wres.cpp), in the same order: libr4d builds -ffp-contract=off, so `acc + f * s` is a multiply
 * then an add, as there. What is not bit-for-bit is the transcendental: libm's tanhf / the host
 * exp against the device's tanhf / expf, each within an ulp or two of f32. Every one of them is
 * rounded to bf16 before it is used (the wres coefficients, relu2's clamp with `round`) or feeds
 * one bf16 rounding (relu2 without `round`), so the outputs agree but for the rare value an f32
 * ulp pushes across a bf16 rounding boundary: one bf16 ulp at most, which r4d_selftest allows. On
 * gfx1201 every case it runs (NemoChonk's widths, ragged widths, +-inf, NaN, values at and past
 * the clamp) came out bit-identical to libref.
 *
 * All three are memory-bound row ops; nothing here is worth a matrix core. Each thread owns eight
 * consecutive columns of one row when every row pitch and base allows a 16-byte access (the
 * model's widths -- 3072, 4096, 12288 -- always do), else one column. The grid is flat over
 * (row, column group) with a grid-stride loop, so a routed step's 10 x tokens rows (past
 * gridDim.y's 65535) need no second form.
 *
 * relu2_clamped and the junction have chained forms (r4d_chain.h), chosen at decode heights: a
 * NemoChonk decode step issues them about 130 times between chained GEMMs and reductions, each
 * of which would otherwise keep the packet processor's barrier on both sides.
 *
 * The wide-residual coefficients are per-layer constants (spec skeleton.md §3): one logit a stream,
 * at most 8 streams, read and turned into a bf16-rounded factor by each thread -- three to sixteen
 * transcendentals against a row of 3 x 3072 loads is noise, and it keeps the launch a single
 * kernel with no scratch.
 */
#include <hip/hip_runtime.h>

#include "cdna_r4d_shim.h"
#include "cdna_wres_wrn.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kThreads = 256;
/* The most rows a chained launch takes: a verify step's routed rows (1 + 3 tokens, ten experts a
 * token) and every junction of a decode or verify step. */
constexpr long kChainRows = 64;
constexpr int kMaxStreams = 8;   /* ref_wres.cpp's kMaxStreams */

/* bf16 rounding exactly as the host's rad_f32_to_bf16 (st_dt): nearest even, a NaN kept NaN. */
__device__ __forceinline__ uint16_t rne(float f) { return (uint16_t)(bf16_hi_rne_nan(f) >> 16); }
__device__ __forceinline__ float bf(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float rnd(float f) { return bf(rne(f)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

/* A coefficient operand (logit) as f32: f32 or bf16 storage, element k at stride `st`. */
__device__ __forceinline__ float coef(const void* p, int bf16, long st, int k) {
    return bf16 ? bf(((const uint16_t*)p)[(long)k * st]) : ((const float*)p)[(long)k * st];
}

/* ================================================================== relu2_clamped */
/* `inv` is 1 / limit when that is exact (limit a power of two, the model's 16), where x * inv is
 * x / limit to the bit and a multiply instead of a correctly rounded division; 0 otherwise. */
__device__ __forceinline__ float relu2c(float v, float limit, float inv, int round) {
    float t = limit * tanhf(inv != 0.0f ? v * inv : v / limit);
    if (round) t = rnd(t);
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;   /* max(t, 0), NaN propagating (libref's) */
    return t * t;
}

template <int V, class CH>
__global__ __launch_bounds__(kThreads) void relu2_clamped_kernel(
    const uint16_t* x, uint16_t* y, long rows, long n, long xld,
    long yld, float limit, float inv, int round, const int32_t* live) {
    if (CH::on) r4d_chain_wait();
    if (live) rows = min(rows, (long)max(*live, 0));   /* rows past the live count: unwritten */
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        if constexpr (V == 8) {
            const uint4 in = *(const uint4*)(x + r * xld + c);
            const uint32_t w[4] = { in.x, in.y, in.z, in.w };
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float lo = relu2c(bf((uint16_t)w[q]), limit, inv, round);
                const float hi = relu2c(bf((uint16_t)(w[q] >> 16)), limit, inv, round);
                o[q] = (uint32_t)rne(lo) | ((uint32_t)rne(hi) << 16);
            }
            *(uint4*)(y + r * yld + c) = make_uint4(o[0], o[1], o[2], o[3]);
        } else {
            y[r * yld + c] = rne(relu2c(bf(x[r * xld + c]), limit, inv, round));
        }
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== wres_read */
template <int V>
__global__ __launch_bounds__(kThreads) void wres_read_kernel(
    const uint16_t* __restrict__ s, const void* __restrict__ logit, uint16_t* __restrict__ y,
    long rows, long n, int ns, long sld, long yld, int lbf16, long lst) {
    float f[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) f[k] = k < ns ? rnd(sigm(coef(logit, lbf16, lst, k))) : 0.0f;
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        const uint16_t* srow = s + r * sld + c;
        float acc[V];
#pragma unroll
        for (int e = 0; e < V; ++e) acc[e] = 0.0f;
        for (int k = 0; k < ns; ++k) {
            const uint16_t* sk = srow + (long)k * n;
            if constexpr (V == 8) {
                const uint4 in = *(const uint4*)sk;
                const uint32_t w[4] = { in.x, in.y, in.z, in.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float p0 = f[k] * bf((uint16_t)w[q]);
                    const float p1 = f[k] * bf((uint16_t)(w[q] >> 16));
                    acc[2 * q] = acc[2 * q] + p0;
                    acc[2 * q + 1] = acc[2 * q + 1] + p1;
                }
            } else {
                const float p = f[k] * bf(sk[0]);
                acc[0] = acc[0] + p;
            }
        }
        if constexpr (V == 8) {
            uint32_t o[4];
#pragma unroll
            for (int q = 0; q < 4; ++q)
                o[q] = (uint32_t)rne(acc[2 * q]) | ((uint32_t)rne(acc[2 * q + 1]) << 16);
            *(uint4*)(y + r * yld + c) = make_uint4(o[0], o[1], o[2], o[3]);
        } else {
            y[r * yld + c] = rne(acc[0]);
        }
    }
}

/* ================================================================== wres_write */
template <int V>
__global__ __launch_bounds__(kThreads) void wres_write_kernel(
    const uint16_t* __restrict__ u, const uint16_t* __restrict__ u2, const void* __restrict__ wl,
    const void* __restrict__ rl, uint16_t* __restrict__ s, long rows, long n, int ns, long uld,
    long u2ld, long sld, int wbf16, long wst, int rbf16, long rst, float mf) {
    float beta[kMaxStreams], gamma[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) {
        if (k < ns) {
            beta[k] = rnd(2.0f * sigm(coef(wl, wbf16, wst, k)));
            const float fg = mf * sigm(-coef(rl, rbf16, rst, k));
            gamma[k] = rnd(1.0f - fg);
        } else {
            beta[k] = gamma[k] = 0.0f;
        }
    }
    const long groups = n / V, total = rows * groups;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (long)gridDim.x * kThreads) {
        const long r = i / groups, c = (i - r * groups) * V;
        float uv[V];
        if constexpr (V == 8) {
            const uint4 a = *(const uint4*)(u + r * uld + c);
            const uint32_t wa[4] = { a.x, a.y, a.z, a.w };
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uv[2 * q] = bf((uint16_t)wa[q]);
                uv[2 * q + 1] = bf((uint16_t)(wa[q] >> 16));
            }
            if (u2) {
                const uint4 b = *(const uint4*)(u2 + r * u2ld + c);
                const uint32_t wb[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uv[2 * q] = rnd(uv[2 * q] + bf((uint16_t)wb[q]));
                    uv[2 * q + 1] = rnd(uv[2 * q + 1] + bf((uint16_t)(wb[q] >> 16)));
                }
            }
        } else {
            uv[0] = bf(u[r * uld + c]);
            if (u2) uv[0] = rnd(uv[0] + bf(u2[r * u2ld + c]));
        }
        uint16_t* srow = s + r * sld + c;
        for (int k = 0; k < ns; ++k) {
            uint16_t* sk = srow + (long)k * n;
            const float g = gamma[k], b = beta[k];
            if constexpr (V == 8) {
                const uint4 in = *(const uint4*)sk;
                const uint32_t w[4] = { in.x, in.y, in.z, in.w };
                uint32_t o[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float k0 = rnd(bf((uint16_t)w[q]) * g);
                    const float k1 = rnd(bf((uint16_t)(w[q] >> 16)) * g);
                    const float a0 = uv[2 * q] * b, a1 = uv[2 * q + 1] * b;
                    o[q] = (uint32_t)rne(k0 + a0) | ((uint32_t)rne(k1 + a1) << 16);
                }
                *(uint4*)sk = make_uint4(o[0], o[1], o[2], o[3]);
            } else {
                const float kept = rnd(bf(sk[0]) * g);
                const float add = uv[0] * b;
                sk[0] = rne(kept + add);
            }
        }
    }
}

/* ================================================================== wres_write_read_rmsnorm */
/* The row body and the operand rules: r4d_wres_wrn.h, shared with the all-reduce fused in front
 * of the junction (r4d_ar_wres.hip). */
using r4d_wrn::WrnArgs;
using r4d_wrn::kWrnMaxThreads;

template <int V, int PORTS, int C, class CH>
__global__ __launch_bounds__(kWrnMaxThreads) void wres_wrn_kernel(WrnArgs A) {
    if (CH::on) r4d_chain_wait();
    r4d_wrn::wrn_row<V, PORTS, C>(A, blockIdx.x);
    if (CH::on) r4d_chain_done();
}

/* A flat grid over `total` work items: enough blocks to fill the card several times over, the
 * grid-stride loop covering the rest. */
unsigned grid_for(long total) {
    const long blocks = (total + kThreads - 1) / kThreads;
    return (unsigned)(blocks < 1 ? 1 : blocks > 8192 ? 8192 : blocks);
}

bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

/* A one-element-per-stream coefficient operand: f32 or bf16, at least `ns` elements, its last
 * axis' stride. */
int coef_operand(const RadTensor* t, int ns, int* is_bf16, long* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = t->dtype == RAD_BF16;
    *st = t->rank >= 1 && t->stride[t->rank - 1] > 0 ? t->stride[t->rank - 1] : 1;
    return RAD_OK;
}

int done() { return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE); }

}  /* namespace */

/* relu2_clamped over [M, n] bf16 rows, each operand at its own row pitch. */
extern "C" int cdna_rad_relu2_clamped(const RadArgs* a, RadStream stream) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* y = r4d_opt(a, 1);
    if (!x || !y || !x->data || !y->data) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const double limit = r4d_getf(a, "limit", 0.0);
    if (!std::isfinite(limit) || !(limit > 0.0)) return R4D_NO(RAD_E_SHAPE);
    const int round = r4d_geti_or(a, "round", 0) != 0;
    const long long n = r4d_geti_or(a, "n", y->rank ? y->shape[y->rank - 1] : 0);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long rows = 0, xrows = 0;
    const long long yld = r4d_rows_pitch(y, n, &rows);
    const long long xld = r4d_rows_pitch(x, n, &xrows);
    if (yld < 0 || xld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || xrows < rows) return R4D_NO(RAD_E_SHAPE);
    /* `live`: an int32 row count on the device; rows at and past it are left unwritten (a routed
     * arm's rows past its experts' sorted rows, which nothing reads). */
    const RadTensor* lv = r4d_opt(a, 2);
    if (lv && lv->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    const int32_t* live = lv ? (const int32_t*)lv->data : nullptr;
    const bool v8 = n % 8 == 0 && xld % 8 == 0 && yld % 8 == 0 && al16(x->data) && al16(y->data);
    const long total = rows * (v8 ? n / 8 : n);
    /* The reciprocal only where it is exact: a power of two whose inverse is a normal float. */
    const float lf = (float)limit;
    int ex = 0;
    const float inv = std::frexp(lf, &ex) == 0.5f && ex > -125 && ex < 126 ? std::ldexp(1.0f, 1 - ex)
                                                                         : 0.0f;
    /* The chained form at decode heights (a verify step's routed rows, ten a token, included). */
    const bool ch = false && rows <= kChainRows;
#define R4D_R2(V, CH)                                                                              \
    hipLaunchKernelGGL((relu2_clamped_kernel<V, CH>), dim3(grid_for(total)), dim3(kThreads), 0,  \
                       (hipStream_t)stream, (const uint16_t*)x->data, (uint16_t*)y->data,        \
                       (long)rows, (long)n, (long)xld, (long)yld, lf, inv, round, live)
    if (v8) { if (ch) R4D_R2(8, R4dUnchained); else R4D_R2(8, R4dUnchained); }
    else    { if (ch) R4D_R2(1, R4dUnchained); else R4D_R2(1, R4dUnchained); }
#undef R4D_R2
    return done();
}

/* wres_read: s [M, streams n], r [streams], y [M, n]. */
extern "C" int cdna_rad_wres_read(const RadArgs* a, RadStream stream) {
    if (!rad_args_have(a, 3)) return R4D_NO(RAD_E_INVAL);
    const RadTensor *s = &a->t[0], *r = &a->t[1], *y = &a->t[2];
    if (s->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    int rb = 0;
    long rst = 1;
    const int rc = coef_operand(r, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R4D_NO(rc);
    long long rows = 0, srows = 0;
    const long long yld = r4d_rows_pitch(y, n, &rows);
    const long long sld = r4d_rows_pitch(s, ns * n, &srows);
    if (yld < 0 || sld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || srows < rows) return R4D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && sld % 8 == 0 && yld % 8 == 0 && al16(s->data) && al16(y->data);
    const long total = rows * (v8 ? n / 8 : n);
#define R4D_WR(V)                                                                                  \
    hipLaunchKernelGGL(wres_read_kernel<V>, dim3(grid_for(total)), dim3(kThreads), 0,              \
                       (hipStream_t)stream, (const uint16_t*)s->data, r->data, (uint16_t*)y->data, \
                       (long)rows, (long)n, (int)ns, (long)sld, (long)yld, rb, rst)
    if (v8) R4D_WR(8);
    else    R4D_WR(1);
#undef R4D_WR
    return done();
}

/* wres_write: u [M, n], u2 [M, n] (optional), w [streams], ret [streams], s [M, streams n] in
 * place. */
extern "C" int cdna_rad_wres_write(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor* u  = r4d_opt(a, 0);
    const RadTensor* u2 = r4d_opt(a, 1);
    const RadTensor* wl = r4d_opt(a, 2);
    const RadTensor* rl = r4d_opt(a, 3);
    const RadTensor* s  = r4d_opt(a, 4);
    if (!u || !wl || !rl || !s || !u->data || !s->data) return R4D_NO(RAD_E_INVAL);
    if (u2 && !u2->data) u2 = nullptr;
    if (u->dtype != RAD_BF16 || s->dtype != RAD_BF16 || (u2 && u2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n <= 0 || ns < 1 || ns > kMaxStreams) return R4D_NO(RAD_E_SHAPE);
    const double mf = r4d_getf(a, "max_forget", -1.0);
    if (!(mf >= 0.0 && mf <= 1.0)) return R4D_NO(RAD_E_INVAL);
    int wb = 0, rb = 0;
    long wst = 1, rst = 1;
    int rc = coef_operand(wl, (int)ns, &wb, &wst);
    if (rc == RAD_OK) rc = coef_operand(rl, (int)ns, &rb, &rst);
    if (rc != RAD_OK) return R4D_NO(rc);
    long long rows = 0, urows = 0, u2rows = 0;
    const long long sld = r4d_rows_pitch(s, ns * n, &rows);
    const long long uld = r4d_rows_pitch(u, n, &urows);
    const long long u2ld = u2 ? r4d_rows_pitch(u2, n, &u2rows) : 0;
    if (sld < 0 || uld < 0 || u2ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (rows <= 0 || urows < rows || (u2 && u2rows < rows)) return R4D_NO(RAD_E_SHAPE);
    const bool v8 = n % 8 == 0 && sld % 8 == 0 && uld % 8 == 0 && u2ld % 8 == 0 &&
                    al16(s->data) && al16(u->data) && (!u2 || al16(u2->data));
    const long total = rows * (v8 ? n / 8 : n);
#define R4D_WW(V)                                                                                  \
    hipLaunchKernelGGL(wres_write_kernel<V>, dim3(grid_for(total)), dim3(kThreads), 0,             \
                       (hipStream_t)stream, (const uint16_t*)u->data,                              \
                       u2 ? (const uint16_t*)u2->data : nullptr, wl->data, rl->data,               \
                       (uint16_t*)s->data, (long)rows, (long)n, (int)ns, (long)uld, (long)u2ld,    \
                       (long)sld, wb, wst, rb, rst, (float)mf)
    if (v8) R4D_WW(8);
    else    R4D_WW(1);
#undef R4D_WW
    return done();
}

/* wres_write_read_rmsnorm: 0 u?, 1 u2?, 2 w?, 3 ret?, 4 s [M, streams n], 5 r, 6 g, 7 y, 8 r2?,
 * 9 g2?, 10 y2?. bf16 rows, the gains f32, n <= 8192. */
extern "C" int cdna_rad_wres_write_read_rmsnorm(const RadArgs* a, RadStream stream) {
    r4d_wrn::WrnLaunch L;
    const int rc = r4d_wrn::wrn_parse(a, &L);
    if (rc != RAD_OK) return rc;
    const WrnArgs& A = L.A;
    const long long rows = L.rows;
    const bool v8 = L.v8;
    const int ports = L.ports;
    int C = 1;
    unsigned B = 64;
    r4d_wrn::wrn_geometry(A.n, rows, &C, &B);
    /* The chained form at decode heights, where a row is one workgroup at one chunk a thread. */
    const bool ch = false && rows <= kChainRows && C == 1;
#define R4D_WRN(V, P, CC, CH)                                                                      \
    hipLaunchKernelGGL((wres_wrn_kernel<V, P, CC, CH>), dim3((unsigned)rows), dim3(B), 0,        \
                       (hipStream_t)stream, A)
#define R4D_WRN_C(V, P)                                                                            \
    do {                                                                                           \
        if (C == 2) R4D_WRN(V, P, 2, R4dUnchained);                                                \
        else if (ch) R4D_WRN(V, P, 1, R4dUnchained);                                                   \
        else R4D_WRN(V, P, 1, R4dUnchained);                                                       \
    } while (0)
    if (v8) { if (ports == 2) R4D_WRN_C(8, 2); else R4D_WRN_C(8, 1); }
    else    { if (ports == 2) R4D_WRN_C(1, 2); else R4D_WRN_C(1, 1); }
#undef R4D_WRN_C
#undef R4D_WRN
    return done();
}
