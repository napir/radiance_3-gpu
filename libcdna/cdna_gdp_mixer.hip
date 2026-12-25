/* cdna_gdp_mixer.hip -- the rest of NemoChonk's GDP mixer (arch/mistrallarge5/rad_block_gdp.h)
 * on AMD CDNA1 (gfx908, Instinct MI100, Wave64), around the recurrence (cdna_gdp.hip). A port of
 * libr4d's r4d_gdp_mixer.hip, which has the full discussion:
 *
 *   ple_conv     the short convolution over [q|k|v]: depthwise, causal, 4 taps, dilation 1, no
 *                bias, silu, the optional residual add; its rolling window of raw inputs, prefill
 *                (has_init) and decode/verify (num_accepted) layouts
 *
 * The arithmetic and every rounding point are libref's (ref_ple.cpp depthwise_causal_conv,
 * ), in the same order: this unit builds with -ffp-contract=off
 * (libcdna/CMakeLists.txt), so `acc + v * w` is a multiply then an add, as there. It is
 * bit-identical to libref (tests/gdp_device_test.cpp counts any element that is not).
 *
 * (2.11 folded the output gate into gdp_update and gdp_gate_norm_had_quant_i8g; the gdp_o_norm
 * op it served is gone.)
 */
#include <hip/hip_runtime.h>

#include "cdna_plugin.h"
#include "cdna_args.h"

#include <cstdint>

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint32_t bf16_hi_rne_nan(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u), q = u | 0x400000u;
    return f != f ? q : r;
}

/* bf16 rounding exactly as the host's rad_f32_to_bf16 (stt): nearest even, a NaN kept NaN. */
__device__ __forceinline__ uint16_t rne(float f) { return (uint16_t)(bf16_hi_rne_nan(f) >> 16); }
__device__ __forceinline__ float bf(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float lo16(uint32_t w) { return bf((uint16_t)(w & 0xffffu)); }
__device__ __forceinline__ float hi16(uint32_t w) { return bf((uint16_t)(w >> 16)); }

/* libref's act_silu: x * (1 / (1 + exp(-x))), exp as rad_host::exp computes it. */
__device__ __forceinline__ float dexp(float x) { return (float)exp((double)x); }
__device__ __forceinline__ float silu(float x) { return x * (1.0f / (1.0f + dexp(-x))); }

/* round(r + silu(acc)) to bf16 as libref does, without paying a double exp an element. gfx1201
 * runs f64 at 1/32 rate, and the conv's prefill is one exp a channel a token (35 M at 2048
 * tokens), so the double form alone took 1.8 ms where the whole op's memory traffic takes 0.2.
 * Instead silu goes through the f32 expf (within an ulp or two of the exact exp, so the sigmoid,
 * its product and the add land within a few f32 ulps of libref's: the margin below is 32 ulps of
 * the silu term and two of the sum) and the bf16 rounding of that is libref's unless v lies within the margin of a
 * rounding boundary -- a bf16 midpoint, the only place a few f32 ulps change the result. There
 * (about 0.2% of elements), and for anything not finite or tiny, the element is recomputed with
 * libref's exp exactly. */
/* Out of line: the double exp inlined into the conv's loop costs registers on every thread and
 * halved its decode rate, though almost no element takes it. */
__device__ __attribute__((noinline)) uint16_t silu_add_exact(float r, float acc) {
    return rne(r + silu(acc));
}
__device__ __forceinline__ uint16_t silu_add_bf16(float r, float acc) {
    const float sf = acc * (1.0f / (1.0f + expf(-acc)));
    const float v = r + sf;
    const uint32_t u = __float_as_uint(v);
    const float mid = __uint_as_float((u & 0xffff0000u) | 0x8000u);
    /* The silu term's error (eight times its bound), plus an ulp of v for the add's own rounding:
     * past that, libref's exact sum is on v's side of the midpoint and cannot round onto it. */
    const float margin = fabsf(sf) * 0x1p-18f + fabsf(v) * 0x1p-22f;
    if (isfinite(v) && fabsf(sf) > 0x1p-100f && fabsf(v - mid) > margin) return rne(v);
    return silu_add_exact(r, acc);
}

bool al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }
int done() { return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE); }

/* ================================================================== ple_conv, width 4 */

constexpr int kConvThreads = 64;   /* two waves: 512 channels a block in the vector form */
constexpr int kConvBT = 32;        /* tokens a thread walks; the window (3) lies inside tile 0 */
constexpr int kHist = 3;           /* (width - 1) * dilation */

struct ConvArgs {
    const uint16_t* x;  const uint16_t* w;  uint16_t* cs;  const int32_t* cu;
    const int32_t* sidx;  const int32_t* hini;  const int32_t* nacc;  uint16_t* y;
    const uint16_t* r;   /* the residual, or null */
    uint32_t n, xld, yld, wld, rld;
    uint32_t pad0;       /* no padding bytes: recorded passes compare argument bytes */
    long long cs_slot, cs_ch, cs_tok, state_len;
};
static_assert(sizeof(ConvArgs) == 128, "ConvArgs must have no padding");

/* VEC channels a thread (8, or 1 for the scalar form). Token tiles are blockIdx.y; sequences
 * blockIdx.z. The window is read whole before tile 0 writes it back, by the thread that owns the
 * channel, so no barrier is needed (other tiles never read the window: t0 >= 32 > kHist). */
template <int VEC>
__global__ __launch_bounds__(kConvThreads) void ple_conv_w4_kernel(ConvArgs a) {
    const uint32_t c0 = (blockIdx.x * kConvThreads + threadIdx.x) * VEC;
    if (c0 >= a.n) return;
    const uint32_t s = blockIdx.z;
    const int32_t bos = a.cu[s];
    const int32_t slen = a.cu[s + 1] - bos;
    if (slen <= 0) return;
    const int32_t t0 = (int32_t)(blockIdx.y * kConvBT);
    if (t0 >= slen) return;
    const int32_t t1 = min(t0 + kConvBT, slen);
    const int32_t slot = a.sidx ? a.sidx[s] : (int32_t)s;
    if (slot < 0) return;
    const bool warm = a.cs && (!a.hini || a.hini[s] != 0);
    const long long off = a.nacc ? (long long)a.nacc[s] - 1 : 0;
    if (a.cs && (off < 0 || off + kHist > a.state_len)) return;

    float wt[VEC][4];
#pragma unroll
    for (int k = 0; k < VEC; ++k) {
        const uint16_t* wr = a.w + (size_t)(c0 + k) * a.wld;
#pragma unroll
        for (int j = 0; j < 4; ++j) wt[k][j] = bf(wr[j]);
    }
    const uint16_t* xc = a.x + (size_t)bos * a.xld + c0;
    uint16_t* yc = a.y + (size_t)bos * a.yld + c0;
    const uint16_t* rc = a.r ? a.r + (size_t)bos * a.rld + c0 : nullptr;
    uint16_t* dst = a.cs ? a.cs + (size_t)slot * a.cs_slot + (size_t)c0 * a.cs_ch : nullptr;
    const uint16_t* hc = warm ? dst + off * a.cs_tok : nullptr;

    /* Row `src` of the step's input, or the window's slot src + 3 before the first token. */
    auto load = [&](int32_t src, float* v) {
        if (src >= 0) {
            const uint16_t* p = xc + (size_t)src * a.xld;
            if constexpr (VEC == 8) {
                const uint4 q = *(const uint4*)p;
                const uint32_t u[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) { v[2 * i] = lo16(u[i]); v[2 * i + 1] = hi16(u[i]); }
            } else {
                v[0] = bf(p[0]);
            }
            return;
        }
#pragma unroll
        for (int k = 0; k < VEC; ++k)
            v[k] = hc ? bf(hc[(size_t)k * a.cs_ch + (size_t)(src + kHist) * a.cs_tok]) : 0.0f;
    };

    float r0[VEC], r1[VEC], r2[VEC], r3[VEC];
    load(t0 - 3, r0);
    load(t0 - 2, r1);
    load(t0 - 1, r2);
    for (int32_t t = t0; t < t1; ++t) {
        load(t, r3);
        float res[VEC];
#pragma unroll
        for (int k = 0; k < VEC; ++k) res[k] = 0.0f;
        if (rc) {
            const uint16_t* p = rc + (size_t)t * a.rld;
            if constexpr (VEC == 8) {
                const uint4 q = *(const uint4*)p;
                const uint32_t u[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) { res[2 * i] = lo16(u[i]); res[2 * i + 1] = hi16(u[i]); }
            } else {
                res[0] = bf(p[0]);
            }
        }
        uint16_t out[VEC];
#pragma unroll
        for (int k = 0; k < VEC; ++k) {
            /* ref's order: acc starts at the (absent) bias 0 and adds tap j = 0..3, lag 3 - j. */
            float acc = 0.0f;
            acc = acc + r0[k] * wt[k][0];
            acc = acc + r1[k] * wt[k][1];
            acc = acc + r2[k] * wt[k][2];
            acc = acc + r3[k] * wt[k][3];
            out[k] = silu_add_bf16(res[k], acc);   /* ref's r + silu, r = 0 when absent */
        }
        uint16_t* yp = yc + (size_t)t * a.yld;
        if constexpr (VEC == 8) {
            *(uint4*)yp = make_uint4((uint32_t)out[0] | ((uint32_t)out[1] << 16),
                                     (uint32_t)out[2] | ((uint32_t)out[3] << 16),
                                     (uint32_t)out[4] | ((uint32_t)out[5] << 16),
                                     (uint32_t)out[6] | ((uint32_t)out[7] << 16));
        } else {
            yp[0] = out[0];
        }
#pragma unroll
        for (int k = 0; k < VEC; ++k) { r0[k] = r1[k]; r1[k] = r2[k]; r2[k] = r3[k]; }
    }

    /* The window this step leaves (ref_ple.cpp's two layouts), from tile 0, as bf16 bits. With
     * num_accepted: the read window shifted down by one, then the step's inputs from slot 2 on;
     * without: the step's last three inputs (reaching back into the read window for a step of
     * fewer than three tokens). Every value is loaded before the first store. */
    if (!dst || blockIdx.y != 0) return;
    if (a.nacc) {
        uint16_t keep[VEC][2];
#pragma unroll
        for (int k = 0; k < VEC; ++k)
#pragma unroll
            for (int i = 0; i < 2; ++i)
                keep[k][i] = hc ? hc[(size_t)k * a.cs_ch + (size_t)(i + 1) * a.cs_tok] : (uint16_t)0;
#pragma unroll
        for (int k = 0; k < VEC; ++k)
#pragma unroll
            for (int i = 0; i < 2; ++i) dst[(size_t)k * a.cs_ch + (size_t)i * a.cs_tok] = keep[k][i];
        for (int32_t t = 0; t < slen && (long long)kHist - 1 + t < a.state_len; ++t) {
            const uint16_t* p = xc + (size_t)t * a.xld;
#pragma unroll
            for (int k = 0; k < VEC; ++k)
                dst[(size_t)k * a.cs_ch + (size_t)(kHist - 1 + t) * a.cs_tok] = p[k];
        }
        return;
    }
    uint16_t keep[VEC][kHist];
#pragma unroll
    for (int i = 0; i < kHist; ++i) {
        const int32_t src = slen - kHist + i;
#pragma unroll
        for (int k = 0; k < VEC; ++k)
            keep[k][i] = src >= 0 ? xc[(size_t)src * a.xld + k]
                                  : (hc ? hc[(size_t)k * a.cs_ch + (size_t)(src + kHist) * a.cs_tok]
                                        : (uint16_t)0);
    }
#pragma unroll
    for (int k = 0; k < VEC; ++k)
#pragma unroll
        for (int i = 0; i < kHist; ++i) dst[(size_t)k * a.cs_ch + (size_t)i * a.cs_tok] = keep[k][i];
}


unsigned blocks(long long threads, int per) { return (unsigned)((threads + per - 1) / per); }

}  /* namespace */

/* ple_conv at width 4, dilation 1: x [M, n] (a row view), w [n, 4], conv_state [slots, n,
 * state_len], cu, resid? [M, n], cache_idx?, has_init?, num_accepted?, y [M, n]. */
extern "C" int cdna_rad_ple_conv_w4(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *x = cdna_opt(a, 0), *w = cdna_opt(a, 1), *cs = cdna_opt(a, 2),
                    *cu = cdna_opt(a, 3), *resid = cdna_opt(a, 4), *cidx = cdna_opt(a, 5),
                    *hini = cdna_opt(a, 6), *nacc = cdna_opt(a, 7), *y = cdna_opt(a, 8);
    if (!x || !w || !cu || !y || !x->data || !w->data || !y->data) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    if (cs && cs->data && cs->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (resid && !resid->data) resid = nullptr;
    if (resid && resid->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (cu->dtype != RAD_I32 || (cidx && cidx->dtype != RAD_I32) ||
        (hini && hini->dtype != RAD_I32) || (nacc && nacc->dtype != RAD_I32))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0);
    if (n <= 0 || cdna_geti_or(a, "width", 0) != 4 || cdna_geti_or(a, "dilation", 1) != 1)
        return CDNA_NO(RAD_E_SHAPE);
    long long T = 0, ty = 0, wrows = 0;
    const long long xld = cdna_rows_pitch(x, n, &T), yld = cdna_rows_pitch(y, n, &ty);
    const long long wld = cdna_rows_pitch(w, 4, &wrows);
    if (xld < 0 || yld < 0 || wld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (T <= 0 || ty != T || wrows < n) return CDNA_NO(RAD_E_SHAPE);
    long long tr = 0;
    const long long rld = resid ? cdna_rows_pitch(resid, n, &tr) : 0;
    if (rld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (resid && tr != T) return CDNA_NO(RAD_E_SHAPE);
    const long long N = cdna_numel(cu) - 1;
    if (N <= 0 || N > 65535 || !cdna_contig(cu)) return CDNA_NO(RAD_E_SHAPE);

    ConvArgs ca{};
    ca.x = (const uint16_t*)x->data; ca.w = (const uint16_t*)w->data;
    ca.cu = (const int32_t*)cu->data; ca.y = (uint16_t*)y->data;
    ca.sidx = cidx && cidx->data ? (const int32_t*)cidx->data : nullptr;
    ca.hini = hini && hini->data ? (const int32_t*)hini->data : nullptr;
    ca.nacc = nacc && nacc->data ? (const int32_t*)nacc->data : nullptr;
    ca.r = resid ? (const uint16_t*)resid->data : nullptr;
    ca.n = (uint32_t)n; ca.xld = (uint32_t)xld; ca.yld = (uint32_t)yld; ca.wld = (uint32_t)wld;
    ca.rld = (uint32_t)rld;
    if (cs && cs->data) {
        /* [n_slots, n, state_len]; a window too shallow for the taps is refused. The rollback
         * offset is checked on the device (a sequence whose offset does not fit writes nothing). */
        if (cs->rank != 3 || cdna_dim(cs, 1) < n || cdna_dim(cs, 2) < kHist) return CDNA_NO(RAD_E_SHAPE);
        ca.cs = (uint16_t*)cs->data;
        ca.cs_slot = cs->stride[0]; ca.cs_ch = cs->stride[1]; ca.cs_tok = cs->stride[2];
        ca.state_len = cdna_dim(cs, 2);
    }
    /* Eight channels a thread pays at prefill, where a thread walks a 32-token tile and the
     * 16-byte loads carry the traffic. At decode and verify heights (a few rows a sequence) the
     * launch is latency: one channel a thread puts 8x the threads on the card. */
    const bool v8 = T > 8 * N && n % 8 == 0 && xld % 8 == 0 && yld % 8 == 0 && al16(x->data) &&
                    al16(y->data) && (!resid || (rld % 8 == 0 && al16(resid->data)));
    const dim3 grid(blocks(v8 ? n / 8 : n, kConvThreads), (unsigned)((T + kConvBT - 1) / kConvBT),
                    (unsigned)N);
    if (v8) hipLaunchKernelGGL(ple_conv_w4_kernel<8>, grid, dim3(kConvThreads), 0, (hipStream_t)stream, ca);
    else    hipLaunchKernelGGL(ple_conv_w4_kernel<1>, grid, dim3(kConvThreads), 0, (hipStream_t)stream, ca);
    return done();
}

