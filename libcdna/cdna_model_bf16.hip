/* cdna_model_bf16.hip -- fused RMSNorm + FP8 / Wave64-FWHT-i8g activation quantisers for
 * AMD CDNA (gfx908, Instinct MI100, Wave64). Hardware-neutral elementwise, norm, RoPE, KV store,
 * and row-gather ops are served by libgeneric.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

enum : int { kNThreads = 256, kNWaves = kNThreads / kWave };

__device__ __forceinline__ float dt_load(const uint16_t* p, int f16)
{
    const uint16_t v = *p;
    return f16 ? f16_to_f32(v) : bf16_to_f32(v);
}

__device__ __forceinline__ float w_load(const void* w, int i, int wf, int f16)
{
    if (wf == 1) return ((const float*)w)[i];
    if (wf == 2) return f16_to_f32(((const uint16_t*)w)[i]);
    if (wf == 3) return bf16_to_f32(((const uint16_t*)w)[i]);
    return dt_load((const uint16_t*)w + i, f16);
}

/* ========================================================================== rmsnorm_quant_fp8 */

template <int GROUP, bool HAS_RES, bool HAS_OUT, int WF>
__global__ void __launch_bounds__(kNThreads)
rmsnorm_quant_fp8_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ res,
                         const void* __restrict__ w, uint8_t* __restrict__ q,
                         float* __restrict__ scale, uint16_t* __restrict__ out_bf16,
                         int n, long long x_ld, long long r_ld, long long q_ld,
                         long long s_ld, long long o_ld, float eps, float wadd)
{
    static_assert(GROUP % 4 == 0 && GROUP <= 512, "bad group");
    constexpr int kColsPerLane = 4;
    constexpr int kWaveCols    = kWave * kColsPerLane;          /* 256 on Wave64 */
    constexpr int kSub         = GROUP >= kWaveCols ? GROUP / kWaveCols : 1;
    constexpr int kPer         = GROUP <  kWaveCols ? kWaveCols / GROUP : 1;
    constexpr int kLanes       = GROUP <  kWaveCols ? GROUP / kColsPerLane : (int)kWave;
    constexpr int kGroupsWave  = kPer;                          /* 2 when GROUP=128 */
    constexpr int kGroupsPass  = kNWaves * kGroupsWave;         /* 8 groups = 1024 cols per pass */

    __shared__ float smem[kNWaves];
    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;

    const uint16_t* xr = x + (long long)row * x_ld;
    uint16_t*       rr = HAS_RES ? (res + (long long)row * r_ld) : nullptr;
    uint8_t*        qr = q + (long long)row * q_ld;
    float*          sr = scale + (long long)row * s_ld;
    uint16_t*       orow = HAS_OUT ? (out_bf16 + (long long)row * o_ld) : nullptr;

    float sq = 0.0f;
    for (int i = tid; i < n; i += kNThreads) {
        float v = bf16_to_f32(xr[i]);
        if constexpr (HAS_RES) {
            v += bf16_to_f32(rr[i]);
            const uint16_t rb = f32_to_bf16(v);
            rr[i] = rb;
            v = bf16_to_f32(rb);
        }
        sq += v * v;
    }
    const float sum = block_sum<kNThreads>(sq, smem);
    const float s   = rsqrtf(sum / (float)n + eps);

    const int ng = (n + GROUP - 1) / GROUP;
    for (int g_base = 0; g_base < ng; g_base += kGroupsPass) {
        const int g0 = g_base + wid * kGroupsWave;
        if (g0 >= ng) break;

        float vals[kSub][4];
        float amax = 0.0f;

#pragma unroll
        for (int sg = 0; sg < kSub; ++sg) {
            const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + j;
                float y = 0.0f;
                if (c < n) {
                    const float xv = HAS_RES ? bf16_to_f32(rr[c]) : bf16_to_f32(xr[c]);
                    const float wi = w_load(w, c, WF, 0) + wadd;
                    const uint16_t yb = f32_to_bf16(xv * s * wi);
                    if constexpr (HAS_OUT) orow[c] = yb;
                    y = bf16_to_f32(yb);
                }
                vals[sg][j] = y;
                amax = fmaxf(amax, fabsf(y));
            }
        }

        amax = cdna_xor_max<kLanes>(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        const int g = g0 + (kPer > 1 ? lane / kLanes : 0);
        if ((lane & (kLanes - 1)) == 0 && g < ng)
            sr[g] = sc;

#pragma unroll
        for (int sg = 0; sg < kSub; ++sg) {
            const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
            if (c0 < n) {
                const uint8_t b0 = f32_to_e4m3(vals[sg][0] * inv);
                const uint8_t b1 = (c0 + 1 < n) ? f32_to_e4m3(vals[sg][1] * inv) : 0;
                const uint8_t b2 = (c0 + 2 < n) ? f32_to_e4m3(vals[sg][2] * inv) : 0;
                const uint8_t b3 = (c0 + 3 < n) ? f32_to_e4m3(vals[sg][3] * inv) : 0;
                *(uint32_t*)(qr + c0) = (uint32_t)b0 | ((uint32_t)b1 << 8) |
                                        ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
            }
        }
    }
}

/* ====================================================================== rmsnorm_had_quant_i8g */

__device__ __forceinline__ void fwht128_wave64_norm(float& v0, float& v1, int lane)
{
    {
        const float a = v0, b = v1;
        v0 = a + b;
        v1 = a - b;
    }
    #define FWHT_STAGE(MASK)                                        \
        do {                                                        \
            const float p0 = cdna_xor_lane<MASK>(v0);               \
            const float p1 = cdna_xor_lane<MASK>(v1);               \
            const bool  hi = (lane & (MASK)) != 0;                  \
            v0 = hi ? (p0 - v0) : (v0 + p0);                        \
            v1 = hi ? (p1 - v1) : (v1 + p1);                        \
        } while (0)
    FWHT_STAGE(1);
    FWHT_STAGE(2);
    FWHT_STAGE(4);
    FWHT_STAGE(8);
    FWHT_STAGE(16);
    FWHT_STAGE(32);
    #undef FWHT_STAGE
}

/* NTH threads a row: 256, or 1024 when the rows are fewer than the CUs (decode: M = 1). One block
 * walks the row's groups wave by wave, each a 6-stage cross-lane FWHT, so at M = 1 four waves
 * did 10 groups of a 5120-wide row in series on one CU: 35 us a call, ~13% of Qwen 3.8's decode. */
template <int GROUP, bool HAS_RES, bool HAS_OUT, int WF, int NTH>
__global__ void __launch_bounds__(NTH)
rmsnorm_had_quant_i8g_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ res,
                             const void* __restrict__ w, int8_t* __restrict__ q,
                             float* __restrict__ scale, uint16_t* __restrict__ out_bf16,
                             int n, long long x_ld, long long r_ld, long long q_ld,
                             long long s_ld, long long o_ld, float eps, float wadd)
{
    static_assert(GROUP == 128 || GROUP == 256, "GROUP must be 128 or 256");
    constexpr int kBlocks = GROUP / 128;

    constexpr int kNW = NTH / kWave;
    __shared__ float smem[kNW];
    const int row  = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;

    const uint16_t* xr   = x + (long long)row * x_ld;
    uint16_t*       rr   = HAS_RES ? (res + (long long)row * r_ld) : nullptr;
    int8_t*         qr   = q + (long long)row * q_ld;
    float*          sr   = scale + (long long)row * s_ld;
    uint16_t*       orow = HAS_OUT ? (out_bf16 + (long long)row * o_ld) : nullptr;

    float sq = 0.0f;
    for (int i = tid; i < n; i += NTH) {
        float v = bf16_to_f32(xr[i]);
        if constexpr (HAS_RES) {
            v += bf16_to_f32(rr[i]);
            const uint16_t rb = f32_to_bf16(v);
            rr[i] = rb;
            v = bf16_to_f32(rb);
        }
        sq += v * v;
    }
    const float sum = block_sum<NTH>(sq, smem);
    const float s   = rsqrtf(sum / (float)n + eps);

    const int ng = n / GROUP;
    for (int g = wid; g < ng; g += kNW) {
        float v0[kBlocks], v1[kBlocks];
        float amax = 0.0f;

#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int c = g * GROUP + b * 128 + 2 * lane;
            const float xv0 = HAS_RES ? bf16_to_f32(rr[c])     : bf16_to_f32(xr[c]);
            const float xv1 = HAS_RES ? bf16_to_f32(rr[c + 1]) : bf16_to_f32(xr[c + 1]);
            const float wi0 = w_load(w, c,     WF, 0) + wadd;
            const float wi1 = w_load(w, c + 1, WF, 0) + wadd;
            const uint16_t yb0 = f32_to_bf16(xv0 * s * wi0);
            const uint16_t yb1 = f32_to_bf16(xv1 * s * wi1);
            if constexpr (HAS_OUT) {
                orow[c]     = yb0;
                orow[c + 1] = yb1;
            }
            v0[b] = bf16_to_f32(yb0);
            v1[b] = bf16_to_f32(yb1);
            fwht128_wave64_norm(v0[b], v1[b], lane);
            amax = fmaxf(amax, fmaxf(fabsf(v0[b]), fabsf(v1[b])));
        }

        amax = wave_max(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0)
            sr[g] = sc;

#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int c = g * GROUP + b * 128 + 2 * lane;
            const uint8_t q0 = (uint8_t)f32_to_i8_rne(v0[b] * inv);
            const uint8_t q1 = (uint8_t)f32_to_i8_rne(v1[b] * inv);
            *(uint16_t*)(qr + c) = (uint16_t)q0 | ((uint16_t)q1 << 8);
        }
    }
}

/* ======================================================= wres_read_had_quant_i8g (and _dual)
 *
 * libref's wres_read_had_quant_i8g: x_i = bf16(sum_k a_k s_k[i]) with a_k = bf16(sigmoid(r_k)),
 * the products and sums apart (no fma), as cdna_rad_wres_read; then rmsnorm_had_quant_i8g_kernel's
 * norm, rotation and int8 groups over x. A block a row; the read row stays in LDS between the
 * passes. DUAL reads `s` once for two ports (two coefficient sets and gains, two outputs). */
constexpr int kWresMaxN = 8192, kWresMaxS = 8;

template <int GROUP, bool DUAL, int NTH>
__global__ void __launch_bounds__(NTH)
wres_had_quant_i8g_kernel(const uint16_t* __restrict__ st, const float* __restrict__ r0,
                          const float* __restrict__ r1, const void* __restrict__ w0,
                          const void* __restrict__ w1, int wf, int8_t* __restrict__ q0,
                          int8_t* __restrict__ q1, float* __restrict__ sc0, float* __restrict__ sc1,
                          uint16_t* __restrict__ o0, uint16_t* __restrict__ o1, int n, int ns,
                          long long s_ld, long long q_ld0, long long q_ld1, long long s_ld0,
                          long long s_ld1, long long o_ld0, long long o_ld1, float eps, float wadd)
{
    constexpr int kP = DUAL ? 2 : 1;
    constexpr int kBlocks = GROUP / 128;
    constexpr int kNW = NTH / kWave;
    __shared__ float smem[kNW];
    __shared__ uint16_t xs[kP][kWresMaxN];
    const int row = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int lane = tid & (kWave - 1), wid = tid / kWave;
    float f[kP][kWresMaxS];
#pragma unroll
    for (int p = 0; p < kP; ++p)
#pragma unroll
        for (int k = 0; k < kWresMaxS; ++k) {
            const float* rl = p ? r1 : r0;
            f[p][k] = k < ns ? bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-rl[k])))) : 0.0f;
        }
    const uint16_t* sr = st + (long long)row * s_ld;
    float sq[kP] = {};
    for (int i = tid; i < n; i += NTH) {
        float acc[kP] = {};
        for (int k = 0; k < ns; ++k) {
            const float v = bf16_to_f32(sr[(long long)k * n + i]);
#pragma unroll
            for (int p = 0; p < kP; ++p) {
                const float pr = __fmul_rn(f[p][k], v);
                acc[p] = __fadd_rn(acc[p], pr);
            }
        }
#pragma unroll
        for (int p = 0; p < kP; ++p) {
            const uint16_t xb = f32_to_bf16(acc[p]);
            xs[p][i] = xb;
            const float x = bf16_to_f32(xb);
            sq[p] += x * x;
        }
    }
    float rs[kP];
#pragma unroll
    for (int p = 0; p < kP; ++p) {
        const float sum = block_sum<NTH>(sq[p], smem);
        rs[p] = rsqrtf(sum / (float)n + eps);
        __syncthreads();
    }
    const int ng = n / GROUP;
    for (int gg = wid; gg < kP * ng; gg += kNW) {
        const int p = gg / ng, g = gg - p * ng;
        const void* w = p ? w1 : w0;
        uint16_t* orow = p ? o1 : o0;
        if (orow) orow += (long long)row * (p ? o_ld1 : o_ld0);
        int8_t* qr = (p ? q1 : q0) + (long long)row * (p ? q_ld1 : q_ld0);
        float* srow = (p ? sc1 : sc0) + (long long)row * (p ? s_ld1 : s_ld0);
        const float s = p ? rs[kP - 1] : rs[0];
        float v0[kBlocks], v1[kBlocks];
        float amax = 0.0f;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int c = g * GROUP + b * 128 + 2 * lane;
            const float xv0 = bf16_to_f32(xs[p][c]), xv1 = bf16_to_f32(xs[p][c + 1]);
            const float wi0 = w_load(w, c, wf, 0) + wadd;
            const float wi1 = w_load(w, c + 1, wf, 0) + wadd;
            const uint16_t yb0 = f32_to_bf16(xv0 * s * wi0);
            const uint16_t yb1 = f32_to_bf16(xv1 * s * wi1);
            if (orow) { orow[c] = yb0; orow[c + 1] = yb1; }
            v0[b] = bf16_to_f32(yb0);
            v1[b] = bf16_to_f32(yb1);
            fwht128_wave64_norm(v0[b], v1[b], lane);
            amax = fmaxf(amax, fmaxf(fabsf(v0[b]), fabsf(v1[b])));
        }
        amax = wave_max(amax);
        const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0) srow[g] = sc;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const int c = g * GROUP + b * 128 + 2 * lane;
            const uint8_t a0 = (uint8_t)f32_to_i8_rne(v0[b] * inv);
            const uint8_t a1 = (uint8_t)f32_to_i8_rne(v1[b] * inv);
            *(uint16_t*)(qr + c) = (uint16_t)a0 | ((uint16_t)a1 << 8);
        }
    }
}

/* ==================================================== relu2_clamped_had_quant_i8g
 * libref's: t = limit tanh(x / limit) (bf16 under `round`), max(t, 0) NaN-propagating, bf16(t^2)
 * (to `out` when bound), then the rotation and int8 groups. A wave a (row, group). */
__device__ __forceinline__ float relu2c_h(float v, float limit, float linv, int round)
{
    float t = limit * tanhf(linv != 0.0f ? v * linv : v / limit);
    if (round) t = bf16_to_f32(f32_to_bf16(t));
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;
    return t * t;
}

template <int GROUP>
__global__ void __launch_bounds__(256)
relu2_had_quant_i8g_kernel(const uint16_t* __restrict__ x, int8_t* __restrict__ q,
                           float* __restrict__ sc, uint16_t* __restrict__ out, int M, int n,
                           long long x_ld, long long q_ld, long long s_ld, long long o_ld,
                           float limit, float linv, int round)
{
    constexpr int kBlocks = GROUP / 128;
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int ng = n / GROUP;
    const long long gw = (long long)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    if (gw >= (long long)M * ng) return;
    const int row = (int)(gw / ng), g = (int)(gw - (long long)row * ng);
    const uint16_t* xr = x + (long long)row * x_ld;
    float v0[kBlocks], v1[kBlocks];
    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int c = g * GROUP + b * 128 + 2 * lane;
        const uint16_t y0 = f32_to_bf16(relu2c_h(bf16_to_f32(xr[c]), limit, linv, round));
        const uint16_t y1 = f32_to_bf16(relu2c_h(bf16_to_f32(xr[c + 1]), limit, linv, round));
        if (out) { out[(long long)row * o_ld + c] = y0; out[(long long)row * o_ld + c + 1] = y1; }
        v0[b] = bf16_to_f32(y0);
        v1[b] = bf16_to_f32(y1);
        fwht128_wave64_norm(v0[b], v1[b], lane);
        amax = fmaxf(amax, fmaxf(fabsf(v0[b]), fabsf(v1[b])));
    }
    amax = wave_max(amax);
    const float s   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / s) : 0.0f;
    if (lane == 0) sc[(long long)row * s_ld + g] = s;
    int8_t* qr = q + (long long)row * q_ld;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int c = g * GROUP + b * 128 + 2 * lane;
        const uint8_t a0 = (uint8_t)f32_to_i8_rne(v0[b] * inv);
        const uint8_t a1 = (uint8_t)f32_to_i8_rne(v1[b] * inv);
        *(uint16_t*)(qr + c) = (uint16_t)a0 | ((uint16_t)a1 << 8);
    }
}

/* ===================================================== gate_had_quant_i8g
 * libr4d's gate_quant_fp8 body at rotated int8 codes: a = bf16(act(gate)), h = bf16(a x) (to `out`
 * when bound), then the width-128 rotation and int8 groups. ACT 0 silu, 1 sigmoid. A wave a
 * (row, group); rows of gate, x, out at their own pitches. */
template <int GROUP, int ACT>
__global__ void __launch_bounds__(256)
gate_had_quant_i8g_kernel(const uint16_t* __restrict__ gt, const uint16_t* __restrict__ x,
                          int8_t* __restrict__ q, float* __restrict__ sc, uint16_t* __restrict__ out,
                          int M, int n, long long g_ld, long long x_ld, long long q_ld,
                          long long s_ld, long long o_ld)
{
    constexpr int kBlocks = GROUP / 128;
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int ng = n / GROUP;
    const long long gw = (long long)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    if (gw >= (long long)M * ng) return;
    const int row = (int)(gw / ng), g = (int)(gw - (long long)row * ng);
    float v0[kBlocks], v1[kBlocks];
    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int c = g * GROUP + b * 128 + 2 * lane;
        float h[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float gv = bf16_to_f32(gt[(long long)row * g_ld + c + j]);
            const float av = bf16_to_f32(f32_to_bf16(ACT == 0 ? gv / (1.0f + expf(-gv))
                                                              : 1.0f / (1.0f + expf(-gv))));
            const uint16_t hb = f32_to_bf16(av * bf16_to_f32(x[(long long)row * x_ld + c + j]));
            if (out) out[(long long)row * o_ld + c + j] = hb;
            h[j] = bf16_to_f32(hb);
        }
        v0[b] = h[0];
        v1[b] = h[1];
        fwht128_wave64_norm(v0[b], v1[b], lane);
        amax = fmaxf(amax, fmaxf(fabsf(v0[b]), fabsf(v1[b])));
    }
    amax = wave_max(amax);
    const float s   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / s) : 0.0f;
    if (lane == 0) sc[(long long)row * s_ld + g] = s;
    int8_t* qr = q + (long long)row * q_ld;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int c = g * GROUP + b * 128 + 2 * lane;
        const uint8_t a0 = (uint8_t)f32_to_i8_rne(v0[b] * inv);
        const uint8_t a1 = (uint8_t)f32_to_i8_rne(v1[b] * inv);
        *(uint16_t*)(qr + c) = (uint16_t)a0 | ((uint16_t)a1 << 8);
    }
}

int weight_fmt(uint32_t dt, int act_f16)
{
    if (dt == RAD_F32)  return 1;
    if (dt == RAD_F16)  return act_f16 ? 0 : 2;
    if (dt == RAD_BF16) return act_f16 ? 3 : 0;
    return -1;
}

}  // namespace

/* ============================================================================ RadLaunchFn shims */

extern "C" int cdna_rad_rmsnorm_quant_fp8(const RadArgs* a, RadStream stream)
{
    const RadTensor* X   = cdna_opt(a, 0);
    const RadTensor* Res = cdna_opt(a, 1);
    const RadTensor* W   = cdna_opt(a, 2);
    const RadTensor* Q   = cdna_opt(a, 3);
    const RadTensor* S   = cdna_opt(a, 4);
    const RadTensor* Out = cdna_opt(a, 5);
    if (!X || !W || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Res && Res->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (Out && Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const int wf = weight_fmt(W->dtype, 0);
    if (wf < 0) return CDNA_NO(RAD_E_DTYPE);

    const long long n     = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || (n % 4) != 0 || group != 128) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(W) < n || !cdna_contig(W)) return CDNA_NO(RAD_E_SHAPE);
    const long long ng = (n + group - 1) / group;

    long long M = 0, mr = 0, mq = 0, ms = 0, mo = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long r_ld = Res ? cdna_rows_pitch(Res, n, &mr) : n;
    const long long q_ld = cdna_rows_pitch(Q, n, &mq);
    const long long s_ld = cdna_rows_pitch(S, ng, &ms);
    const long long o_ld = Out ? cdna_rows_pitch(Out, n, &mo) : n;
    if (x_ld < 0 || r_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || mq != M || ms != M || (Res && mr != M) || (Out && mo != M))
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 4) || (q_ld % 4) != 0) return CDNA_NO(RAD_E_ALIGN);

    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M), block(kNThreads);

#define LAUNCH_RQ(HR, HO, WFV) \
    CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_quant_fp8_kernel<128, HR, HO, WFV>)), grid, block, s, \
                 (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr, cdna_p(W), \
                 (uint8_t*)cdna_p(Q), (float*)cdna_p(S), Out ? (uint16_t*)cdna_p(Out) : nullptr, \
                 (int)n, x_ld, r_ld, q_ld, s_ld, o_ld, eps, wadd)
#define LAUNCH_RQ_WF(HR, HO) \
    do { if (wf == 0) LAUNCH_RQ(HR, HO, 0); else if (wf == 1) LAUNCH_RQ(HR, HO, 1); else LAUNCH_RQ(HR, HO, 2); } while (0)
    if (Res) {
        if (Out) LAUNCH_RQ_WF(true, true);
        else     LAUNCH_RQ_WF(true, false);
    } else {
        if (Out) LAUNCH_RQ_WF(false, true);
        else     LAUNCH_RQ_WF(false, false);
    }
#undef LAUNCH_RQ_WF
#undef LAUNCH_RQ
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_rmsnorm_had_quant_i8g(const RadArgs* a, RadStream stream)
{
    const RadTensor* X   = cdna_opt(a, 0);
    const RadTensor* Res = cdna_opt(a, 1);
    const RadTensor* W   = cdna_opt(a, 2);
    const RadTensor* Q   = cdna_opt(a, 3);
    const RadTensor* S   = cdna_opt(a, 4);
    const RadTensor* Out = cdna_opt(a, 5);
    if (!X || !W || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Res && Res->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (Out && Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const int wf = weight_fmt(W->dtype, 0);
    if (wf < 0) return CDNA_NO(RAD_E_DTYPE);

    const long long n     = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || (group != 128 && group != 256) || (n % group) != 0)
        return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(W) < n || !cdna_contig(W)) return CDNA_NO(RAD_E_SHAPE);
    const long long ng = n / group;

    long long M = 0, mr = 0, mq = 0, ms = 0, mo = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long r_ld = Res ? cdna_rows_pitch(Res, n, &mr) : n;
    const long long q_ld = cdna_rows_pitch(Q, n, &mq);
    const long long s_ld = cdna_rows_pitch(S, ng, &ms);
    const long long o_ld = Out ? cdna_rows_pitch(Out, n, &mo) : n;
    if (x_ld < 0 || r_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || mq != M || ms != M || (Res && mr != M) || (Out && mo != M))
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 2) || (q_ld % 2) != 0) return CDNA_NO(RAD_E_ALIGN);

    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const bool wide = M < 120;                         /* fewer rows than CUs */
    const dim3 grid((unsigned)M), block(wide ? 1024 : kNThreads);

#define LAUNCH_RHQ(G, HR, HO, WFV) \
    do { if (wide) LAUNCH_RHQ_T(G, HR, HO, WFV, 1024); else LAUNCH_RHQ_T(G, HR, HO, WFV, kNThreads); } while (0)
#define LAUNCH_RHQ_T(G, HR, HO, WFV, NTV) \
    CDNA_KLAUNCH(CDNA_KNAME((rmsnorm_had_quant_i8g_kernel<G, HR, HO, WFV, NTV>)), grid, block, s, \
                 (const uint16_t*)cdna_p(X), Res ? (uint16_t*)cdna_p(Res) : nullptr, cdna_p(W), \
                 (int8_t*)cdna_p(Q), (float*)cdna_p(S), Out ? (uint16_t*)cdna_p(Out) : nullptr, \
                 (int)n, x_ld, r_ld, q_ld, s_ld, o_ld, eps, wadd)
#define LAUNCH_RHQ_WF(G, HR, HO) \
    do { if (wf == 0) LAUNCH_RHQ(G, HR, HO, 0); else if (wf == 1) LAUNCH_RHQ(G, HR, HO, 1); else LAUNCH_RHQ(G, HR, HO, 2); } while (0)
#define LAUNCH_RHQ_G(G)                         \
    do {                                        \
        if (Res) {                              \
            if (Out) LAUNCH_RHQ_WF(G, true, true);  \
            else     LAUNCH_RHQ_WF(G, true, false); \
        } else {                                \
            if (Out) LAUNCH_RHQ_WF(G, false, true); \
            else     LAUNCH_RHQ_WF(G, false, false);\
        }                                       \
    } while (0)
    if (group == 128) LAUNCH_RHQ_G(128);
    else              LAUNCH_RHQ_G(256);
#undef LAUNCH_RHQ_G
#undef LAUNCH_RHQ_WF
#undef LAUNCH_RHQ
#undef LAUNCH_RHQ_T
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* wres_read_had_quant_i8g: s r w -> q scale [out_bf16]; _dual: s r0 w0 r1 w1 -> q0 s0 [y0] q1 s1 [y1]. */
static int launch_wres_hq(const RadArgs* a, RadStream stream, bool dual)
{
    const int np = dual ? 2 : 1;
    const RadTensor* S = cdna_opt(a, 0);
    const RadTensor *R[2] = {}, *W[2] = {}, *Q[2] = {}, *Sc[2] = {}, *O[2] = {};
    for (int p = 0; p < np; ++p) {
        R[p]  = cdna_opt(a, dual ? 1 + 2 * p : 1);
        W[p]  = cdna_opt(a, dual ? 2 + 2 * p : 2);
        Q[p]  = cdna_opt(a, dual ? 5 + 3 * p : 3);
        Sc[p] = cdna_opt(a, dual ? 6 + 3 * p : 4);
        O[p]  = cdna_opt(a, dual ? 7 + 3 * p : 5);
    }
    if (!S || S->dtype != RAD_BF16) return CDNA_NO(S ? RAD_E_DTYPE : RAD_E_INVAL);
    const long long n = cdna_geti_or(a, "n", 0), ns = cdna_geti_or(a, "streams", 0),
                    group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || n > kWresMaxN || ns < 1 || ns > kWresMaxS || (group != 128 && group != 256) ||
        n % group)
        return CDNA_NO(RAD_E_SHAPE);
    const long long ng = n / group;
    long long M = 0;
    const long long s_ld = cdna_rows_pitch(S, ns * n, &M);
    if (s_ld < 0 || M <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long q_ld[2] = {}, sl[2] = {}, o_ld[2] = {};
    int wf = -1;
    for (int p = 0; p < np; ++p) {
        if (!R[p] || !W[p] || !Q[p] || !Sc[p]) return CDNA_NO(RAD_E_INVAL);
        if (R[p]->dtype != RAD_F32 || Q[p]->dtype != RAD_I8 || Sc[p]->dtype != RAD_F32 ||
            (O[p] && O[p]->dtype != RAD_BF16))
            return CDNA_NO(RAD_E_DTYPE);
        const int f = weight_fmt(W[p]->dtype, 0);
        if (f < 0 || (wf >= 0 && f != wf)) return CDNA_NO(RAD_E_DTYPE);
        wf = f;
        if (!cdna_contig(R[p]) || cdna_numel(R[p]) < ns || !cdna_contig(W[p]) || cdna_numel(W[p]) < n)
            return CDNA_NO(RAD_E_SHAPE);
        long long mq = 0, ms = 0, mo = 0;
        q_ld[p] = cdna_rows_pitch(Q[p], n, &mq);
        sl[p]   = cdna_rows_pitch(Sc[p], ng, &ms);
        o_ld[p] = O[p] ? cdna_rows_pitch(O[p], n, &mo) : 0;
        if (q_ld[p] < 0 || sl[p] < 0 || o_ld[p] < 0 || mq < M || ms < M || (O[p] && mo < M))
            return CDNA_NO(RAD_E_SHAPE);
        if (!cdna_aligned(cdna_p(Q[p]), 2) || (q_ld[p] % 2)) return CDNA_NO(RAD_E_ALIGN);
    }
    const float eps  = (float)cdna_getf_or(a, "eps", 1e-6);
    const float wadd = (float)cdna_getf_or(a, "wadd", 0.0);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const bool wide = M < 120;
    const int p1 = dual ? 1 : 0;
#define LWH(G, D, NT)                                                                              \
    CDNA_KLAUNCH(CDNA_KNAME((wres_had_quant_i8g_kernel<G, D, NT>)), dim3((unsigned)M), dim3(NT), s, \
                 (const uint16_t*)cdna_p(S), (const float*)cdna_p(R[0]), (const float*)cdna_p(R[p1]), \
                 cdna_p(W[0]), cdna_p(W[p1]), wf, (int8_t*)cdna_p(Q[0]), (int8_t*)cdna_p(Q[p1]),     \
                 (float*)cdna_p(Sc[0]), (float*)cdna_p(Sc[p1]),                                       \
                 O[0] ? (uint16_t*)cdna_p(O[0]) : nullptr, O[p1] ? (uint16_t*)cdna_p(O[p1]) : nullptr, \
                 (int)n, (int)ns, s_ld, q_ld[0], q_ld[p1], sl[0], sl[p1], o_ld[0], o_ld[p1], eps, wadd)
#define LWH_T(G, D) do { if (wide) LWH(G, D, 1024); else LWH(G, D, 256); } while (0)
#define LWH_D(G) do { if (dual) LWH_T(G, true); else LWH_T(G, false); } while (0)
    if (group == 128) LWH_D(128); else LWH_D(256);
#undef LWH_D
#undef LWH_T
#undef LWH
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_wres_read_had_quant_i8g(const RadArgs* a, RadStream s)
{ return launch_wres_hq(a, s, false); }

extern "C" int cdna_rad_wres_read_had_quant_i8g_dual(const RadArgs* a, RadStream s)
{ return launch_wres_hq(a, s, true); }

/* relu2_clamped_had_quant_i8g: x -> q scale [out_bf16]. */
extern "C" int cdna_rad_relu2_clamped_had_quant_i8g(const RadArgs* a, RadStream stream)
{
    const RadTensor *X = cdna_opt(a, 0), *Q = cdna_opt(a, 1), *S = cdna_opt(a, 2), *O = cdna_opt(a, 3);
    if (!X || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32 ||
        (O && O->dtype != RAD_BF16))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), group = cdna_geti_or(a, "group", 128);
    const float limit = (float)cdna_getf_or(a, "limit", 0.0);
    const int round = cdna_geti_or(a, "round", 0) != 0;
    if (n <= 0 || (group != 128 && group != 256) || n % group || !(limit > 0.0f) || !isfinite(limit))
        return CDNA_NO(RAD_E_SHAPE);
    const long long ng = n / group;
    long long M = 0, mq = 0, ms = 0, mo = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M), q_ld = cdna_rows_pitch(Q, n, &mq),
                    s_ld = cdna_rows_pitch(S, ng, &ms), o_ld = O ? cdna_rows_pitch(O, n, &mo) : 0;
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0 || M <= 0 || mq < M || ms < M || (O && mo < M))
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 2) || (q_ld % 2)) return CDNA_NO(RAD_E_ALIGN);
    const uint32_t lb = __builtin_bit_cast(uint32_t, limit);
    const float linv = (lb & 0x7fffffu) == 0 ? 1.0f / limit : 0.0f;
    const unsigned blocks = (unsigned)((M * ng + 3) / 4);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
#define LR2H(G) CDNA_KLAUNCH(CDNA_KNAME((relu2_had_quant_i8g_kernel<G>)), dim3(blocks), dim3(256), s, \
                 (const uint16_t*)cdna_p(X), (int8_t*)cdna_p(Q), (float*)cdna_p(S),                  \
                 O ? (uint16_t*)cdna_p(O) : nullptr, (int)M, (int)n, x_ld, q_ld, s_ld, o_ld, limit, linv, round)
    if (group == 128) LR2H(128); else LR2H(256);
#undef LR2H
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* ============================================ gemm_nt_q epilogue fusions (decode, M <= 64)
 * gemm_nt_q_quant_fp8 and gemm_nt_q_relu2_had_i8g as the pairs they replace, back to back:
 * gemm_nt_q_i8a8_m16, then quant_act_fp8 or relu2_clamped_had_quant_i8g over that bf16 product.
 * out_bf16 is the product for the first (so the GEMM writes it there), the activation for the
 * second (the product goes to scratch and the activation kernel writes it). */
extern "C" int64_t cdna_rad_gemm_nt_q_epi_scratch(const RadArgs* a)
{
    const int64_t M = cdna_geti_or(a, "M", 0), N = cdna_geti_or(a, "N", 0);
    return (M > 0 && N > 0) ? M * N * 2 + 256 : 0;
}

static int gemm_epi_product(const RadArgs* a, RadStream stream, RadTensor* Y, bool into_out)
{
    if (a->n_t < 6) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* Ob = into_out ? cdna_opt(a, 6) : nullptr;
    const long long N = cdna_geti_or(a, "N", 0), K = cdna_geti_or(a, "K", 0);
    long long M = 0;
    const RadTensor* A = cdna_opt(a, 0);
    if (!A || N <= 0 || K <= 0 || cdna_rows_pitch(A, K, &M) < 0 || M <= 0) return CDNA_NO(RAD_E_SHAPE);
    if (Ob) {
        *Y = *Ob;
    } else {
        if (!a->scratch || a->scratch_bytes < M * N * 2 + 256) return CDNA_NO(RAD_E_INVAL);
        *Y = RadTensor{};
        Y->data = (void*)(((uintptr_t)a->scratch + 255) & ~(uintptr_t)255);
        Y->dtype = RAD_BF16; Y->rank = 2;
        Y->shape[0] = M; Y->shape[1] = N; Y->stride[0] = N; Y->stride[1] = 1;
    }
    RadTensor tg[5] = { a->t[0], a->t[1], a->t[2], a->t[3], *Y };
    RadArgs ag = *a;
    ag.t = tg; ag.n_t = 5;
    ag.scratch = nullptr; ag.scratch_bytes = 0;
    return cdna_rad_gemm_nt_q_i8a8_m16(&ag, stream);
}

extern "C" int cdna_rad_gemm_nt_q_quant_fp8(const RadArgs* a, RadStream stream)
{
    RadTensor Y{};
    int rc = gemm_epi_product(a, stream, &Y, true);
    if (rc != RAD_OK) return rc;
    RadTensor tq[3] = { Y, a->t[4], a->t[5] };
    const RadParam pq[] = { RAD_INT("n", cdna_geti_or(a, "N", 0)),
                            RAD_INT("group", cdna_geti_or(a, "out_group", 32)),
                            RAD_INT("ue8m0", cdna_geti_or(a, "ue8m0", 0)), RAD_STR("dtype", "bf16") };
    RadArgs aq = *a;
    aq.t = tq; aq.n_t = 3; aq.p = pq; aq.n_p = 4;
    aq.scratch = nullptr; aq.scratch_bytes = 0;
    return cdna_rad_quant_act_fp8(&aq, stream);
}

extern "C" int cdna_rad_gemm_nt_q_relu2_had_i8g(const RadArgs* a, RadStream stream)
{
    RadTensor Y{};
    int rc = gemm_epi_product(a, stream, &Y, false);
    if (rc != RAD_OK) return rc;
    const RadTensor* Ob = cdna_opt(a, 6);
    RadTensor tq[4] = { Y, a->t[4], a->t[5], Ob ? *Ob : RadTensor{} };
    const RadParam pq[] = { RAD_INT("n", cdna_geti_or(a, "N", 0)),
                            RAD_INT("group", cdna_geti_or(a, "group", 128)),
                            RAD_F64("limit", cdna_getf_or(a, "limit", 0.0)),
                            RAD_INT("round", cdna_geti_or(a, "round", 0)), RAD_STR("dtype", "bf16") };
    RadArgs aq = *a;
    aq.t = tq; aq.n_t = Ob ? 4 : 3; aq.p = pq; aq.n_p = 5;
    aq.scratch = nullptr; aq.scratch_bytes = 0;
    return cdna_rad_relu2_clamped_had_quant_i8g(&aq, stream);
}

/* gate_had_quant_i8g: gate x -> q scale [out_bf16]; rows = numel(x) / n (a [T, heads, hd] view is
 * T * heads rows when its pitches are uniform). x_groups 1 only. */
extern "C" int cdna_rad_gate_had_quant_i8g(const RadArgs* a, RadStream stream)
{
    const RadTensor *G = cdna_opt(a, 0), *X = cdna_opt(a, 1), *Q = cdna_opt(a, 2),
                    *S = cdna_opt(a, 3), *O = cdna_opt(a, 4);
    if (!G || !X || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (G->dtype != RAD_BF16 || X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32 ||
        (O && O->dtype != RAD_BF16))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), group = cdna_geti_or(a, "group", 128);
    if (cdna_geti_or(a, "x_groups", 1) != 1) return CDNA_NO(RAD_E_UNSUPPORTED);
    const char* act = cdna_gets(a, "act");
    int mode = 1;
    if (act && *act) {
        if (!strcmp(act, "sigmoid")) mode = 1;
        else if (!strcmp(act, "silu")) mode = 0;
        else return CDNA_NO(RAD_E_UNSUPPORTED);
    }
    if (n <= 0 || (group != 128 && group != 256) || n % group) return CDNA_NO(RAD_E_SHAPE);
    const long long ng = n / group;
    long long M = 0, mg = 0, mq = 0, ms = 0, mo = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M), g_ld = cdna_rows_pitch(G, n, &mg),
                    q_ld = cdna_rows_pitch(Q, n, &mq), s_ld = cdna_rows_pitch(S, ng, &ms),
                    o_ld = O ? cdna_rows_pitch(O, n, &mo) : 0;
    if (x_ld < 0 || g_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || mg < M || mq < M || ms < M || (O && mo < M)) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 2) || (q_ld % 2)) return CDNA_NO(RAD_E_ALIGN);
    const unsigned blocks = (unsigned)((M * ng + 3) / 4);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
#define LGH(GR, AC) CDNA_KLAUNCH(CDNA_KNAME((gate_had_quant_i8g_kernel<GR, AC>)), dim3(blocks), dim3(256), s, \
                 (const uint16_t*)cdna_p(G), (const uint16_t*)cdna_p(X), (int8_t*)cdna_p(Q),                 \
                 (float*)cdna_p(S), O ? (uint16_t*)cdna_p(O) : nullptr, (int)M, (int)n, g_ld, x_ld, q_ld,      \
                 s_ld, o_ld)
    if (group == 128) { if (mode) LGH(128, 1); else LGH(128, 0); }
    else              { if (mode) LGH(256, 1); else LGH(256, 0); }
#undef LGH
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
