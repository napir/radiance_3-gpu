/* cdna_quant.hip -- activation quantisers and weight dequantiser for AMD CDNA (gfx908, Wave64):
 *   - quant_act_fp8       (row-major E4M3 + f32 scale per group)
 *   - quant_act_i8        (row-major int8 + f32 scale per row, optional per-group asum)
 *   - quant_act_i8g       (row-major int8 + f32 scale per group)
 *   - gated_quant_fp8     (silu/sigmoid gate_up + quant_act_fp8)
 *   - had_quant_act_i8g   (128-wide Walsh-Hadamard + int8 quantiser, group 128 or 256)
 *   - gated_had_quant_i8g (silu/sigmoid gate_up + 128-wide Walsh-Hadamard + int8 quantiser, group 128 or 256)
 *   - dequant             (joined rad.planes weight -> bf16/f16/f32)
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_planes.h"

namespace {

enum : int {
    kBlock       = 256,
    kWaves       = kBlock / kWave,   /* 4 waves of 64 */
    kColsPerLane = 4,
    kWaveCols    = kWave * kColsPerLane  /* 256 cols per wave */
};

/* ================================================================ quant_act_fp8 & quant_act_i8g */

/* E8M0 ceiling of a positive scale (quant_act_fp8's ue8m0 form, libref's ue8m0_ceil): the next
 * power of two at or above it, clamped to [2^-126, 2^127]. */
__device__ __forceinline__ float ue8m0_ceil(float raw)
{
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const uint32_t b = __float_as_uint(raw);
    uint32_t e = (b & 0x7f800000u) + ((b & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return __uint_as_float(e);
}

/* `live`: optional, rows at and past *live are left unwritten. */
template <int GROUP, bool IS_I8, bool UE8M0 = false>
__global__ void __launch_bounds__(kBlock)
quant_act_group_kernel(const uint16_t* __restrict__ x, uint8_t* __restrict__ q,
                       float* __restrict__ s, int M, int K, int ng,
                       long long x_ld, long long q_ld, long long s_ld,
                       const int32_t* __restrict__ live)
{
    static_assert(GROUP % kColsPerLane == 0 && GROUP <= 512, "bad group");
    constexpr int kSub   = GROUP >= kWaveCols ? GROUP / kWaveCols : 1;
    constexpr int kPer   = GROUP <  kWaveCols ? kWaveCols / GROUP : 1;
    constexpr int kLanes = GROUP <  kWaveCols ? GROUP / kColsPerLane : (int)kWave;

    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int row  = (int)blockIdx.x;
    const int g0   = ((int)blockIdx.y * kWaves + wid) * kPer;
    if (row >= M || g0 >= ng) return;
    if (live && row >= *live) return;

    const uint16_t* xr = x + (long long)row * x_ld;
    uint8_t*        qr = q + (long long)row * q_ld;

    float vals[kSub][4];
    float amax = 0.0f;

#pragma unroll
    for (int sg = 0; sg < kSub; ++sg) {
        const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = (c0 + j < K) ? bf16_to_f32(xr[c0 + j]) : 0.0f;
            vals[sg][j] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }

    amax = cdna_xor_max<kLanes>(amax);

    float sc, inv;
    if constexpr (IS_I8) {
        sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    } else {
        sc  = (amax > 0.0f) ? (UE8M0 ? ue8m0_ceil(amax * (1.0f / 448.0f)) : amax * (1.0f / 448.0f))
                            : 1.0f;
        inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    }

    const int g = g0 + (kPer > 1 ? lane / kLanes : 0);
    if ((lane & (kLanes - 1)) == 0 && g < ng)
        s[(long long)row * s_ld + g] = sc;

#pragma unroll
    for (int sg = 0; sg < kSub; ++sg) {
        const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
        if (c0 < K) {
            if constexpr (IS_I8) {
                const uint8_t b0 = (uint8_t)f32_to_i8_rne(vals[sg][0] * inv);
                const uint8_t b1 = (c0 + 1 < K) ? (uint8_t)f32_to_i8_rne(vals[sg][1] * inv) : 0;
                const uint8_t b2 = (c0 + 2 < K) ? (uint8_t)f32_to_i8_rne(vals[sg][2] * inv) : 0;
                const uint8_t b3 = (c0 + 3 < K) ? (uint8_t)f32_to_i8_rne(vals[sg][3] * inv) : 0;
                *(uint32_t*)(qr + c0) = (uint32_t)b0 | ((uint32_t)b1 << 8) |
                                        ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
            } else {
                const uint8_t b0 = f32_to_e4m3(vals[sg][0] * inv);
                const uint8_t b1 = (c0 + 1 < K) ? f32_to_e4m3(vals[sg][1] * inv) : 0;
                const uint8_t b2 = (c0 + 2 < K) ? f32_to_e4m3(vals[sg][2] * inv) : 0;
                const uint8_t b3 = (c0 + 3 < K) ? f32_to_e4m3(vals[sg][3] * inv) : 0;
                *(uint32_t*)(qr + c0) = (uint32_t)b0 | ((uint32_t)b1 << 8) |
                                        ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
            }
        }
    }
}

/* ============================================================================= gated_quant_fp8 */

template <int GROUP, int ACT, bool HAS_OUT, bool I8 = false>
__global__ void __launch_bounds__(kBlock)
gated_quant_fp8_kernel(const uint16_t* __restrict__ gu, uint8_t* __restrict__ q,
                       float* __restrict__ s, uint16_t* __restrict__ out_bf16,
                       int M, int n, int ng, long long gu_ld, long long q_ld,
                       long long s_ld, long long o_ld)
{
    constexpr int kSub   = GROUP >= kWaveCols ? GROUP / kWaveCols : 1;
    constexpr int kPer   = GROUP <  kWaveCols ? kWaveCols / GROUP : 1;
    constexpr int kLanes = GROUP <  kWaveCols ? GROUP / kColsPerLane : (int)kWave;

    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int row  = (int)blockIdx.x;
    const int g0   = ((int)blockIdx.y * kWaves + wid) * kPer;
    if (row >= M || g0 >= ng) return;

    const uint16_t* gur = gu + (long long)row * gu_ld;
    uint8_t*        qr  = q  + (long long)row * q_ld;
    uint16_t*       orw = HAS_OUT ? (out_bf16 + (long long)row * o_ld) : nullptr;

    float vals[kSub][4];
    float amax = 0.0f;

#pragma unroll
    for (int sg = 0; sg < kSub; ++sg) {
        const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + j;
            float v = 0.0f;
            if (c < n) {
                const float g = bf16_to_f32(gur[c]);
                const float u = bf16_to_f32(gur[n + c]);
                const float sig = 1.0f / (1.0f + expf(-g));
                const float prod = (ACT == 0 ? (g * sig) : sig) * u;
                const uint16_t pb = f32_to_bf16(prod);
                if constexpr (HAS_OUT) orw[c] = pb;
                v = bf16_to_f32(pb);
            }
            vals[sg][j] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }

    amax = cdna_xor_max<kLanes>(amax);
    constexpr float kTop = I8 ? 127.0f : 448.0f;
    const float sc  = (amax > 0.0f) ? (amax * (1.0f / kTop)) : 1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    const int g = g0 + (kPer > 1 ? lane / kLanes : 0);
    if ((lane & (kLanes - 1)) == 0 && g < ng)
        s[(long long)row * s_ld + g] = sc;
    auto code = [&](float v) -> uint8_t {
        if constexpr (I8) return (uint8_t)f32_to_i8_rne(fminf(fmaxf(v, -127.0f), 127.0f));
        else return f32_to_e4m3(v);
    };

#pragma unroll
    for (int sg = 0; sg < kSub; ++sg) {
        const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
        if (c0 < n) {
            const uint8_t b0 = code(vals[sg][0] * inv);
            const uint8_t b1 = (c0 + 1 < n) ? code(vals[sg][1] * inv) : 0;
            const uint8_t b2 = (c0 + 2 < n) ? code(vals[sg][2] * inv) : 0;
            const uint8_t b3 = (c0 + 3 < n) ? code(vals[sg][3] * inv) : 0;
            *(uint32_t*)(qr + c0) = (uint32_t)b0 | ((uint32_t)b1 << 8) |
                                    ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    }
}

/* =================================================== had_quant_act_i8g & gated_had_quant_i8g
 *
 * IQ8R (group 256) and i8a8h (group 128) both rotate each 128-column block by the 128-wide
 * Walsh-Hadamard transform (`fwht128`) and then quantise with one scale per `GROUP` columns.
 * One Wave64 wave owns one group:
 *   - For each 128-column block (`b` in `0 .. GROUP/128 - 1`), each of the 64 lanes holds 2
 *     consecutive floats (`v0` at `2*lane`, `v1` at `2*lane + 1`).
 *   - Stage 0 (stride 1): in-lane butterfly `(v0 + v1, v0 - v1)`.
 *   - Stages 1..6 (strides 2, 4, 8, 16, 32, 64 in elements -> lane XOR masks 1, 2, 4, 8, 16, 32):
 *     the remaining six butterfly stages over `v0` and `v1`.
 */
__device__ __forceinline__ void fwht128_wave64(float& v0, float& v1, int lane)
{
    /* Stage 0: stride 1 (in-lane pair) */
    {
        const float a = v0, b = v1;
        v0 = a + b;
        v1 = a - b;
    }
    /* Stages 1..6: lane xor masks 1, 2, 4, 8, 16, 32 */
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

template <int GROUP> /* 128 or 256 */
__global__ void __launch_bounds__(kBlock)
had_quant_act_i8g_kernel(const uint16_t* __restrict__ x, int8_t* __restrict__ q,
                         float* __restrict__ s, int M, int n, int ng,
                         long long x_ld, long long q_ld, long long s_ld)
{
    static_assert(GROUP == 128 || GROUP == 256, "GROUP must be 128 or 256");
    constexpr int kBlocks = GROUP / 128;

    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int row  = (int)blockIdx.x;
    const int g    = (int)blockIdx.y * kWaves + wid;
    if (row >= M || g >= ng) return;

    const uint16_t* xr = x + (long long)row * x_ld + g * GROUP;
    int8_t*         qr = q + (long long)row * q_ld + g * GROUP;

    float v0[kBlocks], v1[kBlocks];
    float amax = 0.0f;

#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int c = b * 128 + 2 * lane;
        v0[b] = bf16_to_f32(xr[c]);
        v1[b] = bf16_to_f32(xr[c + 1]);
        fwht128_wave64(v0[b], v1[b], lane);
        amax = fmaxf(amax, fmaxf(fabsf(v0[b]), fabsf(v1[b])));
    }

    amax = wave_max(amax);
    const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0)
        s[(long long)row * s_ld + g] = sc;

#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int c = b * 128 + 2 * lane;
        const uint8_t q0 = (uint8_t)f32_to_i8_rne(v0[b] * inv);
        const uint8_t q1 = (uint8_t)f32_to_i8_rne(v1[b] * inv);
        *(uint16_t*)(qr + c) = (uint16_t)q0 | ((uint16_t)q1 << 8);
    }
}

template <int GROUP, int ACT, bool HAS_OUT>
__global__ void __launch_bounds__(kBlock)
gated_had_quant_i8g_kernel(const uint16_t* __restrict__ gu, int8_t* __restrict__ q,
                           float* __restrict__ s, uint16_t* __restrict__ out_bf16,
                           int M, int n, int ng, long long gu_ld, long long q_ld,
                           long long s_ld, long long o_ld)
{
    static_assert(GROUP == 128 || GROUP == 256, "GROUP must be 128 or 256");
    constexpr int kBlocks = GROUP / 128;

    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int row  = (int)blockIdx.x;
    const int g    = (int)blockIdx.y * kWaves + wid;
    if (row >= M || g >= ng) return;

    const uint16_t* gur = gu + (long long)row * gu_ld;
    int8_t*         qr  = q  + (long long)row * q_ld + g * GROUP;
    uint16_t*       orw = HAS_OUT ? (out_bf16 + (long long)row * o_ld + g * GROUP) : nullptr;

    float v0[kBlocks], v1[kBlocks];
    float amax = 0.0f;

#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int c  = g * GROUP + b * 128 + 2 * lane;
        const int lc = b * 128 + 2 * lane;

        const float g0 = bf16_to_f32(gur[c]);
        const float u0 = bf16_to_f32(gur[n + c]);
        const float s0 = 1.0f / (1.0f + expf(-g0));
        const uint16_t p0 = f32_to_bf16((ACT == 0 ? (g0 * s0) : s0) * u0);

        const float g1 = bf16_to_f32(gur[c + 1]);
        const float u1 = bf16_to_f32(gur[n + c + 1]);
        const float s1 = 1.0f / (1.0f + expf(-g1));
        const uint16_t p1 = f32_to_bf16((ACT == 0 ? (g1 * s1) : s1) * u1);

        if constexpr (HAS_OUT) {
            orw[lc]     = p0;
            orw[lc + 1] = p1;
        }
        v0[b] = bf16_to_f32(p0);
        v1[b] = bf16_to_f32(p1);
        fwht128_wave64(v0[b], v1[b], lane);
        amax = fmaxf(amax, fmaxf(fabsf(v0[b]), fabsf(v1[b])));
    }

    amax = wave_max(amax);
    const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0)
        s[(long long)row * s_ld + g] = sc;

#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int lc = b * 128 + 2 * lane;
        const uint8_t q0 = (uint8_t)f32_to_i8_rne(v0[b] * inv);
        const uint8_t q1 = (uint8_t)f32_to_i8_rne(v1[b] * inv);
        *(uint16_t*)(qr + lc) = (uint16_t)q0 | ((uint16_t)q1 << 8);
    }
}

/* ===================================================================================== dequant */

template <int IN_DT, int S_DT, int Y_DT>
__global__ void __launch_bounds__(kBlock)
dequant_act_kernel(const void* __restrict__ q, const void* __restrict__ scale,
                   void* __restrict__ y, long long M, long long n, long long group,
                   long long ngrp, long long q_ld, long long s_ld, long long y_ld)
{
    const long long idx = (long long)blockIdx.x * kBlock + threadIdx.x;
    if (idx >= M * n) return;
    const long long r = idx / n, c = idx % n;

    float qv = 0.0f;
    if constexpr (IN_DT == 0) qv = (float)((const int8_t*)q)[r * q_ld + c];
    if constexpr (IN_DT == 1) qv = e4m3_to_f32(((const uint8_t*)q)[r * q_ld + c]);

    const long long gi = (group > 0) ? (c / group) : 0;
    const long long g_clamped = (gi < ngrp) ? gi : (ngrp - 1);
    float sv = 1.0f;
    if constexpr (S_DT == 2) sv = ((const float*)scale)[r * s_ld + g_clamped];
    if constexpr (S_DT == 1) sv = f16_to_f32 (((const uint16_t*)scale)[r * s_ld + g_clamped]);
    if constexpr (S_DT == 0) sv = bf16_to_f32(((const uint16_t*)scale)[r * s_ld + g_clamped]);

    const float val = qv * sv;
    if constexpr (Y_DT == 0) ((uint16_t*)y)[r * y_ld + c] = f32_to_bf16(val);
    if constexpr (Y_DT == 1) ((uint16_t*)y)[r * y_ld + c] = f32_to_f16(val);
    if constexpr (Y_DT == 2) ((float*)   y)[r * y_ld + c] = val;
}

}  // namespace

/* ============================================================================ RadLaunchFn shims */

static int launch_quant_group(const RadArgs* a, RadStream stream, bool is_i8)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* Q = cdna_opt(a, 1);
    const RadTensor* S = cdna_opt(a, 2);
    if (!X || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != (is_i8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3) || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);

    const long long K     = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (K <= 0 || (K % 4) != 0 || group < 4 || group > 512 || (group & (group - 1)) != 0)
        return CDNA_NO(RAD_E_SHAPE);
    const long long ng = (K + group - 1) / group;

    long long M = 0, mq = 0, ms = 0;
    const long long x_ld = cdna_rows_pitch(X, K, &M);
    const long long q_ld = cdna_rows_pitch(Q, K, &mq);
    const long long s_ld = cdna_rows_pitch(S, ng, &ms);
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 || mq != M || ms != M)
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 4) || (q_ld % 4) != 0) return CDNA_NO(RAD_E_ALIGN);

    /* quant_act_fp8's ue8m0 (power-of-two scales) and optional `live` (operand 3, one int32). */
    const bool ue8m0 = !is_i8 && cdna_geti_or(a, "ue8m0", 0) != 0;
    const RadTensor* L = is_i8 ? nullptr : cdna_opt(a, 3);
    if (L && L->data && L->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);
    const int32_t* live = L ? (const int32_t*)L->data : nullptr;

    hipStream_t s = (hipStream_t)(uintptr_t)stream;
#define LAUNCH_QG(G, I8V, UE)                                                           \
    do {                                                                                \
        constexpr int kPer = (G) < kWaveCols ? kWaveCols / (G) : 1;                     \
        const int gpb = kWaves * kPer;                                                  \
        const dim3 grid((unsigned)M, (unsigned)((ng + gpb - 1) / gpb)), block(kBlock);  \
        CDNA_KLAUNCH(CDNA_KNAME((quant_act_group_kernel<G, I8V, UE>)), grid, block, s,  \
                     (const uint16_t*)cdna_p(X), (uint8_t*)cdna_p(Q), (float*)cdna_p(S),\
                     (int)M, (int)K, (int)ng, x_ld, q_ld, s_ld, live);                  \
    } while (0)
    if (ue8m0) {
        if      (group == 32)  LAUNCH_QG(32,  false, true);
        else if (group == 128) LAUNCH_QG(128, false, true);
        else                   return CDNA_NO(RAD_E_SHAPE);
    } else if (!is_i8) {
        if      (group == 128) LAUNCH_QG(128, false, false);
        else if (group == 32)  LAUNCH_QG(32,  false, false);
        else if (group == 64)  LAUNCH_QG(64,  false, false);
        else if (group == 256) LAUNCH_QG(256, false, false);
        else                   return CDNA_NO(RAD_E_SHAPE);
    } else {
        if      (group == 128) LAUNCH_QG(128, true, false);
        else if (group == 64)  LAUNCH_QG(64,  true, false);
        else if (group == 256) LAUNCH_QG(256, true, false);
        else                   return CDNA_NO(RAD_E_SHAPE);
    }
#undef LAUNCH_QG
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* ue8m0 1: power-of-two scales (the MXFP8 activation of the MXFP4 experts, group 32). */
extern "C" int cdna_rad_quant_act_fp8(const RadArgs* a, RadStream s)
{
    return launch_quant_group(a, s, false);
}

extern "C" int cdna_rad_quant_act_i8g(const RadArgs* a, RadStream s)
{ return launch_quant_group(a, s, true); }

extern "C" int cdna_rad_gated_quant_fp8(const RadArgs* a, RadStream stream)
{
    const RadTensor* GU  = cdna_opt(a, 0);
    const RadTensor* Q   = cdna_opt(a, 1);
    const RadTensor* S   = cdna_opt(a, 2);
    const RadTensor* Out = cdna_opt(a, 3);
    if (!GU || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (GU->dtype != RAD_BF16 || (Q->dtype != RAD_F8E4M3 && Q->dtype != RAD_I8) || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Out && Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const bool qi8 = Q->dtype == RAD_I8;

    const char* act_s = cdna_gets(a, "act");
    int act = 0;
    if (act_s && *act_s) {
        if      (!std::strcmp(act_s, "silu"))    act = 0;
        else if (!std::strcmp(act_s, "sigmoid")) act = 1;
        else return CDNA_NO(RAD_E_UNSUPPORTED);
    }

    const long long n     = cdna_geti_or(a, "n", cdna_dim(Q, (int)Q->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || (n % 4) != 0 || group != 128) return CDNA_NO(RAD_E_SHAPE);
    const long long ng = (n + group - 1) / group;

    long long M = 0, mq = 0, ms = 0, mo = 0;
    const long long gu_ld = cdna_rows_pitch(GU, 2 * n, &M);
    const long long q_ld  = cdna_rows_pitch(Q, n, &mq);
    const long long s_ld  = cdna_rows_pitch(S, ng, &ms);
    const long long o_ld  = Out ? cdna_rows_pitch(Out, n, &mo) : n;
    if (gu_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0 || M <= 0 || mq != M || ms != M || (Out && mo != M))
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 4) || (q_ld % 4) != 0) return CDNA_NO(RAD_E_ALIGN);

    constexpr int kPer = kWaveCols / 128; /* 2 */
    const int gpb = kWaves * kPer;
    const dim3 grid((unsigned)M, (unsigned)((ng + gpb - 1) / gpb)), block(kBlock);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

#define GQ_LAUNCH(ACTV, OUTV, I8V)                                                                \
    CDNA_KLAUNCH(CDNA_KNAME((gated_quant_fp8_kernel<128, ACTV, OUTV, I8V>)), grid, block, s,       \
                 (const uint16_t*)cdna_p(GU), (uint8_t*)cdna_p(Q), (float*)cdna_p(S),               \
                 OUTV ? (uint16_t*)cdna_p(Out) : nullptr, (int)M, (int)n, (int)ng, gu_ld, q_ld,    \
                 s_ld, o_ld)
#define GQ_I8(ACTV, OUTV) do { if (qi8) GQ_LAUNCH(ACTV, OUTV, true); else GQ_LAUNCH(ACTV, OUTV, false); } while (0)
    if (act == 0) { if (Out) GQ_I8(0, true); else GQ_I8(0, false); }
    else          { if (Out) GQ_I8(1, true); else GQ_I8(1, false); }
#undef GQ_I8
#undef GQ_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_had_quant_act_i8g(const RadArgs* a, RadStream stream)
{
    const RadTensor* X = cdna_opt(a, 0);
    const RadTensor* Q = cdna_opt(a, 1);
    const RadTensor* S = cdna_opt(a, 2);
    if (!X || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);

    const long long n     = cdna_geti_or(a, "n", cdna_dim(X, (int)X->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || (group != 128 && group != 256) || (n % group) != 0)
        return CDNA_NO(RAD_E_SHAPE);
    const long long ng = n / group;

    long long M = 0, mq = 0, ms = 0;
    const long long x_ld = cdna_rows_pitch(X, n, &M);
    const long long q_ld = cdna_rows_pitch(Q, n, &mq);
    const long long s_ld = cdna_rows_pitch(S, ng, &ms);
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || M <= 0 || mq != M || ms != M)
        return CDNA_NO(RAD_E_SHAPE);

    const dim3 grid((unsigned)M, (unsigned)((ng + kWaves - 1) / kWaves)), block(kBlock);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (group == 128)
        CDNA_KLAUNCH(CDNA_KNAME((had_quant_act_i8g_kernel<128>)), grid, block, s,
                     (const uint16_t*)cdna_p(X), (int8_t*)cdna_p(Q), (float*)cdna_p(S),
                     (int)M, (int)n, (int)ng, x_ld, q_ld, s_ld);
    else
        CDNA_KLAUNCH(CDNA_KNAME((had_quant_act_i8g_kernel<256>)), grid, block, s,
                     (const uint16_t*)cdna_p(X), (int8_t*)cdna_p(Q), (float*)cdna_p(S),
                     (int)M, (int)n, (int)ng, x_ld, q_ld, s_ld);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gated_had_quant_i8g(const RadArgs* a, RadStream stream)
{
    const RadTensor* GU  = cdna_opt(a, 0);
    const RadTensor* Q   = cdna_opt(a, 1);
    const RadTensor* S   = cdna_opt(a, 2);
    const RadTensor* Out = cdna_opt(a, 3);
    if (!GU || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (GU->dtype != RAD_BF16 || Q->dtype != RAD_I8 || S->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (Out && Out->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);

    if (cdna_getf_or(a, "gate_cap", 0.0) != 0.0 || cdna_getf_or(a, "up_cap", 0.0) != 0.0)
        return CDNA_NO(RAD_E_UNSUPPORTED);

    const char* act_s = cdna_gets(a, "act");
    int act = 0;
    if (act_s && *act_s) {
        if      (!std::strcmp(act_s, "silu"))    act = 0;
        else if (!std::strcmp(act_s, "sigmoid")) act = 1;
        else return CDNA_NO(RAD_E_UNSUPPORTED);
    }

    const long long n     = cdna_geti_or(a, "n", cdna_dim(Q, (int)Q->rank - 1));
    const long long group = cdna_geti_or(a, "group", 128);
    if (n <= 0 || (group != 128 && group != 256) || (n % group) != 0)
        return CDNA_NO(RAD_E_SHAPE);
    const long long ng = n / group;

    long long M = 0, mq = 0, ms = 0, mo = 0;
    const long long gu_ld = cdna_rows_pitch(GU, 2 * n, &M);
    const long long q_ld  = cdna_rows_pitch(Q, n, &mq);
    const long long s_ld  = cdna_rows_pitch(S, ng, &ms);
    const long long o_ld  = Out ? cdna_rows_pitch(Out, n, &mo) : n;
    if (gu_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0 || M <= 0 || mq != M || ms != M || (Out && mo != M))
        return CDNA_NO(RAD_E_SHAPE);

    const dim3 grid((unsigned)M, (unsigned)((ng + kWaves - 1) / kWaves)), block(kBlock);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

#define LAUNCH_GHQ(G, ACTV, HO) \
    CDNA_KLAUNCH(CDNA_KNAME((gated_had_quant_i8g_kernel<G, ACTV, HO>)), grid, block, s, \
                 (const uint16_t*)cdna_p(GU), (int8_t*)cdna_p(Q), (float*)cdna_p(S), \
                 Out ? (uint16_t*)cdna_p(Out) : nullptr, (int)M, (int)n, (int)ng, gu_ld, q_ld, s_ld, o_ld)
    if (group == 128) {
        if (act == 0) { if (Out) LAUNCH_GHQ(128, 0, true); else LAUNCH_GHQ(128, 0, false); }
        else          { if (Out) LAUNCH_GHQ(128, 1, true); else LAUNCH_GHQ(128, 1, false); }
    } else {
        if (act == 0) { if (Out) LAUNCH_GHQ(256, 0, true); else LAUNCH_GHQ(256, 0, false); }
        else          { if (Out) LAUNCH_GHQ(256, 1, true); else LAUNCH_GHQ(256, 1, false); }
    }
#undef LAUNCH_GHQ
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_dequant(const RadArgs* a, RadStream stream)
{
    const RadTensor* Q = cdna_opt(a, 0);
    const RadTensor* S = cdna_opt(a, 1);
    const RadTensor* Y = cdna_opt(a, 2);
    if (!Q || !S || !Y) return CDNA_NO(RAD_E_INVAL);

    int in_dt = -1, s_dt = -1, y_dt = -1;
    if      (Q->dtype == RAD_I8)     in_dt = 0;
    else if (Q->dtype == RAD_F8E4M3) in_dt = 1;
    else return CDNA_NO(RAD_E_DTYPE);

    if      (S->dtype == RAD_BF16) s_dt = 0;
    else if (S->dtype == RAD_F16)  s_dt = 1;
    else if (S->dtype == RAD_F32)  s_dt = 2;
    else return CDNA_NO(RAD_E_DTYPE);

    if      (Y->dtype == RAD_BF16) y_dt = 0;
    else if (Y->dtype == RAD_F16)  y_dt = 1;
    else if (Y->dtype == RAD_F32)  y_dt = 2;
    else return CDNA_NO(RAD_E_DTYPE);

    const long long n = cdna_geti_or(a, "n", cdna_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, mq = 0;
    const long long y_ld = cdna_rows_pitch(Y, n, &M);
    const long long q_ld = cdna_rows_pitch(Q, n, &mq);
    if (y_ld < 0 || q_ld < 0 || M <= 0 || mq != M) return CDNA_NO(RAD_E_SHAPE);

    const long long s_numel = cdna_numel(S);
    if (s_numel < M) return CDNA_NO(RAD_E_SHAPE);
    const long long ngrp = (s_numel / M) > 0 ? (s_numel / M) : 1;
    long long group = cdna_geti_or(a, "group", 0);
    if (group <= 0) group = (n + ngrp - 1) / ngrp;
    long long ms = 0;
    const long long s_ld = (S->rank >= 2) ? cdna_rows_pitch(S, ngrp, &ms) : 1;
    if (s_ld < 0 || (S->rank >= 2 && ms != M)) return CDNA_NO(RAD_E_SHAPE);

    const long long tot = M * n;
    const dim3 grid((unsigned)((tot + kBlock - 1) / kBlock)), block(kBlock);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

#define LAUNCH_DQ(IV, SV, YV) \
    CDNA_KLAUNCH(CDNA_KNAME((dequant_act_kernel<IV, SV, YV>)), grid, block, s, \
                 cdna_p(Q), cdna_p(S), cdna_p(Y), M, n, group, ngrp, q_ld, s_ld, y_ld)
    if (in_dt == 0 && s_dt == 2) {
        if      (y_dt == 0) LAUNCH_DQ(0, 2, 0);
        else if (y_dt == 1) LAUNCH_DQ(0, 2, 1);
        else                LAUNCH_DQ(0, 2, 2);
    } else if (in_dt == 1 && s_dt == 2) {
        if      (y_dt == 0) LAUNCH_DQ(1, 2, 0);
        else if (y_dt == 1) LAUNCH_DQ(1, 2, 1);
        else                LAUNCH_DQ(1, 2, 2);
    } else {
        return CDNA_NO(RAD_E_DTYPE);
    }
#undef LAUNCH_DQ
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* =================================================== gdp_gate_norm_had_quant_i8g
 *
 * NemoChonk's GDP output tail (libref ref_gdp_gate_norm_had_quant_i8g): per head of HD columns
 * u = silu(z) * o in f32, y = rd_bf16(u * rsqrt(mean(u^2) + eps) * w), stored to `y` when bound;
 * then each 128 columns of y through fwht128 and int8 at amax / 127. One wave a (row, 128 columns),
 * two columns a lane as had_quant_act_i8g, so a head of HD columns is HD / 2 consecutive lanes and
 * its sum of squares a butterfly over xor masks below HD / 2. `y` may alias `o` (the fused
 * gdp_update's form): a wave reads its columns whole before it writes them. */
template <int HD>
__global__ void __launch_bounds__(kBlock)
gdp_gate_had_i8g_kernel(const uint16_t* __restrict__ z, const uint16_t* o, const float* __restrict__ w,
                        uint16_t* y, int8_t* __restrict__ q, float* __restrict__ s, int M, int ng,
                        long long z_ld, long long o_ld, long long y_ld, long long q_ld,
                        long long s_ld, float eps)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int g    = (int)blockIdx.y * kWaves + (int)threadIdx.x / kWave;
    const int row  = (int)blockIdx.x;
    if (row >= M || g >= ng) return;
    const int c = g * 128 + 2 * lane;
    const uint32_t zz = *(const uint32_t*)(z + (long long)row * z_ld + c);
    const uint32_t oo = *(const uint32_t*)(o + (long long)row * o_ld + c);
    const float z0 = bf16_to_f32((uint16_t)zz), z1 = bf16_to_f32((uint16_t)(zz >> 16));
    const float u0 = (z0 * (1.0f / (1.0f + expf(-z0)))) * bf16_to_f32((uint16_t)oo);
    const float u1 = (z1 * (1.0f / (1.0f + expf(-z1)))) * bf16_to_f32((uint16_t)(oo >> 16));
    float ss = u0 * u0 + u1 * u1;
    if constexpr (HD >= 128) ss += cdna_xor_lane<32>(ss);
    if constexpr (HD >= 64)  ss += cdna_xor_lane<16>(ss);
    ss += cdna_xor_lane<8>(ss);
    ss += cdna_xor_lane<4>(ss);
    ss += cdna_xor_lane<2>(ss);
    ss += cdna_xor_lane<1>(ss);
    const float rs = 1.0f / sqrtf(ss / (float)HD + eps);
    const uint16_t b0 = f32_to_bf16(u0 * rs * w[c]), b1 = f32_to_bf16(u1 * rs * w[c + 1]);
    if (y) *(uint32_t*)(y + (long long)row * y_ld + c) = (uint32_t)b0 | ((uint32_t)b1 << 16);
    float v0 = bf16_to_f32(b0), v1 = bf16_to_f32(b1);
    fwht128_wave64(v0, v1, lane);
    const float amax = wave_max(fmaxf(fabsf(v0), fabsf(v1)));
    const float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0) s[(long long)row * s_ld + g] = sc;
    const uint8_t q0 = (uint8_t)f32_to_i8_rne(v0 * inv), q1 = (uint8_t)f32_to_i8_rne(v1 * inv);
    *(uint16_t*)(q + (long long)row * q_ld + c) = (uint16_t)q0 | ((uint16_t)q1 << 8);
}

/* The launch, for the op below and for gdp_update's fused gate (cdna_gdp.hip). n columns a row,
 * head_dim 64 or 128, every pitch even and the pointers 4-byte aligned. */
extern "C" int cdna_gdp_gate_had_i8g_launch(const uint16_t* z, const uint16_t* o, const float* w,
                                            uint16_t* y, int8_t* q, float* s, long long M,
                                            long long n, long long hd, long long z_ld,
                                            long long o_ld, long long y_ld, long long q_ld,
                                            long long s_ld, float eps, hipStream_t st)
{
    if (M <= 0 || n <= 0 || n % 128 || (hd != 64 && hd != 128) || M > 0x7fffffff)
        return CDNA_NO(RAD_E_SHAPE);
    if ((z_ld | o_ld | (y ? y_ld : 0)) & 1 || q_ld & 1 || ((uintptr_t)z | (uintptr_t)o | (uintptr_t)y) & 3 ||
        (uintptr_t)q & 1)
        return CDNA_NO(RAD_E_STRIDE);
    const int ng = (int)(n / 128);
    const dim3 grid((unsigned)M, (unsigned)((ng + kWaves - 1) / kWaves)), block(kBlock);
    if (hd == 64)
        CDNA_KLAUNCH(CDNA_KNAME((gdp_gate_had_i8g_kernel<64>)), grid, block, st, z, o, w, y, q, s,
                     (int)M, ng, z_ld, o_ld, y_ld, q_ld, s_ld, eps);
    else
        CDNA_KLAUNCH(CDNA_KNAME((gdp_gate_had_i8g_kernel<128>)), grid, block, st, z, o, w, y, q, s,
                     (int)M, ng, z_ld, o_ld, y_ld, q_ld, s_ld, eps);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* z o w -> q scale [out_bf16]; group 128, f32 w. */
extern "C" int cdna_rad_gdp_gate_norm_had_quant_i8g(const RadArgs* a, RadStream stream)
{
    const RadTensor *Z = cdna_opt(a, 0), *O = cdna_opt(a, 1), *W = cdna_opt(a, 2),
                    *Q = cdna_opt(a, 3), *S = cdna_opt(a, 4), *Y = cdna_opt(a, 5);
    if (!Z || !O || !W || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (Y && !Y->data) Y = nullptr;
    if (Z->dtype != RAD_BF16 || O->dtype != RAD_BF16 || W->dtype != RAD_F32 || Q->dtype != RAD_I8 ||
        S->dtype != RAD_F32 || (Y && Y->dtype != RAD_BF16))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), hd = cdna_geti_or(a, "head_dim", 64);
    if (cdna_geti_or(a, "group", 128) != 128 || n <= 0 || n % 128) return CDNA_NO(RAD_E_SHAPE);
    const float eps = (float)cdna_getf_or(a, "eps", 1e-5);
    long long M = 0, mz = 0, mo = 0, ms = 0, my = 0;
    const long long q_ld = cdna_rows_pitch(Q, n, &M), z_ld = cdna_rows_pitch(Z, n, &mz),
                    o_ld = cdna_rows_pitch(O, n, &mo), s_ld = cdna_rows_pitch(S, n / 128, &ms);
    const long long y_ld = Y ? cdna_rows_pitch(Y, n, &my) : 0;
    if (q_ld < 0 || z_ld < 0 || o_ld < 0 || s_ld < 0 || y_ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || mz < M || mo < M || ms < M || (Y && my < M) || cdna_numel(W) < n || !cdna_contig(W))
        return CDNA_NO(RAD_E_SHAPE);
    return cdna_gdp_gate_had_i8g_launch((const uint16_t*)Z->data, (const uint16_t*)O->data,
                                        (const float*)W->data, Y ? (uint16_t*)Y->data : nullptr,
                                        (int8_t*)Q->data, (float*)S->data, M, n, hd, z_ld, o_ld,
                                        y_ld, q_ld, s_ld, eps, (hipStream_t)(uintptr_t)stream);
}

/* =================================================== relu2_clamped_quant_fp8
 *
 * relu2_clamped (libref ref_relu2_clamped: t = limit tanh(x / limit), rounded to bf16 under
 * `round`, max(t, 0) NaN-propagating, t^2 rounded to bf16) and then quant_act_fp8 over those bf16
 * values, quant_act_group_kernel's lanes and arithmetic; the bf16 values also to `out` when bound.
 * Rows at and past *active are left unwritten. */
__device__ __forceinline__ float relu2c_q(float v, float limit, float inv, int round)
{
    float t = limit * tanhf(inv != 0.0f ? v * inv : v / limit);
    if (round) t = bf16_to_f32(f32_to_bf16(t));
    if (!(t >= 0.0f) && !(t != t)) t = 0.0f;
    return bf16_to_f32(f32_to_bf16(t * t));
}

template <int GROUP, bool UE8M0>
__global__ void __launch_bounds__(kBlock)
relu2_quant_fp8_kernel(const uint16_t* __restrict__ x, uint8_t* __restrict__ q,
                       float* __restrict__ s, uint16_t* __restrict__ out, int M, int K, int ng,
                       long long x_ld, long long q_ld, long long s_ld, long long o_ld,
                       const int32_t* __restrict__ active, float limit, float linv, int round)
{
    constexpr int kSub   = GROUP >= kWaveCols ? GROUP / kWaveCols : 1;
    constexpr int kPer   = GROUP <  kWaveCols ? kWaveCols / GROUP : 1;
    constexpr int kLanes = GROUP <  kWaveCols ? GROUP / kColsPerLane : (int)kWave;
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int row  = (int)blockIdx.x;
    const int g0   = ((int)blockIdx.y * kWaves + wid) * kPer;
    if (row >= M || g0 >= ng) return;
    if (active && row >= *active) return;
    const uint16_t* xr = x + (long long)row * x_ld;
    uint8_t*        qr = q + (long long)row * q_ld;
    float vals[kSub][4];
    float amax = 0.0f;
#pragma unroll
    for (int sg = 0; sg < kSub; ++sg) {
        const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = (c0 + j < K) ? relu2c_q(bf16_to_f32(xr[c0 + j]), limit, linv, round) : 0.0f;
            vals[sg][j] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        if (out && c0 < K) {
            uint16_t* orow = out + (long long)row * o_ld + c0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (c0 + j < K) orow[j] = f32_to_bf16(vals[sg][j]);
        }
    }
    amax = cdna_xor_max<kLanes>(amax);
    const float sc  = (amax > 0.0f) ? (UE8M0 ? ue8m0_ceil(amax * (1.0f / 448.0f)) : amax * (1.0f / 448.0f))
                                    : 1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
    const int g = g0 + (kPer > 1 ? lane / kLanes : 0);
    if ((lane & (kLanes - 1)) == 0 && g < ng) s[(long long)row * s_ld + g] = sc;
#pragma unroll
    for (int sg = 0; sg < kSub; ++sg) {
        const int c0 = g0 * GROUP + sg * kWaveCols + lane * kColsPerLane;
        if (c0 < K) {
            const uint8_t b0 = f32_to_e4m3(vals[sg][0] * inv);
            const uint8_t b1 = (c0 + 1 < K) ? f32_to_e4m3(vals[sg][1] * inv) : 0;
            const uint8_t b2 = (c0 + 2 < K) ? f32_to_e4m3(vals[sg][2] * inv) : 0;
            const uint8_t b3 = (c0 + 3 < K) ? f32_to_e4m3(vals[sg][3] * inv) : 0;
            *(uint32_t*)(qr + c0) = (uint32_t)b0 | ((uint32_t)b1 << 8) |
                                    ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
    }
}

/* x -> q scale [out_bf16] [active_rows]: E4M3 codes, group 32 or 128. */
extern "C" int cdna_rad_relu2_clamped_quant_fp8(const RadArgs* a, RadStream stream)
{
    const RadTensor *X = cdna_opt(a, 0), *Q = cdna_opt(a, 1), *S = cdna_opt(a, 2),
                    *O = cdna_opt(a, 3), *AR = cdna_opt(a, 4);
    if (!X || !Q || !S) return CDNA_NO(RAD_E_INVAL);
    if (X->dtype != RAD_BF16 || Q->dtype != RAD_F8E4M3 || S->dtype != RAD_F32 ||
        (O && O->dtype != RAD_BF16) || (AR && AR->dtype != RAD_I32))
        return CDNA_NO(RAD_E_DTYPE);
    const long long K = cdna_geti_or(a, "n", 0), group = cdna_geti_or(a, "group", 0);
    const float limit = (float)cdna_getf_or(a, "limit", 0.0);
    const int round = cdna_geti_or(a, "round", 0) != 0;
    const bool ue8m0 = cdna_geti_or(a, "ue8m0", 0) != 0;
    if (K <= 0 || (K % 4) || (group != 32 && group != 128) || (K % group) || !(limit > 0.0f) ||
        !isfinite(limit))
        return CDNA_NO(RAD_E_SHAPE);
    const long long ng = K / group;
    long long M = 0, mq = 0, ms = 0, mo = 0;
    const long long x_ld = cdna_rows_pitch(X, K, &M), q_ld = cdna_rows_pitch(Q, K, &mq),
                    s_ld = cdna_rows_pitch(S, ng, &ms), o_ld = O ? cdna_rows_pitch(O, K, &mo) : 0;
    if (x_ld < 0 || q_ld < 0 || s_ld < 0 || o_ld < 0 || M <= 0 || mq < M || ms < M || (O && mo < M))
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(Q), 4) || (q_ld % 4) != 0) return CDNA_NO(RAD_E_ALIGN);
    /* 1 / limit when exact (a power of two), as relu2_clamped's kernel takes it */
    const uint32_t lb = __builtin_bit_cast(uint32_t, limit);
    const float linv = (lb & 0x7fffffu) == 0 ? 1.0f / limit : 0.0f;
    hipStream_t st = (hipStream_t)(uintptr_t)stream;
#define LAUNCH_R2(G, UE)                                                                           \
    do {                                                                                           \
        constexpr int kPer = (G) < kWaveCols ? kWaveCols / (G) : 1;                                \
        const int gpb = kWaves * kPer;                                                             \
        const dim3 grid((unsigned)M, (unsigned)((ng + gpb - 1) / gpb)), block(kBlock);             \
        CDNA_KLAUNCH(CDNA_KNAME((relu2_quant_fp8_kernel<G, UE>)), grid, block, st,                 \
                     (const uint16_t*)cdna_p(X), (uint8_t*)cdna_p(Q), (float*)cdna_p(S),           \
                     O ? (uint16_t*)cdna_p(O) : nullptr, (int)M, (int)K, (int)ng, x_ld, q_ld, s_ld, \
                     o_ld, AR ? (const int32_t*)cdna_p(AR) : nullptr, limit, linv, round);         \
    } while (0)
    if (group == 32) { if (ue8m0) LAUNCH_R2(32, true); else LAUNCH_R2(32, false); }
    else             { if (ue8m0) LAUNCH_R2(128, true); else LAUNCH_R2(128, false); }
#undef LAUNCH_R2
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
