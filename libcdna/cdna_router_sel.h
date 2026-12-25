/* cdna_router_sel.h -- the Wave64 sigmoid selection (router_sigmoid_topk), shared by
 * cdna_router_sig.hip and the fused selection + sort in cdna_hc_moe.hip. */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

namespace cdna_rsel {

constexpr int kOwn = 8;   /* 512 experts / 64 lanes */

__device__ __forceinline__ uint32_t rank_u32(float rank)
{
    if (rank != rank) return 0u;
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* b = max(b, b of the lane DPP control CTRL names), lanes without a source taking 0 (the max's
 * identity: every live key is nonzero). */
template <int CTRL>
__device__ __forceinline__ unsigned long long dmax64(unsigned long long b)
{
    const uint32_t lo = (uint32_t)__builtin_amdgcn_update_dpp(0, (int)(uint32_t)b, CTRL, 0xf, 0xf, false);
    const uint32_t hi = (uint32_t)__builtin_amdgcn_update_dpp(0, (int)(uint32_t)(b >> 32), CTRL, 0xf, 0xf, false);
    const unsigned long long o = ((unsigned long long)hi << 32) | lo;
    return b > o ? b : o;
}

/* The wave's maximum, all VALU: row_shr 1, 2, 4, 8 leave each row's maximum in its lane 15,
 * row_bcast 15 and 31 carry it up to lane 63, which readlane hands to every lane. */
__device__ __forceinline__ unsigned long long wave_max64(unsigned long long b)
{
    b = dmax64<0x111>(b);
    b = dmax64<0x112>(b);
    b = dmax64<0x114>(b);
    b = dmax64<0x118>(b);
    b = dmax64<0x142>(b);
    b = dmax64<0x143>(b);
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readlane((int)(uint32_t)b, 63);
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readlane((int)(uint32_t)(b >> 32), 63);
    return ((unsigned long long)hi << 32) | lo;
}

/* One row r, the calling wave; bias may be null (zero correction). */
__device__ __forceinline__ void sig_select_row(const float* __restrict__ logits,
                                               const float* __restrict__ bias, int* __restrict__ ids,
                                               float* __restrict__ weights, long long lp,
                                               long long bp, long long ip, long long wp, int r,
                                               int ne, int k, int norm, float factor, int lane)
{
    float p[kOwn];
    unsigned long long key[kOwn];
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
        const int e = lane + 64 * i, s = e < ne ? e : 0;
        p[i] = 1.0f / (1.0f + expf(-logits[(long long)r * lp + s]));
        const uint32_t rk = e < ne ? rank_u32(p[i] + (bias ? bias[(long long)s * bp] : 0.0f)) : 0u;
        key[i] = rk ? (((unsigned long long)rk << 32) | (uint32_t)~e) : 0ull;
    }
    int mine_e = 0;
    for (int j = 0; j < k; ++j) {
        unsigned long long b = 0ull;
#pragma unroll
        for (int i = 0; i < kOwn; ++i) b = key[i] > b ? key[i] : b;
        b = wave_max64(b);
        const int e = b ? (int)~(uint32_t)b : 0;
        if (b && (e & 63) == lane) {
#pragma unroll
            for (int i = 0; i < kOwn; ++i)
                if (i == (e >> 6)) key[i] = 0ull;
        }
        if (lane == j) mine_e = e;
    }
    float chosen = 0.0f;
#pragma unroll
    for (int i = 0; i < kOwn; ++i) {
        const float v = __shfl(p[i], mine_e & 63, 64);
        if ((mine_e >> 6) == i) chosen = v;
    }
    float total = 0.0f;
    for (int j = 0; j < k; ++j)
        total += __uint_as_float((uint32_t)__builtin_amdgcn_readlane((int)__float_as_uint(chosen), j));
    const float mult = norm ? factor / (total + 1e-20f) : factor;
    if (lane < k) {
        ids[(long long)r * ip + lane] = mine_e;
        weights[(long long)r * wp + lane] = chosen * mult;
    }
}

}  // namespace cdna_rsel
