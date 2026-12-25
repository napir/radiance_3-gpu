/* moe_gemm_w4a8i8's single-row-run decode form for the w4nl64a8i8h plane: a GEMV.
 *
 * At decode every expert's run is a row or a few (a row a token, T <= 4 top_k here), so the
 * (run tile, column group) WMMA form of r2d_moe_gemm_q.hip stages a 16-row tile for one live
 * row. Here a block is (128 output columns, first sorted row of an expert's run): eight waves,
 * a wave a 16-column tile walking K a 128-wide block at a time with the next block's codes and
 * scales in flight. Lane l holds K 4l..4l+3 of each of the tile's sixteen rows: its nibbles
 * become f16 levels by a byte permute of the w4nl table and dot the run's activation (staged in
 * LDS once a block) by v_dot2_f32_f16; the sixteen columns' sums close by halving across the
 * lanes, a 64-wide scale group's apart from the other's.
 *
 * Every level is a multiple of 1/8 and every code |a| <= 127, so a scale group's sum is exact in
 * f32 whatever the order. The WMMA form stages the operands at 2^-8 each (kMoeF16Fix); here the
 * product is taken at 1 and scaled by 2^-16, and folded as that form folds (raw * ws per group,
 * summed, times the activation's scale, added in K order). On a Flash-Next layer at one token
 * the two agree in all but one of 23 040 outputs, which differs by one bf16 ulp. */
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_fp8_wmma.h"
#include "r2d_wmma.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kWave = 32, kWaves = 8, kRows = 4, kMaxK = 4096;

struct Route {
    const int8_t* A;
    const float* As;
    const int32_t* sorted;
    const int32_t* off;
    uint16_t* Y;
    uint32_t T, N, n_expert, top_k, a_ld, as_ld, y_ld, a_group, a_sorted, parts, cshift, agsh;
};
/* One class of experts: entry e of the weight and scale tables (a pointer array where the
 * stride is 0, else a stacked plane), `w_ld` bytes a weight row, `s_ld` an E4M3 scale a row and
 * 64 of K. */
struct Cls {
    const void* const* w;
    const void* const* s;
    uint64_t w_s0, s_s0;
    uint32_t n, k, w_ld, s_ld;
};
/* The w4nl magnitudes as f16: high bytes in v[0..1], low bytes in v[2..3], a nibble's low three
 * bits the index and its bit 3 the sign. */
struct Lv { uint32_t v[4]; };

#if defined(__HIP_DEVICE_COMPILE__)
#define R2D_GADDR __attribute__((address_space(1)))
#else
#define R2D_GADDR
#endif
template <class T>
using r2d_gptr_t = const T R2D_GADDR*;

template <class T>
__device__ __forceinline__ r2d_gptr_t<T> uniform_gptr(const void* p) {
    const uint64_t u = (uint64_t)p;
    const uint64_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)u);
    const uint64_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(u >> 32));
    return (r2d_gptr_t<T>)(uintptr_t)(hi << 32 | lo);
}

__device__ __forceinline__ r2d_gptr_t<uint8_t> tab_at(const void* const* t, uint64_t s0, uint32_t i) {
    const uint32_t ui = (uint32_t)__builtin_amdgcn_readfirstlane((int)i);
    const void* p = s0 == 0 ? t[ui] : (const void*)((const uint8_t*)t + (size_t)ui * s0);
    return uniform_gptr<uint8_t>(p);
}
/* Field by field: indexing a Cls[4] by the expert's class would put all four in scratch. */
__device__ __forceinline__ Cls pick(const Cls& c0, const Cls& c1, const Cls& c2, const Cls& c3,
                                    uint32_t ex, uint32_t cshift) {
    const uint32_t cls = ex & ((1u << cshift) - 1u);
    Cls c;
    c.w    = cls == 0u ? c0.w    : cls == 1u ? c1.w    : cls == 2u ? c2.w    : c3.w;
    c.s    = cls == 0u ? c0.s    : cls == 1u ? c1.s    : cls == 2u ? c2.s    : c3.s;
    c.w_s0 = cls == 0u ? c0.w_s0 : cls == 1u ? c1.w_s0 : cls == 2u ? c2.w_s0 : c3.w_s0;
    c.s_s0 = cls == 0u ? c0.s_s0 : cls == 1u ? c1.s_s0 : cls == 2u ? c2.s_s0 : c3.s_s0;
    c.n    = cls == 0u ? c0.n    : cls == 1u ? c1.n    : cls == 2u ? c2.n    : c3.n;
    c.k    = cls == 0u ? c0.k    : cls == 1u ? c1.k    : cls == 2u ? c2.k    : c3.k;
    c.w_ld = cls == 0u ? c0.w_ld : cls == 1u ? c1.w_ld : cls == 2u ? c2.w_ld : c3.w_ld;
    c.s_ld = cls == 0u ? c0.s_ld : cls == 1u ? c1.s_ld : cls == 2u ? c2.s_ld : c3.s_ld;
    return c;
}
__device__ __forceinline__ uint32_t expert_of(const int32_t* off, uint32_t n_expert, uint32_t i) {
    uint32_t lo = 0, hi = n_expert;
    while (hi - lo > 1u) {
        const uint32_t mid = (lo + hi) / 2u;
        if ((uint32_t)off[mid] <= i) lo = mid; else hi = mid;
    }
    return lo;
}

/* 2-step wave-parallel binary search for n_expert <= 1024 (replaces 9 serial dependent loads). */
__device__ __forceinline__ uint32_t expert_of_wave(const int32_t* off, uint32_t n_expert,
                                                   uint32_t y, uint32_t lane) {
    if (n_expert <= 1024u) {
        const uint32_t stride = (n_expert + 31u) >> 5;
        const uint32_t idx1 = lane * stride;
        const bool p1 = (idx1 < n_expert) && ((uint32_t)off[idx1] <= y);
        const uint32_t m1 = (uint32_t)__ballot(p1);
        const uint32_t base = (31u - (uint32_t)__clz(m1)) * stride;
        const uint32_t idx2 = base + lane;
        const bool p2 = (lane < stride) && (idx2 < n_expert) && ((uint32_t)off[idx2] <= y);
        const uint32_t m2 = (uint32_t)__ballot(p2);
        return (uint32_t)__builtin_amdgcn_readfirstlane((int)(base + (31u - (uint32_t)__clz(m2))));
    }
    return (uint32_t)__builtin_amdgcn_readfirstlane((int)expert_of(off, n_expert, y));
}

/* The lane-xor exchange in registers: DPP within a row of 16, permlanex16 across the rows. */
template <uint32_t M>
__device__ __forceinline__ float xor_lane(float x) {
    const int i = __float_as_int(x);
    if constexpr (M == 16u)
        return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210u, 0xFEDCBA98u, false, false));
    else
        return __int_as_float(__builtin_amdgcn_update_dpp(i, i, 0x160 | (int)M, 0xF, 0xF, false));
}
/* Halve the lanes' N values by xor mask M: each lane keeps the half its bit M selects. */
template <uint32_t N, uint32_t M>
__device__ __forceinline__ void halve(float (&v)[16], uint32_t lane) {
    const bool hi = (lane & M) != 0u;
#pragma unroll
    for (uint32_t i = 0; i < N / 2u; ++i) {
        const float a = v[i], b = v[i + N / 2u];
        v[i] = (hi ? b : a) + xor_lane<M>(hi ? a : b);
    }
}

template <uint32_t M>
__device__ __forceinline__ int32_t xor_lane_i32(int32_t x) {
    if constexpr (M == 16u)
        return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false);
    else
        return __builtin_amdgcn_update_dpp(x, x, 0x160 | (int)M, 0xF, 0xF, false);
}
template <uint32_t N, uint32_t M>
__device__ __forceinline__ void halve_i32(int32_t (&v)[16], uint32_t lane) {
    const bool hi = (lane & M) != 0u;
#pragma unroll
    for (uint32_t i = 0; i < N / 2u; ++i) {
        const int32_t a = v[i], b = v[i + N / 2u];
        v[i] = (hi ? b : a) + xor_lane_i32<M>(hi ? a : b);
    }
}

typedef _Float16 h2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ int32_t sdot4_zero(int32_t a, int32_t b) {
#if defined(__HIP_DEVICE_COMPILE__)
    int32_t d;
    asm("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(d) : "v"(a), "v"(b));
    return d;
#else
    return r2d_sdot4(a, b, 0);
#endif
}

__device__ __forceinline__ float fdot2_zero(h2 a, h2 b) {
#if defined(__HIP_DEVICE_COMPILE__)
    float d;
    asm("v_dot2_f32_f16 %0, %1, %2, 0" : "=v"(d) : "v"(a), "v"(b));
    return d;
#else
    return __builtin_amdgcn_fdot2(a, b, 0.0f, false);
#endif
}

__device__ __forceinline__ void levels(uint32_t nib, const Lv& t, h2& l01, h2& l23) {
    const uint32_t m = nib & 0x07070707u;
    const uint32_t hb = __builtin_amdgcn_perm(t.v[1], t.v[0], m) | ((nib << 4) & 0x80808080u);
    const uint32_t lb = __builtin_amdgcn_perm(t.v[3], t.v[2], m);
    l01 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(hb, lb, 0x05010400u));
    l23 = __builtin_bit_cast(h2, __builtin_amdgcn_perm(hb, lb, 0x07030602u));
}

/* Shared GEMV prologue: locates the expert run, fast-skips narrow-class padding blocks,
 * stages the run's int8 activations and scales into LDS (when ROWS > 1), scalarizes srow[r],
 * and returns true if this wave is live. */
template <uint32_t ROWS, uint32_t WAVES>
__device__ __forceinline__ bool moe_gemv_prologue(
    const Route& R, const Cls& c0, const Cls& c1, const Cls& c2, const Cls& c3,
    int8_t* sa, float* ss, uint32_t& y, uint32_t& n0, uint32_t& ex, uint32_t& cnt,
    Cls& c, uint32_t& wn0, uint32_t& nsc, int32_t (&srow)[ROWS]) {
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid / kWave));
    y = blockIdx.y;
    n0 = blockIdx.x * (16u * WAVES) + wave * 16u;
    if (y < (uint32_t)R.off[0]) return false;
    const uint32_t live = (uint32_t)R.off[R.n_expert];
    if (y >= live) {
        if (y == live && n0 < R.N)
            for (uint32_t i = live + (lane >> 4); i < R.T; i += 2u) R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return false;
    }
    ex = expert_of_wave(R.off, R.n_expert, y, lane);
    const uint32_t r0 = (uint32_t)__builtin_amdgcn_readfirstlane(R.off[ex]);
    const uint32_t r1 = (uint32_t)__builtin_amdgcn_readfirstlane(R.off[ex + 1u]);
    if constexpr (ROWS > 1u) {
        if (((y - r0) & (ROWS - 1u)) != 0u) return false;
    }
    const uint32_t rem = r1 - y;
    cnt = rem < ROWS ? rem : ROWS;
    c = pick(c0, c1, c2, c3, ex, R.cshift);
    const uint32_t fy = R.N / R.parts, fc = c.n / R.parts;
    const uint32_t bn0 = blockIdx.x * (16u * WAVES);
    if (bn0 < R.N && (bn0 % fy) >= fc && (bn0 % fy) + 16u * WAVES <= fy) {
        if (n0 < R.N)
            for (uint32_t i = y + (lane >> 4); i < y + cnt; i += 2u)
                R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return false;
    }
#pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r) {
        if (r < cnt) {
            const int32_t f = __builtin_amdgcn_readfirstlane(R.sorted[y + r]);
            srow[r] = (f < 0) ? -1 : (R.a_sorted ? (int32_t)(y + r) : (int32_t)((uint32_t)f / R.top_k));
        } else {
            srow[r] = -1;
        }
    }
    const uint32_t K = c.k;
    nsc = (K + R.a_group - 1u) >> R.agsh >> 7;
    if constexpr (ROWS > 1u) {
        if (cnt > 1u) {
            for (uint32_t i = tid; i < cnt * (K / 16u); i += WAVES * kWave) {
                const uint32_t r = i / (K / 16u), o = i % (K / 16u);
                const int32_t sr = srow[r];
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (sr >= 0)
                    v = *(const uint4*)(R.A + (size_t)sr * R.a_ld + o * 16u);
                *(uint4*)(sa + r * K + o * 16u) = v;
            }
            for (uint32_t i = tid; i < cnt * nsc; i += WAVES * kWave) {
                const uint32_t r = i / nsc, j = i % nsc;
                const int32_t sr = srow[r];
                ss[i] = sr >= 0 ? R.As[(size_t)sr * R.as_ld + j] : 0.f;
            }
            __syncthreads();
        }
    }
    if (n0 >= R.N) return false;
    const uint32_t part = n0 / fy, j0 = n0 - part * fy;
    if (j0 >= fc) {
        for (uint32_t i = y + (lane >> 4); i < y + cnt; i += 2u) R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return false;
    }
    wn0 = part * fc + j0;
    return true;
}

__device__ __forceinline__ uint32_t w4_nt_u32(r2d_gptr_t<uint8_t> p) {
    return __builtin_nontemporal_load((r2d_gptr_t<uint32_t>)p);
}
__device__ __forceinline__ uint16_t w4_nt_u16(r2d_gptr_t<uint8_t> p) {
    return __builtin_nontemporal_load((r2d_gptr_t<uint16_t>)p);
}

__device__ __forceinline__ void w4nl_gemv_row1_exec(
    const Route& R, const Cls& c, uint32_t y, uint32_t n0, uint32_t ex, uint32_t wn0,
    int32_t sr0, const Lv& lv) {
    const uint32_t lane = threadIdx.x & (kWave - 1u), K = c.k;
    const uint32_t col = ((lane >> 3) & 1u) * 8u + ((lane >> 2) & 1u) * 4u + ((lane >> 1) & 1u) * 2u + (lane & 1u);
    if (sr0 < 0) {
        if (lane < 16u) R.Y[(size_t)y * R.y_ld + n0 + col] = 0;
        return;
    }
    r2d_gptr_t<uint8_t> w = tab_at(c.w, c.w_s0, ex >> R.cshift);
    r2d_gptr_t<uint8_t> s = tab_at(c.s, c.s_s0, ex >> R.cshift);
    const uint32_t w_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.w_ld);
    const uint32_t s_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.s_ld);
    r2d_gptr_t<uint8_t> wb = w + (size_t)wn0 * w_ld;
    r2d_gptr_t<uint8_t> sb = s + (size_t)wn0 * s_ld;
    const uint32_t voff = (lane >> 1) * 4u;
    const uint32_t nkb = K / 128u;
    auto fetch = [&](uint32_t kb, uint32_t (&d)[16]) {
        r2d_gptr_t<uint8_t> wk = wb + (size_t)kb * 64u;
        if (w_ld == 128u) {
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) d[q] = w4_nt_u32(wk + voff + q * 128u);
        } else if (w_ld == 64u) {
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) d[q] = w4_nt_u32(wk + voff + q * 64u);
        } else {
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) d[q] = w4_nt_u32(wk + (uint32_t)(voff + q * w_ld));
        }
    };
    const bool s_al2 = (((uintptr_t)sb & 1u) == 0u);
    auto scale_raw = [&](uint32_t kb) -> uint16_t {
        r2d_gptr_t<uint8_t> sp = sb + col * s_ld + 2u * kb;
        if (s_al2) return w4_nt_u16(sp);
        return (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
    };
    float acc = 0.f;
    uint32_t cur[16];
    fetch(0, cur);
    uint16_t sp_cur = scale_raw(0);
    int32_t av_cur = *(const int32_t*)(R.A + (size_t)sr0 * R.a_ld + 4u * lane);
    using w4_cf32 = __attribute__((address_space(4))) const float*;
    float as_cur = ((w4_cf32)(uintptr_t)(R.As + (size_t)sr0 * R.as_ld))[0];
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        uint32_t nxt[16];
        uint16_t sp_nxt = 0u;
        int32_t av_nxt = 0;
        float as_nxt = 0.f;
        if (kb + 1u < nkb) {
            fetch(kb + 1u, nxt);
            sp_nxt = scale_raw(kb + 1u);
            av_nxt = *(const int32_t*)(R.A + (size_t)sr0 * R.a_ld + (kb + 1u) * 128u + 4u * lane);
            as_nxt = ((w4_cf32)(uintptr_t)(R.As + (size_t)sr0 * R.as_ld + ((kb + 1u) >> R.agsh)))[0];
        }
        const float ws0 = r2d_fp8::e4m3(sp_cur & 0xFFu) * 8.0f;
        const float ws1 = r2d_fp8::e4m3(sp_cur >> 8) * 8.0f;
        const h2 a01 = { (_Float16)(float)((av_cur << 24) >> 24), (_Float16)(float)((av_cur << 16) >> 24) };
        const h2 a23 = { (_Float16)(float)((av_cur << 8) >> 24), (_Float16)(float)(av_cur >> 24) };
        float v[16];
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) {
            h2 l01, l23;
            levels((lane & 1u) ? (cur[q] >> 4) & 0x0F0F0F0Fu : cur[q] & 0x0F0F0F0Fu, lv, l01, l23);
            v[q] = __builtin_amdgcn_fdot2(l23, a23, fdot2_zero(l01, a01), false);
        }
        halve<16, 8>(v, lane); halve<8, 4>(v, lane); halve<4, 2>(v, lane); halve<2, 1>(v, lane);
        const float o = xor_lane<16>(v[0]);
        const float raw0 = ((lane & 16u) ? o : v[0]) * 0x1p-16f, raw1 = ((lane & 16u) ? v[0] : o) * 0x1p-16f;
        float t = raw0 * ws0;
        t += raw1 * ws1;
        acc += t * as_cur;
        if (kb + 1u < nkb) {
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) cur[q] = nxt[q];
            sp_cur = sp_nxt;
            av_cur = av_nxt;
            as_cur = as_nxt;
        }
    }
    if (lane >= 16u) return;
    R.Y[(size_t)y * R.y_ld + n0 + col] = r2d::f32_to_bf16(acc);
}

/* Block (x, y): columns 128x.., sorted row y, which serves only where it opens its expert's
 * run; the block at y == live zeroes the rows past the live ones. */
template <uint32_t ROWS>
__device__ __forceinline__ void w4nl_gemv_body(const Route& R, const Cls& c0, const Cls& c1,
                                               const Cls& c2, const Cls& c3, const Lv& lv) {
    uint32_t y, n0, ex, cnt, wn0, nsc;
    Cls c;
    int32_t srow[ROWS];
    if constexpr (ROWS == 1u) {
        if (!moe_gemv_prologue<1u, kWaves>(R, c0, c1, c2, c3, nullptr, nullptr, y, n0, ex, cnt, c, wn0, nsc, srow)) return;
        w4nl_gemv_row1_exec(R, c, y, n0, ex, wn0, srow[0], lv);
    } else {
        extern __shared__ __attribute__((aligned(16))) unsigned char smem_raw[];
        const uint32_t mk01 = c0.k > c1.k ? c0.k : c1.k;
        const uint32_t mk23 = c2.k > c3.k ? c2.k : c3.k;
        const uint32_t max_k = mk01 > mk23 ? mk01 : mk23;
        int8_t* sa = (int8_t*)smem_raw;
        float* ss = (float*)(smem_raw + (size_t)ROWS * max_k);
        if (!moe_gemv_prologue<ROWS, kWaves>(R, c0, c1, c2, c3, sa, ss, y, n0, ex, cnt, c, wn0, nsc, srow)) return;
        if (cnt == 1u) {
            w4nl_gemv_row1_exec(R, c, y, n0, ex, wn0, srow[0], lv);
            return;
        }
        const uint32_t lane = threadIdx.x & (kWave - 1u), K = c.k;
        /* After four halving steps lanes 0-15 hold the first scale group's sums and lane l, l ^ 16
         * one column's pair. */
        const uint32_t col = ((lane >> 3) & 1u) * 8u + ((lane >> 2) & 1u) * 4u + ((lane >> 1) & 1u) * 2u + (lane & 1u);
        r2d_gptr_t<uint8_t> w = tab_at(c.w, c.w_s0, ex >> R.cshift);
        r2d_gptr_t<uint8_t> s = tab_at(c.s, c.s_s0, ex >> R.cshift);
        const uint32_t w_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.w_ld);
        const uint32_t s_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.s_ld);
        r2d_gptr_t<uint8_t> wb = w + (size_t)wn0 * w_ld;
        r2d_gptr_t<uint8_t> sb = s + (size_t)wn0 * s_ld;
        const uint32_t voff = (lane >> 1) * 4u;
        const uint32_t nkb = K / 128u;
        auto fetch = [&](uint32_t kb, uint32_t (&d)[16]) {
            r2d_gptr_t<uint8_t> wk = wb + (size_t)kb * 64u;
            if (w_ld == 128u) {
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) d[q] = w4_nt_u32(wk + voff + q * 128u);
            } else {
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) d[q] = w4_nt_u32(wk + (uint32_t)(voff + q * w_ld));
            }
        };
        const bool s_al2 = (((uintptr_t)sb & 1u) == 0u);
        /* the scales' E4M3 times kW4G64Scale * kMoeF16Fix (2^-13 * 2^16), as the WMMA form folds */
        auto scale_raw = [&](uint32_t kb) -> uint16_t {
            r2d_gptr_t<uint8_t> sp = sb + col * s_ld + 2u * kb;
            if (s_al2) return w4_nt_u16(sp);
            return (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
        };
        float acc[ROWS];
#pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) acc[r] = 0.f;
        uint32_t cur[16];
        fetch(0, cur);
        uint16_t sp_cur = scale_raw(0);
        for (uint32_t kb = 0; kb < nkb; ++kb) {
            uint32_t nxt[16];
            uint16_t sp_nxt = 0u;
            if (kb + 1u < nkb) {
                fetch(kb + 1u, nxt);
                sp_nxt = scale_raw(kb + 1u);
            }
            const float ws0 = r2d_fp8::e4m3(sp_cur & 0xFFu) * 8.0f;
            const float ws1 = r2d_fp8::e4m3(sp_cur >> 8) * 8.0f;
            h2 l01[16], l23[16];
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q)
                levels((lane & 1u) ? (cur[q] >> 4) & 0x0F0F0F0Fu : cur[q] & 0x0F0F0F0Fu, lv, l01[q], l23[q]);
#pragma unroll
            for (uint32_t r = 0; r < ROWS; ++r) {
                if (srow[r] < 0) continue;
                const int32_t av = *(const int32_t*)(sa + r * K + kb * 128u + 4u * lane);
                const h2 a01 = { (_Float16)(float)((av << 24) >> 24), (_Float16)(float)((av << 16) >> 24) };
                const h2 a23 = { (_Float16)(float)((av << 8) >> 24), (_Float16)(float)(av >> 24) };
                float v[16];
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q)
                    v[q] = __builtin_amdgcn_fdot2(l23[q], a23, fdot2_zero(l01[q], a01), false);
                halve<16, 8>(v, lane); halve<8, 4>(v, lane); halve<4, 2>(v, lane); halve<2, 1>(v, lane);
                const float o = xor_lane<16>(v[0]);
                const float raw0 = ((lane & 16u) ? o : v[0]) * 0x1p-16f, raw1 = ((lane & 16u) ? v[0] : o) * 0x1p-16f;
                float t = raw0 * ws0;
                t += raw1 * ws1;
                acc[r] += t * ss[r * nsc + (kb >> R.agsh)];
            }
            if (kb + 1u < nkb) {
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) cur[q] = nxt[q];
                sp_cur = sp_nxt;
            }
        }
        if (lane >= 16u) return;
#pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r)
            if (r < cnt) R.Y[(size_t)(y + r) * R.y_ld + n0 + col] = r2d::f32_to_bf16(acc[r]);
    }
}

__device__ __forceinline__ void i8a8_gemv_row1_exec(
    const Route& R, const Cls& c, uint32_t y, uint32_t n0, uint32_t ex, uint32_t wn0,
    int32_t sr0) {
    const uint32_t lane = threadIdx.x & (kWave - 1u), K = c.k, col = lane & 15u;
    if (sr0 < 0) {
        if (lane < 16u) R.Y[(size_t)y * R.y_ld + n0 + col] = 0;
        return;
    }
    r2d_gptr_t<uint8_t> w = tab_at(c.w, c.w_s0, ex >> R.cshift);
    r2d_gptr_t<uint16_t> s = (r2d_gptr_t<uint16_t>)tab_at(c.s, c.s_s0, ex >> R.cshift);
    const uint32_t w_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.w_ld);
    const uint32_t s_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.s_ld);
    r2d_gptr_t<uint8_t> wb = w + (size_t)wn0 * w_ld;
    r2d_gptr_t<uint16_t> sb = s + (size_t)(wn0 + col) * s_ld;
    const uint32_t voff = lane * 4u;
    const uint32_t nkb = K / 128u;
    auto fetch = [&](uint32_t kb, uint32_t (&d)[16]) {
        r2d_gptr_t<uint8_t> wk = wb + (size_t)kb * 128u;
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) d[q] = *(r2d_gptr_t<uint32_t>)(wk + (uint32_t)(voff + q * w_ld));
    };
    float acc = 0.f;
    uint32_t cur[16];
    fetch(0, cur);
    uint16_t ws_cur = sb[0];
    int32_t av_cur = *(const int32_t*)(R.A + (size_t)sr0 * R.a_ld + 4u * lane);
    float as_cur = R.As[(size_t)sr0 * R.as_ld];
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        uint32_t nxt[16];
        uint16_t ws_nxt = 0u;
        int32_t av_nxt = 0;
        float as_nxt = 0.f;
        if (kb + 1u < nkb) {
            fetch(kb + 1u, nxt);
            ws_nxt = sb[kb + 1u];
            av_nxt = *(const int32_t*)(R.A + (size_t)sr0 * R.a_ld + (kb + 1u) * 128u + 4u * lane);
            as_nxt = R.As[(size_t)sr0 * R.as_ld + ((kb + 1u) >> R.agsh)];
        }
        int32_t v[16];
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) v[q] = sdot4_zero((int)cur[q], av_cur);
        halve_i32<16, 8>(v, lane); halve_i32<8, 4>(v, lane); halve_i32<4, 2>(v, lane); halve_i32<2, 1>(v, lane);
        const int32_t sum = v[0] + xor_lane_i32<16>(v[0]);
        acc += (float)sum * r2d_fp8::bscale(ws_cur) * as_cur;
        if (kb + 1u < nkb) {
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) cur[q] = nxt[q];
            ws_cur = ws_nxt;
            av_cur = av_nxt;
            as_cur = as_nxt;
        }
    }
    if (lane >= 16u) return;
    R.Y[(size_t)y * R.y_ld + n0 + col] = r2d::f32_to_bf16(acc);
}

/* Native v_dot4_i32_i8 GEMV for i8a8 / i8a8h: 32 lanes x 4 bytes = 128-wide K block per pass. */
template <uint32_t ROWS, uint32_t WAVES>
__device__ __forceinline__ void i8a8_gemv_body(const Route& R, const Cls& c0, const Cls& c1,
                                               const Cls& c2, const Cls& c3) {
    uint32_t y, n0, ex, cnt, wn0, nsc;
    Cls c;
    int32_t srow[ROWS];
    if constexpr (ROWS == 1u) {
        if (!moe_gemv_prologue<1u, WAVES>(R, c0, c1, c2, c3, nullptr, nullptr, y, n0, ex, cnt, c, wn0, nsc, srow)) return;
        i8a8_gemv_row1_exec(R, c, y, n0, ex, wn0, srow[0]);
    } else {
        __shared__ __attribute__((aligned(16))) int8_t sa[ROWS * kMaxK];
        __shared__ float ss[ROWS * (kMaxK / 128)];
        if (!moe_gemv_prologue<ROWS, WAVES>(R, c0, c1, c2, c3, sa, ss, y, n0, ex, cnt, c, wn0, nsc, srow)) return;
        if (cnt == 1u) {
            i8a8_gemv_row1_exec(R, c, y, n0, ex, wn0, srow[0]);
            return;
        }
        const uint32_t lane = threadIdx.x & (kWave - 1u), K = c.k, col = lane & 15u;
        r2d_gptr_t<uint8_t> w = tab_at(c.w, c.w_s0, ex >> R.cshift);
        r2d_gptr_t<uint16_t> s = (r2d_gptr_t<uint16_t>)tab_at(c.s, c.s_s0, ex >> R.cshift);
        const uint32_t w_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.w_ld);
        const uint32_t s_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.s_ld);
        r2d_gptr_t<uint8_t> wb = w + (size_t)wn0 * w_ld;
        r2d_gptr_t<uint16_t> sb = s + (size_t)(wn0 + col) * s_ld;
        const uint32_t voff = lane * 4u;
        const uint32_t nkb = K / 128u;
        auto fetch = [&](uint32_t kb, uint32_t (&d)[16]) {
            r2d_gptr_t<uint8_t> wk = wb + (size_t)kb * 128u;
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) d[q] = *(r2d_gptr_t<uint32_t>)(wk + (uint32_t)(voff + q * w_ld));
        };
        float acc[ROWS];
#pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) acc[r] = 0.f;
        uint32_t cur[16];
        fetch(0, cur);
        float ws = r2d_fp8::bscale(sb[0]);
        for (uint32_t kb = 0; kb < nkb; ++kb) {
            uint32_t nxt[16];
            float wn = 0.f;
            if (kb + 1u < nkb) {
                fetch(kb + 1u, nxt);
                wn = r2d_fp8::bscale(sb[kb + 1u]);
            }
#pragma unroll
            for (uint32_t r = 0; r < ROWS; ++r) {
                if (srow[r] < 0) continue;
                const int32_t av = *(const int32_t*)(sa + r * K + kb * 128u + 4u * lane);
                int32_t v[16];
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) v[q] = sdot4_zero((int)cur[q], av);
                halve_i32<16, 8>(v, lane); halve_i32<8, 4>(v, lane); halve_i32<4, 2>(v, lane); halve_i32<2, 1>(v, lane);
                const int32_t sum = v[0] + xor_lane_i32<16>(v[0]);
                acc[r] += (float)sum * ws * ss[r * nsc + (kb >> R.agsh)];
            }
            if (kb + 1u < nkb) {
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q) cur[q] = nxt[q];
                ws = wn;
            }
        }
        if (lane >= 16u) return;
#pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r)
            if (r < cnt) R.Y[(size_t)(y + r) * R.y_ld + n0 + col] = r2d::f32_to_bf16(acc[r]);
    }
}

using w4_v4u32 = uint32_t __attribute__((ext_vector_type(4)));
__device__ __forceinline__ w4_v4u32 w4_nt_u4(r2d_gptr_t<uint8_t> p) {
    return __builtin_nontemporal_load((const w4_v4u32 R2D_GADDR*)p);
}
__device__ __forceinline__ uint8_t w4_nt_u8(r2d_gptr_t<uint8_t> p) {
    return __builtin_nontemporal_load(p);
}

/* 2-lanes-per-row w4nl GEMV for K <= 512 (covers 100% of Qwen3.8-Flash-Next trunk & MTP down):
 * lane = (row << 1) | half, where half 0 holds K[0..63] (scale group 0) and half 1 holds
 * K[64..127] (scale group 1). Each lane issues only 2 global_load_dwordx4 slc weight loads and
 * 1 global_load_ubyte slc scale load per 128-K block; activations are pre-converted to f16 in
 * dynamic LDS once per block so the compute loop has zero v_cvt and coalesced ds_read_b128. */
template <uint32_t ROWS, uint32_t WAVES>
__device__ __forceinline__ void w4nl_gemv_2lpr_body(
    const Route& R, const Cls& c0, const Cls& c1, const Cls& c2, const Cls& c3, const Lv& lv) {
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1u);
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid / kWave));
    const uint32_t y = blockIdx.y;
    const uint32_t n0 = blockIdx.x * (16u * WAVES) + wave * 16u;
    if (y < (uint32_t)R.off[0]) return;
    const uint32_t live = (uint32_t)R.off[R.n_expert];
    if (y >= live) {
        if (y == live && n0 < R.N)
            for (uint32_t i = live + (lane >> 4); i < R.T; i += 2u)
                R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return;
    }
    const uint32_t ex = expert_of_wave(R.off, R.n_expert, y, lane);
    const uint32_t r0 = (uint32_t)__builtin_amdgcn_readfirstlane(R.off[ex]);
    const uint32_t r1 = (uint32_t)__builtin_amdgcn_readfirstlane(R.off[ex + 1u]);
    if constexpr (ROWS > 1u) {
        if (((y - r0) & (ROWS - 1u)) != 0u) return;
    }
    const uint32_t rem = r1 - y;
    const uint32_t cnt = rem < ROWS ? rem : ROWS;
    const Cls c = pick(c0, c1, c2, c3, ex, R.cshift);
    const uint32_t fy = R.N / R.parts, fc = c.n / R.parts;
    const uint32_t bn0 = blockIdx.x * (16u * WAVES);
    if (bn0 < R.N && (bn0 % fy) >= fc && (bn0 % fy) + 16u * WAVES <= fy) {
        if (n0 < R.N)
            for (uint32_t i = y + (lane >> 4); i < y + cnt; i += 2u)
                R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return;
    }
    int32_t srow[ROWS];
    bool any_live = false;
#pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r) {
        if (r < cnt) {
            const int32_t f = __builtin_amdgcn_readfirstlane(R.sorted[y + r]);
            srow[r] = (f < 0) ? -1 : (R.a_sorted ? (int32_t)(y + r) : (int32_t)((uint32_t)f / R.top_k));
            any_live = any_live || (srow[r] >= 0);
        } else {
            srow[r] = -1;
        }
    }
    if (!any_live) {
        if (n0 < R.N)
            for (uint32_t i = y + (lane >> 4); i < y + cnt; i += 2u)
                R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return;
    }
    const uint32_t K = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.k);
    const uint32_t nsc = (K + R.a_group - 1u) >> R.agsh >> 7;
    const uint32_t mk01 = c0.k > c1.k ? c0.k : c1.k;
    const uint32_t mk23 = c2.k > c3.k ? c2.k : c3.k;
    const uint32_t max_k = mk01 > mk23 ? mk01 : mk23;
    extern __shared__ __attribute__((aligned(16))) unsigned char smem_raw[];
    _Float16* sa_f16 = (_Float16*)smem_raw;
    float* ss = (float*)(smem_raw + (size_t)ROWS * max_k * sizeof(_Float16));
    const uint32_t k_q4 = K / 4u;
    for (uint32_t i = tid; i < cnt * k_q4; i += WAVES * kWave) {
        const uint32_t r = i / k_q4, o = i % k_q4;
        const int32_t sr = srow[r];
        uint2 out2 = make_uint2(0u, 0u);
        if (sr >= 0) {
            const int32_t av = *(const int32_t*)(R.A + (size_t)sr * R.a_ld + o * 4u);
            const h2 a01 = { (_Float16)(float)((av << 24) >> 24), (_Float16)(float)((av << 16) >> 24) };
            const h2 a23 = { (_Float16)(float)((av << 8) >> 24), (_Float16)(float)(av >> 24) };
            out2.x = __builtin_bit_cast(uint32_t, a01);
            out2.y = __builtin_bit_cast(uint32_t, a23);
        }
        *(uint2*)(sa_f16 + r * K + o * 4u) = out2;
    }
    for (uint32_t i = tid; i < cnt * nsc; i += WAVES * kWave) {
        const uint32_t r = i / nsc, j = i % nsc;
        const int32_t sr = srow[r];
        ss[i] = sr >= 0 ? R.As[(size_t)sr * R.as_ld + j] : 0.f;
    }
    __syncthreads();
    if (n0 >= R.N) return;
    const uint32_t part = n0 / fy, j0 = n0 - part * fy;
    if (j0 >= fc) {
        for (uint32_t i = y + (lane >> 4); i < y + cnt; i += 2u)
            R.Y[(size_t)i * R.y_ld + n0 + (lane & 15u)] = 0;
        return;
    }
    const uint32_t wn0 = part * fc + j0;
    const uint32_t row = lane >> 1;
    const uint32_t half = lane & 1u;
    r2d_gptr_t<uint8_t> w = tab_at(c.w, c.w_s0, ex >> R.cshift);
    r2d_gptr_t<uint8_t> s = tab_at(c.s, c.s_s0, ex >> R.cshift);
    const uint32_t w_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.w_ld);
    const uint32_t s_ld = (uint32_t)__builtin_amdgcn_readfirstlane((int)c.s_ld);
    r2d_gptr_t<uint8_t> wb = w + (size_t)wn0 * w_ld;
    r2d_gptr_t<uint8_t> sb = s + (size_t)wn0 * s_ld;
    r2d_gptr_t<uint8_t> row_w = wb + (size_t)row * w_ld + (size_t)half * 32u;
    r2d_gptr_t<uint8_t> row_s = sb + (size_t)row * s_ld + (size_t)half;
    const bool w_al16 = (((uintptr_t)wb & 15u) == 0u);
    const uint32_t nkb = K / 128u;
    auto load_kb = [&](uint32_t kb, w4_v4u32& w0, w4_v4u32& w1, uint8_t& sc) {
        r2d_gptr_t<uint8_t> p = row_w + (size_t)kb * 64u;
        if (w_al16) {
            w0 = w4_nt_u4(p);
            w1 = w4_nt_u4(p + 16u);
        } else {
            w0 = { w4_nt_u32(p),       w4_nt_u32(p + 4u),  w4_nt_u32(p + 8u),  w4_nt_u32(p + 12u) };
            w1 = { w4_nt_u32(p + 16u), w4_nt_u32(p + 20u), w4_nt_u32(p + 24u), w4_nt_u32(p + 28u) };
        }
        sc = w4_nt_u8(row_s + (size_t)kb * 2u);
    };
    auto dot_r1 = [&](const w4_v4u32& w0, const w4_v4u32& w1, uint8_t sc, uint32_t kb, float& acc0) {
        const float ws = r2d_fp8::e4m3(sc) * 8.0f;
        const uint32_t warr[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
        float sum = 0.f;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t wd = warr[j];
            h2 l01, l23, h01, h23;
            levels(wd & 0x0F0F0F0Fu, lv, l01, l23);
            levels((wd >> 4) & 0x0F0F0F0Fu, lv, h01, h23);
            const uint4 av = *(const uint4*)(sa_f16 + kb * 128u + half * 64u + j * 8u);
            sum = __builtin_amdgcn_fdot2(l01, __builtin_bit_cast(h2, av.x), sum, false);
            sum = __builtin_amdgcn_fdot2(l23, __builtin_bit_cast(h2, av.y), sum, false);
            sum = __builtin_amdgcn_fdot2(h01, __builtin_bit_cast(h2, av.z), sum, false);
            sum = __builtin_amdgcn_fdot2(h23, __builtin_bit_cast(h2, av.w), sum, false);
        }
        const float p_mine = (sum * 0x1p-16f) * ws;
        const float p_other = xor_lane<1>(p_mine);
        if (half == 0u) acc0 += (p_mine + p_other) * ss[kb >> R.agsh];
    };
    if (ROWS == 1u || cnt == 1u) {
        if (srow[0] < 0) {
            if (half == 0u) R.Y[(size_t)y * R.y_ld + n0 + row] = 0;
            return;
        }
        float acc0 = 0.f;
        if (nkb == 1u) {
            w4_v4u32 cw0, cw1; uint8_t cs;
            load_kb(0u, cw0, cw1, cs);
            dot_r1(cw0, cw1, cs, 0u, acc0);
        } else if (nkb == 2u) {
            w4_v4u32 w0a, w1a, w0b, w1b; uint8_t csa, csb;
            load_kb(0u, w0a, w1a, csa);
            load_kb(1u, w0b, w1b, csb);
            dot_r1(w0a, w1a, csa, 0u, acc0);
            dot_r1(w0b, w1b, csb, 1u, acc0);
        } else {
            w4_v4u32 cw0, cw1; uint8_t cs;
            load_kb(0u, cw0, cw1, cs);
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                w4_v4u32 nw0, nw1; uint8_t ns = 0u;
                if (kb + 1u < nkb) load_kb(kb + 1u, nw0, nw1, ns);
                dot_r1(cw0, cw1, cs, kb, acc0);
                if (kb + 1u < nkb) { cw0 = nw0; cw1 = nw1; cs = ns; }
            }
        }
        if (half == 0u) R.Y[(size_t)y * R.y_ld + n0 + row] = r2d::f32_to_bf16(acc0);
        return;
    }
    float acc[ROWS];
#pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r) acc[r] = 0.f;
    auto dot_multi = [&](const w4_v4u32& w0, const w4_v4u32& w1, uint8_t sc, uint32_t kb) {
        const float ws = r2d_fp8::e4m3(sc) * 8.0f;
        const uint32_t warr[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
        float sum[ROWS];
#pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) sum[r] = 0.f;
#pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t wd = warr[j];
            h2 l01, l23, h01, h23;
            levels(wd & 0x0F0F0F0Fu, lv, l01, l23);
            levels((wd >> 4) & 0x0F0F0F0Fu, lv, h01, h23);
            const uint32_t koff = kb * 128u + half * 64u + j * 8u;
#pragma unroll
            for (uint32_t r = 0; r < ROWS; ++r) {
                if (srow[r] < 0) continue;
                const uint4 av = *(const uint4*)(sa_f16 + r * K + koff);
                float sr = sum[r];
                sr = __builtin_amdgcn_fdot2(l01, __builtin_bit_cast(h2, av.x), sr, false);
                sr = __builtin_amdgcn_fdot2(l23, __builtin_bit_cast(h2, av.y), sr, false);
                sr = __builtin_amdgcn_fdot2(h01, __builtin_bit_cast(h2, av.z), sr, false);
                sr = __builtin_amdgcn_fdot2(h23, __builtin_bit_cast(h2, av.w), sr, false);
                sum[r] = sr;
            }
        }
#pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            if (srow[r] < 0) continue;
            const float p_mine = (sum[r] * 0x1p-16f) * ws;
            const float p_other = xor_lane<1>(p_mine);
            if (half == 0u) acc[r] += (p_mine + p_other) * ss[r * nsc + (kb >> R.agsh)];
        }
    };
    if (nkb == 1u) {
        w4_v4u32 cw0, cw1; uint8_t cs;
        load_kb(0u, cw0, cw1, cs);
        dot_multi(cw0, cw1, cs, 0u);
    } else if (nkb == 2u) {
        w4_v4u32 w0a, w1a, w0b, w1b; uint8_t csa, csb;
        load_kb(0u, w0a, w1a, csa);
        load_kb(1u, w0b, w1b, csb);
        dot_multi(w0a, w1a, csa, 0u);
        dot_multi(w0b, w1b, csb, 1u);
    } else {
        w4_v4u32 cw0, cw1; uint8_t cs;
        load_kb(0u, cw0, cw1, cs);
        for (uint32_t kb = 0u; kb < nkb; ++kb) {
            w4_v4u32 nw0, nw1; uint8_t ns = 0u;
            if (kb + 1u < nkb) load_kb(kb + 1u, nw0, nw1, ns);
            dot_multi(cw0, cw1, cs, kb);
            if (kb + 1u < nkb) { cw0 = nw0; cw1 = nw1; cs = ns; }
        }
    }
    if (half != 0u) return;
#pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r)
        if (r < cnt) R.Y[(size_t)(y + r) * R.y_ld + n0 + row] = r2d::f32_to_bf16(acc[r]);
}

template <uint32_t ROWS, uint32_t WAVES, class CH>
__global__ __launch_bounds__(WAVES * kWave)
void moe_w4nl_gemv_2lpr_kernel(
    Route R, Cls c0, Cls c1, Cls c2, Cls c3, Lv lv) {
    if (CH::on) r2d_chain_wait();
    w4nl_gemv_2lpr_body<ROWS, WAVES>(R, c0, c1, c2, c3, lv);
    if (CH::on) r2d_chain_done();
}

template <uint32_t ROWS, class CH>
__global__ __launch_bounds__(kWaves * kWave) void moe_w4nl_gemv_kernel(
    Route R, Cls c0, Cls c1, Cls c2, Cls c3, Lv lv) {
    if (CH::on) r2d_chain_wait();
    w4nl_gemv_body<ROWS>(R, c0, c1, c2, c3, lv);
    if (CH::on) r2d_chain_done();
}

template <uint32_t ROWS, uint32_t WAVES, class CH>
__global__ __launch_bounds__(WAVES * kWave) void moe_i8a8_gemv_kernel(
    Route R, Cls c0, Cls c1, Cls c2, Cls c3) {
    if (CH::on) r2d_chain_wait();
    i8a8_gemv_body<ROWS, WAVES>(R, c0, c1, c2, c3);
    if (CH::on) r2d_chain_done();
}

/* A weight-table operand: rank 3 [entries, rows, cols]; `bits` the element width. */
int tab_of(const RadTensor* t, uint32_t dtype, int bits, long long cnt, long long rows, long long cols,
           const void* const** tp, uint64_t* s0, long long* ld) {
    if (!t || t->rank != 3) return RAD_E_UNSUPPORTED;
    if (cnt > 0 && !t->data) return RAD_E_UNSUPPORTED;
    if (t->dtype != dtype) return RAD_E_UNSUPPORTED;
    if (t->shape[0] < cnt || t->shape[1] < rows || t->shape[2] < cols) return RAD_E_UNSUPPORTED;
    if (t->stride[2] != 1) return RAD_E_UNSUPPORTED;
    *tp = (const void* const*)t->data;
    *s0 = (uint64_t)((t->stride[0] * (int64_t)bits) / 8);
    *ld = t->stride[1];
    return RAD_OK;
}

/* The f16 magnitudes of the w4nl table (r2d_args.h's kW4nlTable, its second half the first
 * negated), each a multiple of 1/8 so that the sums stay exact. */
bool lv_of(Lv* out) {
    Lv t{};
    for (int i = 0; i < 8; ++i) {
        const float m = kW4nlTable[i];
        if (kW4nlTable[i + 8] != -m || !(m > 0.0f) || m * 8.0f != (float)(int)(m * 8.0f)) return false;
        const _Float16 h = (_Float16)m;
        if ((float)h != m) return false;
        const uint16_t b = __builtin_bit_cast(uint16_t, h);
        t.v[i / 4] |= (uint32_t)(b >> 8) << (8 * (i % 4));
        t.v[2 + i / 4] |= (uint32_t)(b & 0xFFu) << (8 * (i % 4));
    }
    *out = t;
    return true;
}

}  // namespace

/* Shared host setup for the GEMV decode forms (w4nl64a8i8h and i8a8/i8a8h, 2 or 4 classes). */
static int moe_gemv_setup(const RadArgs* a, int ncls, bool is_i8, Route* R, Cls (&cl)[4]) {
    if (ncls != 2 && ncls != 4) return RAD_E_UNSUPPORTED;
    const RadTensor *A = r2d_opt(a, 0), *As = r2d_opt(a, 1), *sorted = r2d_opt(a, 4),
                    *off = r2d_opt(a, 5), *Y = r2d_opt(a, ncls == 4 ? 12 : 8);
    const RadTensor* Wc[4]  = { r2d_opt(a, 2), r2d_opt(a, 6),
                                ncls == 4 ? r2d_opt(a, 8) : nullptr,
                                ncls == 4 ? r2d_opt(a, 10) : nullptr };
    const RadTensor* Wsc[4] = { r2d_opt(a, 3), r2d_opt(a, 7),
                                ncls == 4 ? r2d_opt(a, 9) : nullptr,
                                ncls == 4 ? r2d_opt(a, 11) : nullptr };
    if (!A || !As || !sorted || !off || !Y) return RAD_E_UNSUPPORTED;
    for (int q = 0; q < ncls; ++q)
        if (!Wc[q] || !Wsc[q]) return RAD_E_UNSUPPORTED;
    static const char* const kNk[4][2] = { { "N", "K" }, { "N_1", "K_1" }, { "N_2", "K_2" }, { "N_3", "K_3" } };
    long long Nc[4]{}, Kc[4]{};
    Nc[0] = r2d_geti_or(a, "N", 0);
    Kc[0] = r2d_geti_or(a, "K", 0);
    for (int q = 1; q < ncls; ++q) {
        Nc[q] = r2d_geti_or(a, ncls == 4 ? kNk[q][0] : "N_odd", Nc[0]);
        Kc[q] = r2d_geti_or(a, ncls == 4 ? kNk[q][1] : "K_odd", Kc[0]);
    }
    const long long parts = r2d_geti_or(a, "parts", 1);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0), top_k = r2d_geti_or(a, "top_k", 0);
    const long long a_group = r2d_geti_or(a, "a_group", 128);
    if (parts <= 0 || r2d_geti_or(a, "group", 128) != 128) return RAD_E_UNSUPPORTED;
    if (n_expert <= 0 || top_k <= 0 || (a_group != 128 && a_group != 256)) return RAD_E_UNSUPPORTED;
    long long N = 0, K = 0;
    for (int q = 0; q < ncls; ++q) {
        if (Nc[q] <= 0 || Kc[q] <= 0 || Nc[q] % (16 * parts) || Kc[q] % 128 || Kc[q] % a_group)
            return RAD_E_UNSUPPORTED;
        N = Nc[q] > N ? Nc[q] : N;
        K = Kc[q] > K ? Kc[q] : K;
    }
    if (N % parts || K > (long long)kMaxK) return RAD_E_UNSUPPORTED;
    if (A->dtype != (uint32_t)RAD_I8 || As->dtype != (uint32_t)RAD_F32 || Y->dtype != (uint32_t)RAD_BF16 ||
        sorted->dtype != (uint32_t)RAD_I32 || off->dtype != (uint32_t)RAD_I32)
        return RAD_E_UNSUPPORTED;
    long long T = 0, M = 0, Ms = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &T);
    const long long a_ld = r2d_rows_pitch(A, K, &M);
    const long long as_ld = r2d_rows_pitch(As, K / a_group, &Ms);
    if (y_ld < 0 || T <= 0 || a_ld < 0 || a_ld % 16 || M <= 0 || as_ld < 0 || Ms < M) return RAD_E_UNSUPPORTED;
    /* every expert's run is processed in chunks of kRows rows; allow up to 2*T <= 3*n_expert */
    if (2 * T > 3 * n_expert && T > (long long)kRows * top_k) return RAD_E_UNSUPPORTED;
    if (r2d_numel(sorted) < T || r2d_numel(off) < n_expert + 1) return RAD_E_UNSUPPORTED;
    const char* ord = r2d_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return RAD_E_UNSUPPORTED;
    if (M < (a_sorted ? T : (T + top_k - 1) / top_k) || !r2d_aligned(A->data, 16)) return RAD_E_UNSUPPORTED;
    for (int q = 0; q < ncls; ++q) {
        const long long cnt = (n_expert + ncls - 1 - q) / ncls;
        long long wld = 0, sld = 0;
        if (is_i8) {
            if (tab_of(Wc[q], (uint32_t)RAD_I8, 8, cnt, Nc[q], Kc[q], &cl[q].w, &cl[q].w_s0, &wld) != RAD_OK ||
                tab_of(Wsc[q], (uint32_t)RAD_BF16, 16, cnt, Nc[q], Kc[q] / 128, &cl[q].s, &cl[q].s_s0, &sld) != RAD_OK ||
                wld % 4)
                return RAD_E_UNSUPPORTED;
            cl[q].w_ld = (uint32_t)wld;
            cl[q].s_ld = (uint32_t)sld;
        } else {
            if (tab_of(Wc[q], (uint32_t)R2D_DT_MOEW4, 4, cnt, Nc[q], Kc[q], &cl[q].w, &cl[q].w_s0, &wld) != RAD_OK ||
                tab_of(Wsc[q], (uint32_t)RAD_F8E4M3, 8, cnt, Nc[q], Kc[q] / 64, &cl[q].s, &cl[q].s_s0, &sld) != RAD_OK ||
                wld % 2)
                return RAD_E_UNSUPPORTED;
            cl[q].w_ld = (uint32_t)(wld / 2);
            cl[q].s_ld = (uint32_t)(Kc[q] / 64);
        }
        cl[q].n = (uint32_t)Nc[q];
        cl[q].k = (uint32_t)Kc[q];
    }
    R->A = (const int8_t*)A->data;
    R->As = (const float*)As->data;
    R->sorted = (const int32_t*)sorted->data;
    R->off = (const int32_t*)off->data;
    R->Y = (uint16_t*)Y->data;
    R->T = (uint32_t)T;
    R->N = (uint32_t)N;
    R->n_expert = (uint32_t)n_expert;
    R->top_k = (uint32_t)top_k;
    R->a_ld = (uint32_t)a_ld;
    R->as_ld = (uint32_t)as_ld;
    R->y_ld = (uint32_t)y_ld;
    R->a_group = (uint32_t)a_group;
    R->a_sorted = a_sorted ? 1u : 0u;
    R->parts = (uint32_t)parts;
    R->cshift = (ncls == 4) ? 2u : 1u;
    R->agsh = (a_group == 256) ? 1u : 0u;
    return RAD_OK;
}

int r2d_moe_w4nl_gemv(const RadArgs* a, RadStream stream, bool chain, int ncls) {
    const char* wdt = r2d_gets(a, "dtype");
    if (!wdt || std::strcmp(wdt, "w4nl64a8i8h")) return RAD_E_UNSUPPORTED;
    Lv lv;
    if (!lv_of(&lv)) return RAD_E_UNSUPPORTED;
    Route R{};
    Cls cl[4]{};
    const int s = moe_gemv_setup(a, ncls, false, &R, cl);
    if (s != RAD_OK) return s;
    const dim3 grid((unsigned)((R.N + 16 * kWaves - 1) / (16 * kWaves)), (unsigned)R.T), block(kWaves * kWave);
    const uint32_t mk01 = cl[0].k > cl[1].k ? cl[0].k : cl[1].k;
    const uint32_t mk23 = cl[2].k > cl[3].k ? cl[2].k : cl[3].k;
    const uint32_t max_k = mk01 > mk23 ? mk01 : mk23;
    /* 2-lanes-per-row uint4 NT + LDS f16 staging (S2B/S2C): covers 100% of trunk & MTP down
     * (max_k <= 512) and MTP gate_up (T <= 12*top_k, K=2560 -> 5.2 KiB LDS).
     * ROWS=1 for T <= 5*top_k or (N <= 1024 && T <= 12*top_k) (WAVES=4 when N <= 1024 so
     * MTP gate_up launches 80 blocks across 72 CUs), ROWS=2 for 5*top_k < T <= 12*top_k && N > 1024,
     * keeping ROWS=4 above 12*top_k. */
    bool use_2lpr = (R.T <= 12u * R.top_k && max_k <= 4096u) || (max_k <= 512u);
    for (int q = 0; q < ncls && use_2lpr; ++q)
        use_2lpr = ((cl[q].w_ld & 15u) == 0u) && ((cl[q].w_s0 & 15u) == 0u);
    if (use_2lpr) {
        const size_t smem_row2 = (size_t)max_k * sizeof(_Float16) + (size_t)(max_k / 128u) * sizeof(float);
        int rc = RAD_OK;
        if (R.T <= 5u * R.top_k || (R.N <= 1024u && R.T <= 12u * R.top_k)) {
            if (R.N <= 1024u) {
                const dim3 g4((unsigned)((R.N + 63u) / 64u), (unsigned)R.T), b4(4u * kWave);
                rc = chain ? R2D_EMIT(stream, (moe_w4nl_gemv_2lpr_kernel<1u, 4u, r4dchain>), g4, b4, smem_row2, R, cl[0], cl[1], cl[2], cl[3], lv)
                           : R2D_EMIT(stream, (moe_w4nl_gemv_2lpr_kernel<1u, 4u, R2dUnchained>), g4, b4, smem_row2, R, cl[0], cl[1], cl[2], cl[3], lv);
            } else {
                rc = chain ? R2D_EMIT(stream, (moe_w4nl_gemv_2lpr_kernel<1u, kWaves, r4dchain>), grid, block, smem_row2, R, cl[0], cl[1], cl[2], cl[3], lv)
                           : R2D_EMIT(stream, (moe_w4nl_gemv_2lpr_kernel<1u, kWaves, R2dUnchained>), grid, block, smem_row2, R, cl[0], cl[1], cl[2], cl[3], lv);
            }
        } else if (R.T <= 12u * R.top_k) {
            rc = chain ? R2D_EMIT(stream, (moe_w4nl_gemv_2lpr_kernel<2u, kWaves, r4dchain>), grid, block, 2u * smem_row2, R, cl[0], cl[1], cl[2], cl[3], lv)
                       : R2D_EMIT(stream, (moe_w4nl_gemv_2lpr_kernel<2u, kWaves, R2dUnchained>), grid, block, 2u * smem_row2, R, cl[0], cl[1], cl[2], cl[3], lv);
        } else {
            rc = chain ? R2D_EMIT(stream, (moe_w4nl_gemv_2lpr_kernel<kRows, kWaves, r4dchain>), grid, block, kRows * smem_row2, R, cl[0], cl[1], cl[2], cl[3], lv)
                       : R2D_EMIT(stream, (moe_w4nl_gemv_2lpr_kernel<kRows, kWaves, R2dUnchained>), grid, block, kRows * smem_row2, R, cl[0], cl[1], cl[2], cl[3], lv);
        }
        if (rc != RAD_OK) return rc;
        return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
    }
    const size_t smem_row = (size_t)max_k + (size_t)(max_k / 128u) * sizeof(float);
    const int rc = (R.T <= R.top_k)
        ? (chain ? R2D_EMIT(stream, (moe_w4nl_gemv_kernel<1u, r4dchain>), grid, block, 0, R, cl[0], cl[1], cl[2], cl[3], lv)
                 : R2D_EMIT(stream, (moe_w4nl_gemv_kernel<1u, R2dUnchained>), grid, block, 0, R, cl[0], cl[1], cl[2], cl[3], lv))
        : (R.T <= 8u * R.top_k)
        ? (chain ? R2D_EMIT(stream, (moe_w4nl_gemv_kernel<2u, r4dchain>), grid, block, 2u * smem_row, R, cl[0], cl[1], cl[2], cl[3], lv)
                 : R2D_EMIT(stream, (moe_w4nl_gemv_kernel<2u, R2dUnchained>), grid, block, 2u * smem_row, R, cl[0], cl[1], cl[2], cl[3], lv))
        : (chain ? R2D_EMIT(stream, (moe_w4nl_gemv_kernel<kRows, r4dchain>), grid, block, kRows * smem_row, R, cl[0], cl[1], cl[2], cl[3], lv)
                 : R2D_EMIT(stream, (moe_w4nl_gemv_kernel<kRows, R2dUnchained>), grid, block, kRows * smem_row, R, cl[0], cl[1], cl[2], cl[3], lv));
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

int r2d_moe_i8a8_gemv(const RadArgs* a, RadStream stream, bool chain, int ncls) {
    const char* wdt = r2d_gets(a, "dtype");
    if (!wdt || (std::strcmp(wdt, "i8a8") && std::strcmp(wdt, "i8a8h"))) return RAD_E_UNSUPPORTED;
    Route R{};
    Cls cl[4]{};
    const int s = moe_gemv_setup(a, ncls, true, &R, cl);
    if (s != RAD_OK) return s;
    const dim3 grid((unsigned)((R.N + 16u * kWaves - 1u) / (16u * kWaves)), (unsigned)R.T), block(kWaves * kWave);
    const int rc = (R.T <= R.top_k)
        ? (chain ? R2D_EMIT(stream, (moe_i8a8_gemv_kernel<1u, kWaves, r4dchain>), grid, block, 0, R, cl[0], cl[1], cl[2], cl[3])
                 : R2D_EMIT(stream, (moe_i8a8_gemv_kernel<1u, kWaves, R2dUnchained>), grid, block, 0, R, cl[0], cl[1], cl[2], cl[3]))
        : (R.T <= 8u * R.top_k)
        ? (chain ? R2D_EMIT(stream, (moe_i8a8_gemv_kernel<2u, kWaves, r4dchain>), grid, block, 0, R, cl[0], cl[1], cl[2], cl[3])
                 : R2D_EMIT(stream, (moe_i8a8_gemv_kernel<2u, kWaves, R2dUnchained>), grid, block, 0, R, cl[0], cl[1], cl[2], cl[3]))
        : (chain ? R2D_EMIT(stream, (moe_i8a8_gemv_kernel<kRows, kWaves, r4dchain>), grid, block, 0, R, cl[0], cl[1], cl[2], cl[3])
                 : R2D_EMIT(stream, (moe_i8a8_gemv_kernel<kRows, kWaves, R2dUnchained>), grid, block, 0, R, cl[0], cl[1], cl[2], cl[3]));
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
