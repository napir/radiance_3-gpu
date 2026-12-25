/* r2d_moe_ggml.hip -- `moe_gemm_ggml` on RDNA2 (gfx103x): grouped expert GEMM over llama.cpp's
 * native GGUF block formats (DeepSeek-V4.1-Flash routed experts: iq1_s, iq2_xxs, iq3_xxs, iq4_nl,
 * q5_K, q6_K, q8_0, plus the f32 logical form for rad-kbench fixtures).
 *
 *   y[i, :] = a[row(i), :] @ w[e(i)]^T   for every row i of the expert-sorted order,
 *   e(i) the expert whose offset range holds i, row(i) per `a_order`,
 *
 * y bf16 in sorted order; rows below off[0] are left untouched (EP/cohort split), rows at or past
 * off[n_expert] and dropped slots (sorted_tok < 0) are zeroed, sharing r2d_moe.h's `moe_tile_of`
 * and `moe_wtab_at` with every other RDNA2 MoE kernel.
 *
 * ================================================================== geometry
 *
 * One block serves one segment of up to MT rows of one expert's run against kSlots = 32 output
 * columns (eight waves of four weight rows; kKL = 8 lanes per output column). Segment tiles ride
 * on gridDim.x (31-bit) and output column tiles on gridDim.y (checked <= 65535).
 *
 * Every outer step processes 256 K elements:
 *   - All 256 threads cooperatively stage the MT rows of 256 bf16 activations into LDS.
 *   - For 256-value super-block types (iq1_s, iq2_xxs, iq3_xxs, q5_K, q6_K), lane kl (0..7)
 *     decodes unit u = kl (32 values) of the super-block, dotting each 8-value group against
 *     sA[m][goff(kl, G) + 0..7] across all MT rows of the segment.
 *   - For 32-value block types (q8_0, iq4_nl, f32), lane kl decodes block b0 + kl (if < K / 32),
 *     dotting its 32 values against sA[m][kl * 32 + 0..31].
 *   - I-quant lookup grids (IQ1_S 16 KiB, IQ2_XXS 2 KiB, IQ3_XXS 1 KiB, IQ4_NL 64 B) are staged
 *     once per block in LDS; max total LDS is 24 KiB (IQ1_S at MT = 16).
 *   - After the K loop, each 8-lane group sums its partials via wave32 XOR butterfly and lane 0
 *     writes f32_to_bf16(acc[m]).
 *
 * Arithmetic matches libref/ref_ggml.cpp: exact IEEE f16->f32 block scales, exact llama.cpp
 * dequantisation formulas (libquant/lq_ggml_dequant.cpp), f32 products and sums (-ffp-contract=off
 * via rad_hipify), rounded once to bf16 at store. Only the 8-lane K reduction order differs from
 * libref's serial sum.
 */
#include "r2d_args.h"
#include "r2d_codecs.h"
#include "r2d_common.h"
#include "r2d_ggml_tables.h"
#include "r2d_moe.h"
#include "r2d_plugin.h"

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

using r2d_moe::moe_tile_of;
using r2d_moe::moe_wtab_at;

constexpr int kKL         = 8;
constexpr int kSegThreads = 8 * kWave;
constexpr int kRowWave    = kWave / kKL;
constexpr int kSlots      = (kSegThreads / kWave) * kRowWave;  /* 32 output columns */
constexpr int kStepK      = 256;

enum : int {
    GG_Q8_0 = 0,
    GG_Q5_K,
    GG_Q6_K,
    GG_IQ4_NL,
    GG_IQ2_XXS,
    GG_IQ1_S,
    GG_IQ3_XXS,
    GG_F32,
};

__device__ __forceinline__ uint32_t gg_u16(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) uint16_t*)p;
}
__device__ __forceinline__ uint32_t gg_d32a2(const uint8_t* p) {
    return gg_u16(p) | (gg_u16(p + 2) << 16);
}
__device__ __forceinline__ uint32_t gg_d32(const uint8_t* p) {
    return *(const __attribute__((address_space(1))) uint32_t*)p;
}
__device__ __forceinline__ uint32_t gg_byte(uint32_t w, int i) { return (w >> (8 * i)) & 0xffu; }
__device__ __forceinline__ int gg_sbyte(uint32_t w, int i) { return (int)(int8_t)(w >> (8 * i)); }

/* Exact IEEE fp16 -> fp32 (matches lq::ggml::f16_to_f32 for normals, subnormals, inf, NaN). */
__device__ __forceinline__ float gg_h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    const float sub = __uint_as_float(__float_as_uint((float)m * 0x1p-24f) | s);
    const uint32_t nb =
        e == 0x1fu ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    return e == 0u ? sub : __uint_as_float(nb);
}

template <int N, int I = 0, class F>
__device__ __forceinline__ void gg_for(F&& f) {
    if constexpr (I < N) {
        f(std::integral_constant<int, I>{});
        gg_for<N, I + 1>(f);
    }
}

/* ================================================================== block decoders */

template <int T>
struct Gg;

template <>
struct Gg<GG_Q8_0> {
    static constexpr int QK = 32, BB = 34, UPB = 1, NR = 9, TB = 0;
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16(b);
#pragma unroll
        for (int i = 0; i < 8; ++i) r[1 + i] = gg_d32a2(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = (float)gg_sbyte(r[1 + 2 * G + t / 4], t % 4) * d;
    }
};

template <>
struct Gg<GG_Q5_K> {
    static constexpr int QK = 256, BB = 176, UPB = 8, NR = 10, TB = 0;
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int jp = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32(b);
        r[1] = gg_d32(b + 4);
        r[2] = gg_d32(b + 8);
        r[3] = gg_d32(b + 12);
        r[4] = gg_d32(b + 16 + l0);
        r[5] = gg_d32(b + 20 + l0);
        r[6] = gg_d32(b + 48 + 64 * jp + l0);
        r[7] = gg_d32(b + 52 + 64 * jp + l0);
        r[8] = gg_d32(b + 80 + 64 * jp + l0);
        r[9] = gg_d32(b + 84 + 64 * jp + l0);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 64 * (g >> 1) + 32 * (g & 1) + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const float d = gg_h2f(r[0] & 0xffffu), dmin = gg_h2f(r[0] >> 16);
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
        const int hs = 4 * jp + G;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[6 + 2 * JL + t / 4], t % 4);
            const uint32_t q = HI ? (qlb >> 4) : (qlb & 0xFu);
            const uint32_t hb = (gg_byte(r[4 + t / 4], t % 4) >> hs) & 1u;
            w[t] = d1 * (float)(int)(q + (hb << 4)) - m1;
        }
    }
};

template <>
struct Gg<GG_Q6_K> {
    static constexpr int QK = 256, BB = 210, UPB = 8, NR = 9, TB = 0;
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int h = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2(b + 64 * h + l0);
        r[1] = gg_d32a2(b + 64 * h + l0 + 4);
        r[2] = gg_d32a2(b + 64 * h + 32 + l0);
        r[3] = gg_d32a2(b + 64 * h + 36 + l0);
        r[4] = gg_d32a2(b + 128 + 32 * h + l0);
        r[5] = gg_d32a2(b + 132 + 32 * h + l0);
        r[6] = gg_d32a2(b + 192 + 8 * h);
        r[7] = gg_d32a2(b + 196 + 8 * h);
        r[8] = gg_u16(b + 208);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 32 * g + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        const int is = (u & 3) >> 1;
        const int sc = gg_sbyte(G < 2 ? r[6] : r[7], 2 * (G & 1) + is);
        const float ds = gg_h2f(r[8]) * (float)sc;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[(G & 1) * 2 + t / 4], t % 4);
            const uint32_t nib = G >= 2 ? (qlb >> 4) : (qlb & 0xFu);
            const uint32_t hb = (gg_byte(r[4 + t / 4], t % 4) >> (2 * G)) & 3u;
            w[t] = ds * (float)((int)(nib | (hb << 4)) - 32);
        }
    }
};

template <>
struct Gg<GG_IQ4_NL> {
    static constexpr int QK = 32, BB = 18, UPB = 1, NR = 5, TB = 64;
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16(b);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[1 + i] = gg_d32a2(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const float* kv = (const float*)tab;
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[1 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = d * kv[G >= 2 ? (by >> 4) : (by & 0xFu)];
        }
    }
};

template <>
struct Gg<GG_IQ2_XXS> {
    static constexpr int QK = 256, BB = 66, UPB = 8, NR = 3, TB = 2048;
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16(b);
        r[1] = gg_d32a2(b + 2 + 8 * u);
        r[2] = gg_d32a2(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float db = gg_h2f(r[0]) * (0.5f + (float)(r[2] >> 28)) * 0.25f;
        const uint32_t gi = gg_byte(r[1], G);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
        const uint32_t sx = (r[2] >> (7 * G)) & 127u;
        const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

template <>
struct Gg<GG_IQ3_XXS> {
    static constexpr int QK = 256, BB = 98, UPB = 8, NR = 4, TB = 1024;
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16(b);
        r[1] = gg_d32a2(b + 2 + 8 * u);
        r[2] = gg_d32a2(b + 6 + 8 * u);
        r[3] = gg_d32a2(b + 66 + 4 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t aux = r[3];
        const float db = gg_h2f(r[0]) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t cw = r[1 + (G >> 1)];
        const uint32_t gi0 = gg_byte(cw, 2 * (G & 1));
        const uint32_t gi1 = gg_byte(cw, 2 * (G & 1) + 1);
        const uint32_t g0 = grid[gi0], g1 = grid[gi1];
        const uint32_t sx = (aux >> (7 * G)) & 127u;
        const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? g0 : g1, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

template <>
struct Gg<GG_IQ1_S> {
    static constexpr int QK = 256, BB = 50, UPB = 8, NR = 3, TB = 16384;
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16(b);
        r[1] = gg_d32a2(b + 2 + 4 * u);
        r[2] = gg_u16(b + 34 + 2 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t qh = r[2];
        const float dl = gg_h2f(r[0]) * (float)(int)(2 * ((qh >> 12) & 7u) + 1);
        const float c = (qh & 0x8000u) ? -1.125f : -0.875f;
        const uint32_t gi = gg_byte(r[1], G) | (((qh >> (3 * G)) & 7u) << 8);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = dl * ((float)gg_byte(t < 4 ? lo : hi, t % 4) + c);
    }
};

template <>
struct Gg<GG_F32> {
    static constexpr int QK = 32, BB = 128, UPB = 1, NR = 32, TB = 0;
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] = gg_d32(b + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = __uint_as_float(r[8 * G + t]);
    }
};

template <int TT>
__device__ __forceinline__ void gg_load_table(uint32_t* dst, int tid) {
    if constexpr (TT == GG_IQ4_NL) {
        if (tid < 16) dst[tid] = __float_as_uint(r2d_ggml_tab::kGgIq4nlValues[tid]);
    } else if constexpr (TT == GG_IQ2_XXS) {
        const uint32_t* src = (const uint32_t*)r2d_ggml_tab::kGgIq2xxsGrid;
        for (int i = tid; i < 512; i += kSegThreads) dst[i] = src[i];
    } else if constexpr (TT == GG_IQ3_XXS) {
        const uint32_t* src = r2d_ggml_tab::kGgIq3xxsGrid;
        for (int i = tid; i < 256; i += kSegThreads) dst[i] = src[i];
    } else if constexpr (TT == GG_IQ1_S) {
        const uint32_t* src = (const uint32_t*)r2d_ggml_tab::kGgIq1sGridP1;
        for (int i = tid; i < 4096; i += kSegThreads) dst[i] = src[i];
    }
}

/* ================================================================== grouped expert kernel */

template <int TT, int MT>
__global__ __launch_bounds__(kSegThreads) void moe_ggml_seg_kernel(
    const uint16_t* __restrict__ A, const void* const* __restrict__ tab, size_t w_s0,
    size_t row_bytes, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ Y, uint32_t T, int N, int K, uint32_t n_expert, uint32_t top_k,
    int a_sorted, int tok_lim, int a_ld, int y_ld) {
    using G = Gg<TT>;
    constexpr int kTabDwords = G::TB > 0 ? (G::TB / 4) : 1;

    uint32_t e = 0, r0 = 0, re = 0;
    if (!moe_tile_of((uint32_t)blockIdx.x, off, n_expert, T, (uint32_t)MT, &e, &r0, &re)) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int kl   = lane & (kKL - 1);
    const int slot = wave * kRowWave + lane / kKL;
    const int n    = (int)blockIdx.y * kSlots + slot;

    if (e == UINT32_MAX) {
        if (kl == 0 && n < N) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int i = (int)r0 + m;
                if (i < (int)re) Y[(size_t)i * y_ld + n] = 0u;
            }
        }
        return;
    }

    __shared__ uint32_t sTab[kTabDwords];
    __shared__ __align__(16) uint16_t sA[MT][kStepK];

    if constexpr (G::TB > 0) gg_load_table<TT>(sTab, tid);

    const uint8_t* __restrict__ Wp = (const uint8_t*)moe_wtab_at(tab, w_s0, e);
    const bool col_live = (n < N);
    const uint8_t* __restrict__ w_row = col_live ? (Wp + (size_t)n * row_bytes) : Wp;

    int32_t s_tok[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        int32_t t = -1;
        const int i = (int)r0 + m;
        if (i < (int)re) {
            const int32_t f = sorted[i];
            if (f >= 0) {
                const int tok = a_sorted ? i : (int)(f / (int32_t)top_k);
                if (tok < tok_lim) t = tok;
            }
        }
        s_tok[m] = t;
    }

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int nblk = K / G::QK;
    for (int k0 = 0; k0 < K; k0 += kStepK) {
        /* Stage MT x 256 bf16 activation elements into LDS (one element per thread per row). */
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int k = k0 + tid;
            const int32_t t = s_tok[m];
            sA[m][tid] = (t >= 0 && k < K) ? A[(size_t)t * a_ld + k] : (uint16_t)0u;
        }
        __syncthreads();

        if (col_live) {
            uint32_t raw[G::NR];
            if constexpr (G::UPB == 8) {
                const uint8_t* blk = w_row + (size_t)(k0 / G::QK) * G::BB;
                G::load(blk, kl, raw);
                gg_for<4>([&](auto Gidx) {
                    constexpr int gi = decltype(Gidx)::value;
                    float w[8];
                    G::template dec<gi>(raw, kl, sTab, w);
                    const int off_k = G::goff(kl, gi);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            const float av = bf16_to_f32(sA[m][off_k + t]);
                            acc[m] = acc[m] + av * w[t];
                        }
                    }
                });
            } else {
                const int bidx = (k0 / G::QK) + kl;
                if (bidx < nblk) {
                    const uint8_t* blk = w_row + (size_t)bidx * G::BB;
                    G::load(blk, 0, raw);
                    gg_for<4>([&](auto Gidx) {
                        constexpr int gi = decltype(Gidx)::value;
                        float w[8];
                        G::template dec<gi>(raw, 0, sTab, w);
                        const int off_k = kl * 32 + 8 * gi;
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
#pragma unroll
                            for (int t = 0; t < 8; ++t) {
                                const float av = bf16_to_f32(sA[m][off_k + t]);
                                acc[m] = acc[m] + av * w[t];
                            }
                        }
                    });
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v = acc[m];
        v = v + r2d_xor_lane_f<1>(v);
        v = v + r2d_xor_lane_f<2>(v);
        v = v + r2d_xor_lane_f<4>(v);
        acc[m] = v;
    }

    if (kl == 0 && n < N) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int i = (int)r0 + m;
            if (i >= (int)re) continue;
            Y[(size_t)i * y_ld + n] = f32_to_bf16(s_tok[m] >= 0 ? acc[m] : 0.0f);
        }
    }
}

struct GgInfo {
    int id;
    int qk;
    int bb;
};

static bool gg_parse_type(const char* s, GgInfo* out) {
    if (!s) return false;
    if (!std::strcmp(s, "q8_0"))    { *out = { GG_Q8_0,    32,  34 }; return true; }
    if (!std::strcmp(s, "q5_K"))    { *out = { GG_Q5_K,   256, 176 }; return true; }
    if (!std::strcmp(s, "q6_K"))    { *out = { GG_Q6_K,   256, 210 }; return true; }
    if (!std::strcmp(s, "iq4_nl"))  { *out = { GG_IQ4_NL,  32,  18 }; return true; }
    if (!std::strcmp(s, "iq2_xxs")) { *out = { GG_IQ2_XXS, 256, 66 }; return true; }
    if (!std::strcmp(s, "iq1_s"))   { *out = { GG_IQ1_S,  256,  50 }; return true; }
    if (!std::strcmp(s, "iq3_xxs")) { *out = { GG_IQ3_XXS, 256, 98 }; return true; }
    return false;
}

template <int TT>
static int launch_ggml_mt(int mt, dim3 grid, dim3 block, hipStream_t st,
                          const uint16_t* A, const void* const* tab, size_t w_s0, size_t rb,
                          const int32_t* ST, const int32_t* OF, uint16_t* Y, uint32_t T, int N,
                          int K, uint32_t ne, uint32_t top_k, int a_sorted, int tok_lim, int a_ld,
                          int y_ld) {
#define R2D_GG_GO(MTV)                                                                            \
    moe_ggml_seg_kernel<TT, MTV><<<grid, block, 0, st>>>(A, tab, w_s0, rb, ST, OF, Y, T, N, K,    \
                                                         ne, top_k, a_sorted, tok_lim, a_ld, y_ld)
    if (mt <= 1)      R2D_GG_GO(1);
    else if (mt <= 4) R2D_GG_GO(4);
    else              R2D_GG_GO(16);
#undef R2D_GG_GO
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

}  /* namespace */

/* moe_gemm_ggml schema: [a, w, sorted_tok, expert_offset, y]. */
extern "C" int r2d_rad_moe_gemm_ggml(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "bf16") != 0) return R2D_NO(RAD_E_DTYPE);

    GgInfo gi{};
    if (!gg_parse_type(r2d_gets(a, "type"), &gi)) return R2D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* A  = r2d_opt(a, 0);
    const RadTensor* W  = r2d_opt(a, 1);
    const RadTensor* ST = r2d_opt(a, 2);
    const RadTensor* OF = r2d_opt(a, 3);
    const RadTensor* Y  = r2d_opt(a, 4);
    if (!A || !W || !ST || !OF || !Y) return R2D_NO(RAD_E_INVAL);
    if (!r2d_is_bf16(A) || !r2d_is_bf16(Y) || ST->dtype != RAD_I32 || OF->dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);

    const long long N = r2d_geti_or(a, "N", 0);
    const long long K = r2d_geti_or(a, "K", 0);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 1);
    if (N < 1 || K < gi.qk || (K % gi.qk) != 0 || n_expert < 1 || top_k < 1)
        return R2D_NO(RAD_E_SHAPE);
    if (N > 0x7fffffffLL || K > 0x7fffffffLL || n_expert > 65536LL) return R2D_NO(RAD_E_SHAPE);

    long long yrows = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &yrows);
    if (y_ld < N || yrows < 1) return R2D_NO(RAD_E_STRIDE);
    const long long T = yrows;
    if (T > 0x7fffffffLL || (T % top_k) != 0) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(ST) < T || r2d_numel(OF) < n_expert + 1) return R2D_NO(RAD_E_SHAPE);

    int a_sorted = 0;
    const char* ord = r2d_gets(a, "a_order");
    if (ord && *ord) {
        if (!std::strcmp(ord, "sorted"))     a_sorted = 1;
        else if (!std::strcmp(ord, "token")) a_sorted = 0;
        else return R2D_NO(RAD_E_UNSUPPORTED);
    }
    const long long AR = a_sorted ? T : T / top_k;
    long long arows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    if (a_ld < K || arows < AR) return R2D_NO(RAD_E_STRIDE);

    if (W->rank != 3 || W->shape[0] < n_expert || W->shape[1] < N) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_p(A) || !r2d_p(W) || !r2d_p(ST) || !r2d_p(OF) || !r2d_wp(Y))
        return R2D_NO(RAD_E_INVAL);

    const bool native = (W->dtype == RAD_U8);
    const bool logical_f32 = (W->dtype == RAD_F32);
    if (!native && !logical_f32) return R2D_NO(RAD_E_DTYPE);

    size_t row_bytes = 0;
    size_t w_s0 = 0;
    int dispatch_id = gi.id;
    if (native) {
        const long long rb = (K / gi.qk) * (long long)gi.bb;
        if (W->shape[2] != rb && W->shape[2] != K) return R2D_NO(RAD_E_SHAPE);
        row_bytes = (size_t)rb;
        w_s0 = W->stride[0] == 0 ? 0u : (size_t)N * row_bytes;
    } else {
        if (W->shape[2] < K || W->stride[2] != 1 || W->stride[1] < K) return R2D_NO(RAD_E_STRIDE);
        row_bytes = (size_t)W->stride[1] * sizeof(float);
        w_s0 = W->stride[0] == 0 ? 0u : (size_t)W->stride[0] * sizeof(float);
        dispatch_id = GG_F32;
    }

    /* Segment height on the {1, 4, 16} ladder. */
    long long avg = (T + n_expert - 1) / n_expert;
    if (avg < 1) avg = 1;
    int mt = 1;
    if (avg > 4)      mt = 16;
    else if (avg > 1) mt = 4;

    const long long ny = (N + kSlots - 1) / kSlots;
    const long long nx = (T + (long long)mt - 1) / mt + n_expert + 1;
    if (ny > 65535LL || nx > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)nx, (unsigned)ny);
    const dim3 block((unsigned)kSegThreads);
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t* Ap = (const uint16_t*)r2d_p(A);
    const void* const* Wtab = (const void* const*)r2d_p(W);
    const int32_t* STp = (const int32_t*)r2d_p(ST);
    const int32_t* OFp = (const int32_t*)r2d_p(OF);
    uint16_t* Yp = (uint16_t*)r2d_wp(Y);

    switch (dispatch_id) {
        case GG_Q8_0:
            return launch_ggml_mt<GG_Q8_0>(mt, grid, block, st, Ap, Wtab, w_s0, row_bytes, STp, OFp,
                                           Yp, (uint32_t)T, (int)N, (int)K, (uint32_t)n_expert,
                                           (uint32_t)top_k, a_sorted, (int)AR, (int)a_ld, (int)y_ld);
        case GG_Q5_K:
            return launch_ggml_mt<GG_Q5_K>(mt, grid, block, st, Ap, Wtab, w_s0, row_bytes, STp, OFp,
                                           Yp, (uint32_t)T, (int)N, (int)K, (uint32_t)n_expert,
                                           (uint32_t)top_k, a_sorted, (int)AR, (int)a_ld, (int)y_ld);
        case GG_Q6_K:
            return launch_ggml_mt<GG_Q6_K>(mt, grid, block, st, Ap, Wtab, w_s0, row_bytes, STp, OFp,
                                           Yp, (uint32_t)T, (int)N, (int)K, (uint32_t)n_expert,
                                           (uint32_t)top_k, a_sorted, (int)AR, (int)a_ld, (int)y_ld);
        case GG_IQ4_NL:
            return launch_ggml_mt<GG_IQ4_NL>(mt, grid, block, st, Ap, Wtab, w_s0, row_bytes, STp,
                                             OFp, Yp, (uint32_t)T, (int)N, (int)K, (uint32_t)n_expert,
                                             (uint32_t)top_k, a_sorted, (int)AR, (int)a_ld, (int)y_ld);
        case GG_IQ2_XXS:
            return launch_ggml_mt<GG_IQ2_XXS>(mt, grid, block, st, Ap, Wtab, w_s0, row_bytes, STp,
                                              OFp, Yp, (uint32_t)T, (int)N, (int)K, (uint32_t)n_expert,
                                              (uint32_t)top_k, a_sorted, (int)AR, (int)a_ld, (int)y_ld);
        case GG_IQ1_S:
            return launch_ggml_mt<GG_IQ1_S>(mt, grid, block, st, Ap, Wtab, w_s0, row_bytes, STp,
                                            OFp, Yp, (uint32_t)T, (int)N, (int)K, (uint32_t)n_expert,
                                            (uint32_t)top_k, a_sorted, (int)AR, (int)a_ld, (int)y_ld);
        case GG_IQ3_XXS:
            return launch_ggml_mt<GG_IQ3_XXS>(mt, grid, block, st, Ap, Wtab, w_s0, row_bytes, STp,
                                              OFp, Yp, (uint32_t)T, (int)N, (int)K, (uint32_t)n_expert,
                                              (uint32_t)top_k, a_sorted, (int)AR, (int)a_ld, (int)y_ld);
        case GG_F32:
            return launch_ggml_mt<GG_F32>(mt, grid, block, st, Ap, Wtab, w_s0, row_bytes, STp, OFp,
                                          Yp, (uint32_t)T, (int)N, (int)K, (uint32_t)n_expert,
                                          (uint32_t)top_k, a_sorted, (int)AR, (int)a_ld, (int)y_ld);
        default:
            return R2D_NO(RAD_E_UNSUPPORTED);
    }
}
