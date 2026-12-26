/* Derived from libr4d/r4d_moe_iqr.hip by the libr2d rename transform (2026-11-17), then ported
 * to gfx1151; see libr2d/README.md. The run walk, the dot path (no matrix instruction) and the
 * launcher are libr4d's; the tile path's unit goes through gfx11's fragments (r2d_wmma.h): each
 * decoded 128-K unit is written row by row into the wave's LDS tile and read back as eight A
 * fragments, a lane's sixteen consecutive k of row lane & 15; a token's B fragment is its sixteen
 * consecutive activation bytes; accumulator slot t is weight row 2t + (lane >> 4) of token
 * lane & 15. */
// moe_gemm_q over routed experts stored as IQR weights (r4d_iqr.h): every expert's codes in VRAM at
// their own width, decoded where they are read.
//
// One kernel, the dense 16-token narrow tile (r4d_gemm_iqr.hip, iqr_m16_kernel) made run-aware. A
// block serves one run of sorted rows of one expert against a group of 16-row tiles of that
// expert's weight, and a wave decodes each 128-K unit of its tile where it reads it. Decode is the
// cost (about 300 vector instructions a unit and lane, whatever the code width), so the kernel is
// shaped to decode each unit once and to spend as little as it can beside that:
//
//   a run of one or two rows   takes no tile at all (dot_run): each decoded value's masked hash is
//                 dotted with its column's activation byte, which sums the hash's bytes and
//                 multiplies in one instruction. Nothing is packed, transposed or multiplied for
//                 token columns no row owns. A decode step's runs are almost all of this kind.
//   a longer run  transposes the unit into fragment order through the wave's LDS tile and runs its
//                 eight WMMA steps against each 16-row token tile the run reaches, the activation's
//                 fragments read from global memory where it sits in L2.
//
// There is no shared staging and no block barrier in the K loop; where a tile's K is shared between
// waves their partials are summed through LDS in ascending wave order. The output is the product
// within f32 rounding.
//
// Two grids over x, and the weight's tile groups over y:
//   decode   inside r4d_moe.hip's decode band. x is (16-row tile of the sorted rows, run within
//            it), T slots in all since a tile of r rows holds at most r runs. The block's first
//            wave finds the run from the expert offsets in one round of loads and the others take
//            it from LDS, so a decode step issues no map. A wave takes a tile and a block four
//            tiles; under twenty routed rows four waves share a wide-K tile (gate_up), and through
//            the middle of the band a narrow-K wave (down) takes two tiles in turn.
//   map      above it (a prefill chunk). For unchained TrellisMad+kRowF32 shapes with N/parts a
//            multiple of 128, moe_iqr_pf_i8_16_kernel, moe_iqr_pf_i8_32_kernel, and
//            moe_iqr_pf_i8_kernel run run-aligned non-DPP v_dot4c_i32_i8 tiles (up to 128x128x128,
//            decoding inline straight into LDS).
//            Otherwise x is an entry of the 64-row run map moe_blockmap_kernel builds in scratch:
//            a block decodes its expert's tiles once for up to four token tiles, a wave a weight
//            tile down all of K.
//
// The forms built are the computed trellis under one f32 scale a row (TrellisMad, kRowF32), IQR-V4's
// form for a feed-forward weight: the fold is the block's factor times the activation's scale, one
// fma a slot, and a row's scale meets its sum once at the store.

#include "r2d.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_fp8_wmma.h"
#include "r2d_iqr.h"
#include "r2d_iqr_dec.h"
#include "r2d_moe_sort.h"
#include "r2d_moe_complete_run.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

/* r2d_moe_gemm_q.hip: the run map of a grouped GEMM at `fm` rows a block, built in `scratch` by
 * one launch; its entry count bound, and the bytes it takes. */
long long r2d_moe_blockmap_cap(long long T, long long n_expert, long long fm);
long long r2d_moe_blockmap_bytes(long long cap);
int r2d_moe_blockmap_emit(RadStream s, const int32_t* off, uint32_t n_expert, uint32_t T,
                           uint32_t fm, uint32_t cap, uint32_t* map, bool skip_tail = false);
/* Whether T sorted rows over n_expert experts are served by the decode grid. */
bool r2d_moe_in_decode_band(long long T, long long n_expert);

namespace {

using namespace r2d_fp8;
using namespace r2d_iqr;
using namespace r2d_iqr_dev;
using r2d_moesort::kMaxExpert;
using r2d_moesort::wave_incl_scan_i32;

typedef int v4i_t __attribute__((ext_vector_type(4)));
typedef int v8i_t __attribute__((ext_vector_type(8)));
typedef float v8f_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float r2d_pick(bool c, float x, float y) { return c ? x : y; }
/* Sixteen values a lane, each summed over the wave (libr4d's red16): lane l ends with the wave's
 * sum of value red16_row(l). */
__device__ __forceinline__ float red16(float (&a)[16], uint32_t lane) {
    const bool l1 = lane & 1u, l2 = lane & 2u, l4 = lane & 4u, l8 = lane & 8u;
    float b[8], c[4], d[2];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q) a[q] = r2d_dpp_xor_add<0x161>(a[q]);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) b[j] = r2d_dpp_xor_add<0x162>(r2d_pick(l1, a[8 + j], a[j]));
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) c[j] = r2d_dpp_xor_add<0x164>(r2d_pick(l2, b[4 + j], b[j]));
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) d[j] = r2d_dpp_xor_add<0x168>(r2d_pick(l4, c[2 + j], c[j]));
    const float v = r2d_pick(l8, d[1], d[0]);
    return v + r2d_xor_lane<16>(v);
}
__device__ __forceinline__ uint32_t red16_row(uint32_t lane) {
    return (lane & 1u) << 3 | (lane & 2u) << 1 | (lane & 4u) >> 1 | (lane & 8u) >> 3;
}

constexpr uint32_t kWave = 32, kBlock = 128;
/* Sorted rows a block serves: one WMMA tile of tokens. */
constexpr uint32_t kRows = 16;
/* A run-map entry that owns no expert (r4d_moe.hip's kMapTail): dropped slots, zeroed. */
constexpr uint32_t kTail = 0xffffffffu;
/* The biased fold of the int8 tiles under one scale a block (r4d_gemm_8a8_prefill.h): a unit's
 * int32 sums start at 0x4B400000, so a slot read as an f32 is 12582912 plus its sum and one fma
 * folds it; 12582912 times the folded factors leaves every kRbFlush units and at the store. */
constexpr int kRbBias = 0x4B400000;
constexpr float kRbBiasF = 12582912.0f;
constexpr uint32_t kRbFlush = 8;

#define R2D_MOEIQR_CHK() do { hipError_t e_ = hipGetLastError();                    \
                              if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

/* One class of experts (r4d_moe.hip's MoeCls): expert e is entry e >> cshift of class
 * e & (2^cshift - 1), each entry the expert's weight buffer and scale buffer in r4d_iqr.h's
 * layout; `n` its rows and `k` its K on this rank. */
struct IqrCls {
    const void* const* w;
    const void* const* s;
    uint32_t n, k;
    uint32_t fc, pad_;   /* its rows a part: n / parts */
};

/* Routed slot f's token, f / top_k, by the launch's reciprocal `inv_k` (0: top_k is 1): the high
 * half of f * (2^32 / top_k + 1) is the quotient for every f below 2^32 / top_k, and a slot index
 * is far below that. One multiply where a division is thirty instructions a lane. */
__device__ __forceinline__ uint32_t slot_token(uint32_t f, uint32_t inv_k) {
    return inv_k ? __umulhi(f, inv_k) : f;
}

/* A wave-uniform pointer held in scalar registers: its loads take their base from there and a
 * lane's offset beside it, with no 64-bit address arithmetic in the lanes. */
template <class T>
__device__ __forceinline__ T* uniform(T* p) {
    const uint64_t u = (uint64_t)p;
    /* the builtin returns an int: through uint32_t, or the low half sign-extends over the high */
    const uint64_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)u);
    const uint64_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(u >> 32));
    return (T*)(hi << 32 | lo);
}

/* A run of NR rows, NR at most kDotRows, without the WMMA tile: lane l holds columns 4l .. 4l + 3
 * of each unit, and a value's masked hash dotted with its column's activation byte, repeated in
 * each byte, sums the hash's bytes and multiplies in one instruction (the GEMV of
 * r4d_gemm_iqr.hip). Nothing is packed, transposed through LDS or multiplied for token columns no
 * row owns: a unit costs its decode and one dot a value and row. A row's dot starts at 0x4B400000
 * less 126 times the lane's activation sum, so read as an f32 it is 12582912 plus the lane's sum
 * and one fma folds it; 12582912 times the factors leaves at the end. Returns lane l's share: row
 * m's sum over the wave of tile row red16_row(l), in v[m]. */
typedef __attribute__((address_space(4))) const float* r2d_iqr_cf32;

constexpr uint32_t kDotRows = 4;
template <class F, uint32_t KW, uint32_t NR>
__device__ __forceinline__ void dot_run(const Ctx& c, uint32_t rt, uint32_t kph, uint32_t lane,
                                        const int8_t* const (&xrow)[kDotRows],
                                        const float* const (&xsr)[kDotRows], uint32_t ash,
                                        float (&v)[kDotRows]) {
    using D = Dec<F>;
    constexpr Form ff{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
    const uint32_t R2D_IQR_GADDR* ab = r2d_gptr<uint32_t>(c.W + aux_off(ff, c.N, (int64_t)c.nkb * 128));
    const r2d_iqr_cf32 cf = (r2d_iqr_cf32)(uintptr_t)(c.S + cf_off(ff, c.N, (int64_t)c.nkb * 128));
    const uint32_t kph_s = (uint32_t)__builtin_amdgcn_readfirstlane((int)kph);
    const uint32_t A  = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[0]);
    const uint32_t Bc = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[1]);
    const uint32_t m3f = r2d_mask_3f();
    float acc[NR][16], fsum[NR];
#pragma unroll
    for (uint32_t m = 0; m < NR; ++m) {
        fsum[m] = 0.0f;
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) acc[m][q] = 0.0f;
    }
    const uint32_t rp = D::prev_tile(c, rt);
    uint32_t nflush = 0;
    typename D::Raw cur = D::fetch_rp(c, rt, rp, kph, lane, kph < c.nkb), nxt;
    uint32_t xc[NR], xn[NR];
    float as_cur[NR], as_nxt[NR];
    float fb_cur = 0.0f, fb_nxt = 0.0f;
    if (kph < c.nkb) {
        fb_cur = cf[kph_s];
#pragma unroll
        for (uint32_t m = 0; m < NR; ++m) {
            xc[m] = *r2d_gptr<uint32_t>(xrow[m] + kph * kBlock + 4u * lane);
            as_cur[m] = ((r2d_iqr_cf32)(uintptr_t)uniform(xsr[m]))[kph_s >> ash];
        }
    }
    for (uint32_t kb = kph; kb < c.nkb; kb += KW) {
        if (kb + KW < c.nkb) {
            nxt = D::fetch_rp(c, rt, rp, kb + KW, lane, true);
            const uint32_t kb_n = (uint32_t)__builtin_amdgcn_readfirstlane(kb + KW);
            fb_nxt = cf[kb_n];
#pragma unroll
            for (uint32_t m = 0; m < NR; ++m) {
                xn[m] = *r2d_gptr<uint32_t>(xrow[m] + kb_n * kBlock + 4u * lane);
                as_nxt[m] = ((r2d_iqr_cf32)(uintptr_t)uniform(xsr[m]))[kb_n >> ash];
            }
        }
        float s[NR];
        int b0[NR];
        const float fb = fb_cur;
#pragma unroll
        for (uint32_t m = 0; m < NR; ++m) {
            s[m] = fb * as_cur[m];
            fsum[m] += s[m];
            b0[m] = kRbBias -
                    r2d_sudot4<true, false>((int)xc[m], 0x7E7E7E7E, 0);
        }
        uint32_t cw[4][D::NW], mw[4][D::NW];
        D::columns(cur, cw);
        D::mids(cw, mw);
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) {
            int d[NR];
            {
                const uint32_t h0 = r2d_mad_u24_ss(D::state(cw, mw, q, 0u), A, Bc) & m3f;
#pragma unroll
                for (uint32_t m = 0; m < NR; ++m) {
                    const uint32_t xse = __builtin_amdgcn_perm(0u, xc[m], 0x00000000u);
                    d[m] = r2d_sdot4_3op((int)h0, (int)xse, b0[m]);
                }
            }
#pragma unroll
            for (uint32_t e = 1; e < 4; ++e) {
                const uint32_t h = r2d_mad_u24_ss(D::state(cw, mw, q, e), A, Bc) & m3f;
#pragma unroll
                for (uint32_t m = 0; m < NR; ++m) {
                    const uint32_t xse = __builtin_amdgcn_perm(0u, xc[m], e * 0x01010101u);
                    d[m] = r2d_sdot4_u7((int)h, (int)xse, d[m]);
                }
            }
            /* the stream's position q is tile row 15 - q */
#pragma unroll
            for (uint32_t m = 0; m < NR; ++m)
                acc[m][15u - q] = __builtin_fmaf(__int_as_float(d[m]), s[m], acc[m][15u - q]);
        }
        if (++nflush == kRbFlush) {
#pragma unroll
            for (uint32_t m = 0; m < NR; ++m) {
#pragma unroll
                for (uint32_t q = 0; q < 16; ++q)
                    acc[m][q] = __builtin_fmaf(-kRbBiasF, fsum[m], acc[m][q]);
                fsum[m] = 0.0f;
            }
            nflush = 0;
        }
        cur = nxt;
        fb_cur = fb_nxt;
#pragma unroll
        for (uint32_t m = 0; m < NR; ++m) {
            xc[m] = xn[m];
            as_cur[m] = as_nxt[m];
        }
    }
#pragma unroll
    for (uint32_t m = 0; m < NR; ++m) {
#pragma unroll
        for (uint32_t q = 0; q < 16; ++q) acc[m][q] = __builtin_fmaf(-kRbBiasF, fsum[m], acc[m][q]);
        v[m] = red16(acc[m], lane);
    }
#pragma unroll
    for (uint32_t m = NR; m < kDotRows; ++m) v[m] = 0.0f;
}

/* KW waves across a tile's K, RTB tiles a block: a wide-K projection (gate_up) takes four waves a
 * tile, a narrow one (down, two or three 128-K blocks a rank) one wave a tile and four tiles a
 * block. MAP: the run-map grid, whose block serves NT token tiles of its run. */
#define R2D_MOEIQR_PARAMS                                                                         \
    const int8_t* __restrict__ X, const float* __restrict__ XS, const IqrCls c_0,                 \
    const IqrCls c_1, const IqrCls c_2, const IqrCls c_3, const int32_t* __restrict__ sorted,     \
    const int32_t* __restrict__ off, uint16_t* __restrict__ Y, const uint32_t* __restrict__ map,  \
    uint32_t T, uint32_t fy, uint32_t n_expert, uint32_t inv_k, uint32_t x_ld, uint32_t xs_ld,    \
    uint32_t y_ld, uint32_t mode, uint32_t run_tiles, uint32_t inv_ft
template <class F, uint32_t KW, uint32_t RTB, bool MAP, uint32_t NT, uint32_t TPW,
          bool DOT_ONLY = false>
__device__ __forceinline__ void moe_iqr_body(R2D_MOEIQR_PARAMS) {
    using D = Dec<F>;
    static_assert(D::MAD && F::SC == kRowF32 && F::LRB == 0,
                  "the routed kernel reads a computed trellis under one f32 scale a row");
    static_assert(NT == 1u || (MAP && KW == 1u),
                  "several token tiles a block: the run map's grid, a wave a weight tile");
    static_assert(TPW == 1u || KW == 1u, "several weight tiles a wave: a wave a tile's whole K");
    static_assert(!DOT_ONLY || TPW == 1u, "DOT_ONLY serves single-tile-per-wave launches");
    constexpr uint32_t NW = KW * RTB, NTHR = NW * kWave, kCols = RTB * TPW * 16u;
    /* `mode`: bit 0 `a_sorted`, bits 1-2 the class shift, bit 3 the activation's scale per 256 of
     * K, bit 4 `skip_tail`, bit 5 `yfast`, bits 8+ `parts` (r4d_moe.hip's). */
    const uint32_t a_sorted = mode & 1u, cshift = (mode >> 1) & 3u, ash = (mode >> 3) & 1u;
    const bool skip_tail = (mode & 16u) != 0u;
    const bool yfast = (mode & 32u) != 0u;
    /* the waves' transpose tiles, then their partials (8 x 32 floats a wave, in its own tile) */
    constexpr uint32_t kLdsPerWave = DOT_ONLY ? (kWave * 4u) : kTrBytes;
    __shared__ __attribute__((aligned(16))) uint8_t s_tr[NW * kLdsPerWave];
    static_assert(DOT_ONLY || 8u * kWave * 4u <= kTrBytes, "a wave's partials in its transpose tile");
    __shared__ uint32_t s_sel[4];
    auto red = [&](uint32_t w) { return (float*)(s_tr + w * kLdsPerWave); };
    const uint32_t tid = threadIdx.x, lane = tid & (kWave - 1);
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid / kWave);
    const uint32_t bx = yfast ? blockIdx.y : blockIdx.x;
    const uint32_t by = yfast ? blockIdx.x : blockIdx.y;
    const uint32_t ycol0 = by * kCols;
    /* Rows [ra, rb) of the block's columns, zeroed: dropped slots, which no run owns. */
    auto zero_rows = [&](uint32_t ra, uint32_t rb) {
        for (uint32_t x = tid; x < (rb - ra) * kCols; x += NTHR)
            Y[(size_t)(ra + x / kCols) * y_ld + ycol0 + x % kCols] = 0;
    };

    /* ---- the block's run: expert e, sorted rows [rs, re). */
    uint32_t e, rs, re;
    if constexpr (MAP) {
        if (bx >= map[0]) return;
        e = map[1 + 2 * bx];
        rs = map[2 + 2 * bx];
        if (e == kTail) {
            zero_rows(rs, rs + kRows * NT < T ? rs + kRows * NT : T);
            return;
        }
        const uint32_t oe = (uint32_t)off[e + 1];
        re = oe < T ? oe : T;
        if (re > rs + kRows * NT) re = rs + kRows * NT;
    } else {
        /* The (tile, run) grid. The block's first wave finds the run and the others take it from
         * LDS after one barrier: each of its lanes holds kMaxExpert / 32 consecutive experts'
         * offsets clamped to the tile's rows, so an expert's run meets the tile where its clamped
         * bounds differ and those bounds are the run's rows there. The runs are numbered in expert
         * order (a lane's own, then a running count over the lanes before it), and the lane holding
         * run `jrun` hands over its expert and bounds. Offsets past the last expert read the last
         * one's end: an empty run. */
        constexpr uint32_t NPT = kMaxExpert / kWave;
        static_assert(kMaxExpert % kWave == 0 && NPT <= 16, "a lane's experts in one mask");
        const uint32_t r0 = (bx / kRows) * kRows, jrun = bx % kRows;
        if (r0 >= T) return;
        const uint32_t rN = r0 + kRows < T ? r0 + kRows : T;
        if (wave == 0u) {
            uint32_t cv[NPT + 1];
            if (n_expert == kMaxExpert && NPT == 16u) {
                typedef uint32_t u32x4_a4 __attribute__((ext_vector_type(4), aligned(4)));
                const uint32_t base = lane * NPT;
                const u32x4_a4* op = (const u32x4_a4*)(off + base);
                const u32x4_a4 g0 = op[0], g1 = op[1], g2 = op[2], g3 = op[3];
                const uint32_t o16 = (uint32_t)off[base + 16u];
                const uint32_t raw[17] = {
                    g0[0], g0[1], g0[2], g0[3], g1[0], g1[1], g1[2], g1[3],
                    g2[0], g2[1], g2[2], g2[3], g3[0], g3[1], g3[2], g3[3], o16
                };
#pragma unroll
                for (uint32_t k = 0; k <= NPT; ++k) {
                    const uint32_t o = raw[k];
                    cv[k] = o < r0 ? r0 : o > rN ? rN : o;
                }
            } else {
#pragma unroll
                for (uint32_t k = 0; k <= NPT; ++k) {
                    const uint32_t x = lane * NPT + k;
                    const uint32_t o = (uint32_t)off[x < n_expert ? x : n_expert];
                    cv[k] = o < r0 ? r0 : o > rN ? rN : o;
                }
            }
            uint32_t pm = 0;
#pragma unroll
            for (uint32_t k = 0; k < NPT; ++k) pm |= (cv[k] < cv[k + 1] ? 1u : 0u) << k;
            const uint32_t cnt = (uint32_t)__builtin_popcount(pm);
            const uint32_t inc = (uint32_t)wave_incl_scan_i32((int32_t)cnt, lane);
            if (lane == kWave - 1) s_sel[3] = inc;
            const uint32_t before = inc - cnt;
            if (jrun >= before && jrun < before + cnt) {
                /* the lane's (jrun - before)-th run: a search of its mask by halves */
                uint32_t rem = jrun - before, pos = 0, bits = pm;
#pragma unroll
                for (uint32_t h = NPT / 2u; h; h >>= 1) {
                    const uint32_t c = (uint32_t)__builtin_popcount(bits & ((1u << h) - 1u));
                    const bool up = rem >= c;
                    rem -= up ? c : 0u;
                    pos += up ? h : 0u;
                    bits = up ? bits >> h : bits;
                }
                const uint32_t ex = lane * NPT + pos;
                s_sel[0] = ex;
                s_sel[1] = cv[pos];
                s_sel[2] = cv[pos + 1];
            }
        }
        lds_barrier();
        /* The tile's dropped slots, by one of its blocks. */
        const uint32_t live = (uint32_t)off[n_expert];
        if (jrun == 0 && !skip_tail && live < rN) zero_rows(r0 > live ? r0 : live, rN);
        if (jrun >= s_sel[3]) return;
        e = s_sel[0];
        rs = s_sel[1];
        re = s_sel[2];
    }
    /* The run is the block's: in scalar registers, and with it the expert's buffers. */
    e = __builtin_amdgcn_readfirstlane(e);
    rs = __builtin_amdgcn_readfirstlane(rs);
    re = __builtin_amdgcn_readfirstlane(re);
    const uint32_t nrows = re - rs;

    /* ---- the expert's class and buffers, and this wave's tile of it. */
    const uint32_t cls = e & ((1u << cshift) - 1u);
    const IqrCls& C = cls == 0u ? c_0 : cls == 1u ? c_1 : cls == 2u ? c_2 : c_3;
    Ctx c{};
    c.W = uniform((const uint8_t*)C.w[e >> cshift]);
    c.S = uniform((const uint8_t*)C.s[e >> cshift]);
    c.tab = nullptr;
    c.N = C.n;
    c.nkb = C.k / kBlock;
    c.run_tiles = run_tiles;
    /* A part of the output is as wide as the widest class's; a narrower class fills each part's
     * leading columns and the rest are zero (r4d_moe.hip's `parts`). */
    const uint32_t rtb = wave / KW, kph = wave % KW;
    /* `fy` is a part's rows at the widest class and `inv_ft` the reciprocal of its tiles (0: one
     * part), the launch's, so the wave's part and tile cost a multiply, not two divisions. */
    const uint32_t fc = C.fc, ft = fy / 16u;

    /* ---- the run's activation rows, the same for every weight tile of the wave. In the decode
     * band (!MAP), a run of one or two rows takes the dot path (drow); in the prefill run-map grid
     * (MAP), every run takes the tile path so a token's output is invariant to how many other
     * tokens in the chunk route to the same expert (required for prefix-cache KV exactness).
     * Token tile j is the run's rows 16 j .. 16 j + 15, and a lane's token in it is its fragment
     * column's sorted row, the run's last row past the run (those columns are not stored).
     * gate_up gathers the token's row, down reads the sorted row. */
    const bool dot = DOT_ONLY || (!MAP && nrows <= kDotRows);
    const uint32_t lr = lane & 7u, lc = lane >> 3;
    const int8_t* drow[kDotRows];
    const float* dsr[kDotRows];
    bool dok[kDotRows];
    uint32_t xtok[NT][4];
    bool okr[NT][4];
    if constexpr (!DOT_ONLY) {
        if (dot) {
#pragma unroll
            for (uint32_t m = 0; m < kDotRows; ++m) {
                const uint32_t sr = rs + (m < nrows ? m : nrows - 1u);
                const int32_t fr = (int32_t)__builtin_amdgcn_readfirstlane((uint32_t)sorted[sr]);
                const uint32_t tk = a_sorted ? sr : (fr < 0 ? 0u : slot_token((uint32_t)fr, inv_k));
                dok[m] = a_sorted || fr >= 0;
                drow[m] = X + (size_t)tk * x_ld;
                dsr[m] = XS + (size_t)tk * xs_ld;
            }
        } else {
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
                for (uint32_t q = 0; q < 4u; ++q) {
                    const uint32_t rj = j * kRows + lc * 4u + q;
                    const uint32_t srow = rs + (rj < nrows ? rj : nrows - 1u);
                    const int32_t f = sorted[srow];
                    xtok[j][q] = a_sorted ? srow : (f < 0 ? 0u : slot_token((uint32_t)f, inv_k));
                    okr[j][q] = a_sorted || f >= 0;
                }
            }
        }
    }

    /* ---- one weight tile of the wave: `ty` among the block's column tiles. */
    auto tile = [&](const uint32_t ty) {
    const uint32_t part = inv_ft ? __umulhi(ty, inv_ft) : 0u, tin = ty - part * ft;
    const bool pad = tin * 16u >= fc;
    const uint32_t rt = part * (fc / 16u) + tin, row0 = rt * 16u;

    /* ---- a run of one or two rows (or chunked in pairs under DOT_ONLY): the dot path, no tile. */
    if constexpr (DOT_ONLY) {
        for (uint32_t base = 0u; base < nrows; base += kDotRows) {
            const uint32_t rem = nrows - base < kDotRows ? nrows - base : kDotRows;
            const int8_t* bdrow[kDotRows];
            const float* bdsr[kDotRows];
            bool bdok[kDotRows];
#pragma unroll
            for (uint32_t m = 0; m < kDotRows; ++m) {
                const uint32_t sr = rs + base + (m < rem ? m : rem - 1u);
                const int32_t fr = (int32_t)__builtin_amdgcn_readfirstlane((uint32_t)sorted[sr]);
                const uint32_t tk = a_sorted ? sr : (fr < 0 ? 0u : slot_token((uint32_t)fr, inv_k));
                bdok[m] = a_sorted || fr >= 0;
                bdrow[m] = X + (size_t)tk * x_ld;
                bdsr[m] = XS + (size_t)tk * xs_ld;
            }
            float v[kDotRows];
#pragma unroll
            for (uint32_t m = 0; m < kDotRows; ++m) v[m] = 0.0f;
            if (!pad) {
                if (rem == 1u)      dot_run<F, KW, 1u>(c, rt, kph, lane, bdrow, bdsr, ash, v);
                else if (rem == 2u) dot_run<F, KW, 2u>(c, rt, kph, lane, bdrow, bdsr, ash, v);
                else if (rem == 3u) dot_run<F, KW, 3u>(c, rt, kph, lane, bdrow, bdsr, ash, v);
                else                dot_run<F, KW, 4u>(c, rt, kph, lane, bdrow, bdsr, ash, v);
            }
            const uint32_t q = red16_row(lane);
            const uint32_t half = lane >> 4;
            for (uint32_t pair = 0u; pair < rem; pair += 2u) {
                float o = r2d_pick(lane < 16u, v[pair], v[pair + 1u]);
                if constexpr (KW > 1u) {
                    if (base > 0u || pair > 0u) __syncthreads();
                    red(wave)[lane] = o;
                    __syncthreads();
                    if (kph == 0u) {
                        o = 0.0f;
#pragma unroll
                        for (uint32_t w = 0; w < KW; ++w) o += red(rtb * KW + w)[lane];
                        const uint32_t m = pair + half;
                        if (m < rem)
                            Y[(size_t)(rs + base + m) * y_ld + part * fy + tin * 16u + q] =
                                f32_to_bf16(!pad && bdok[m] ? o * row_scale<F>(c, row0 + q) : 0.0f);
                    }
                } else {
                    const uint32_t m = pair + half;
                    if (m < rem)
                        Y[(size_t)(rs + base + m) * y_ld + part * fy + tin * 16u + q] =
                            f32_to_bf16(!pad && bdok[m] ? o * row_scale<F>(c, row0 + q) : 0.0f);
                }
            }
        }
        return;
    }
    if (dot) {
        float v[kDotRows];
#pragma unroll
        for (uint32_t m = 0; m < kDotRows; ++m) v[m] = 0.0f;
        if (!pad) {
            if (nrows == 1u)      dot_run<F, KW, 1u>(c, rt, kph, lane, drow, dsr, ash, v);
            else if (nrows == 2u) dot_run<F, KW, 2u>(c, rt, kph, lane, drow, dsr, ash, v);
            else if (nrows == 3u) dot_run<F, KW, 3u>(c, rt, kph, lane, drow, dsr, ash, v);
            else                  dot_run<F, KW, 4u>(c, rt, kph, lane, drow, dsr, ash, v);
        }
        const uint32_t q = red16_row(lane);
        const uint32_t half = lane >> 4;
        for (uint32_t pair = 0u; pair < nrows; pair += 2u) {
            float o = r2d_pick(lane < 16u, v[pair], v[pair + 1u]);
            if constexpr (KW > 1u) {
                if (pair > 0u) __syncthreads();
                red(wave)[lane] = o;
                __syncthreads();
                if (kph == 0u) {
                    o = 0.0f;
#pragma unroll
                    for (uint32_t w = 0; w < KW; ++w) o += red(rtb * KW + w)[lane];
                    const uint32_t m = pair + half;
                    if (m < nrows)
                        Y[(size_t)(rs + m) * y_ld + part * fy + tin * 16u + q] =
                            f32_to_bf16(!pad && dok[m] ? o * row_scale<F>(c, row0 + q) : 0.0f);
                }
            } else {
                const uint32_t m = pair + half;
                if (m < nrows)
                    Y[(size_t)(rs + m) * y_ld + part * fy + tin * 16u + q] =
                        f32_to_bf16(!pad && dok[m] ? o * row_scale<F>(c, row0 + q) : 0.0f);
            }
        }
        return;
    }

    /* ---- the tile path: native non-DPP sdot4 over 8x4 (2 weight rows x 4 tokens per lane). */
    if constexpr (!DOT_ONLY) {
    float out[NT][2][4];
    float corr[NT][4];   /* the units' fold factors since the last flush */
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            out[j][0][q] = 0.0f;
            out[j][1][q] = 0.0f;
            corr[j][q] = 0.0f;
        }
    }
    if (!pad) {
        const uint32_t rp = D::prev_tile(c, rt);
        uint32_t nflush = 0;
        typename D::Raw cur = D::fetch_rp(c, rt, rp, kph, lane, kph < c.nkb), nxt;
        for (uint32_t kb = kph; kb < c.nkb; kb += KW) {
            if (kb + KW < c.nkb) nxt = D::fetch_rp(c, rt, rp, kb + KW, lane, true);
            uint32_t w[16];
            D::rows(cur, c, 1.0f, w);
            uint8_t* const trw = s_tr + wave * kTrBytes;
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) *(uint32_t*)(trw + q * kTrPitch + 4u * lane) = w[q];
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            const float fb = fold_f32<F>(c, row0, kb);
            const uint8_t* const wr0 = trw + lr * kTrPitch;
            const uint8_t* const wr1 = trw + (lr + 8u) * kTrPitch;
#pragma unroll
            for (uint32_t j = 0; j < NT; ++j) {
                if (j * kRows < nrows) {
                    int raw[2][4];
#pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        raw[0][q] = kRbBias;
                        raw[1][q] = kRbBias;
                    }
#pragma unroll
                    for (uint32_t ks = 0; ks < 8u; ++ks) {
                        const uint4 w0 = *(const uint4*)(wr0 + ks * 16u);
                        const uint4 w1 = *(const uint4*)(wr1 + ks * 16u);
                        const uint32_t koff = kb * kBlock + ks * 16u;
#pragma unroll
                        for (uint32_t q = 0; q < 4u; ++q) {
                            const uint4 xv = *(const uint4*)(X + (size_t)xtok[j][q] * x_ld + koff);
                            raw[0][q] = __builtin_amdgcn_sdot4((int)w0.x, (int)xv.x, raw[0][q], false);
                            raw[0][q] = __builtin_amdgcn_sdot4((int)w0.y, (int)xv.y, raw[0][q], false);
                            raw[0][q] = __builtin_amdgcn_sdot4((int)w0.z, (int)xv.z, raw[0][q], false);
                            raw[0][q] = __builtin_amdgcn_sdot4((int)w0.w, (int)xv.w, raw[0][q], false);
                            raw[1][q] = __builtin_amdgcn_sdot4((int)w1.x, (int)xv.x, raw[1][q], false);
                            raw[1][q] = __builtin_amdgcn_sdot4((int)w1.y, (int)xv.y, raw[1][q], false);
                            raw[1][q] = __builtin_amdgcn_sdot4((int)w1.z, (int)xv.z, raw[1][q], false);
                            raw[1][q] = __builtin_amdgcn_sdot4((int)w1.w, (int)xv.w, raw[1][q], false);
                        }
                    }
#pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        const float sb = fb * XS[(size_t)xtok[j][q] * xs_ld + (kb >> ash)];
                        corr[j][q] += sb;
                        out[j][0][q] = __builtin_fmaf(__int_as_float(raw[0][q]), sb, out[j][0][q]);
                        out[j][1][q] = __builtin_fmaf(__int_as_float(raw[1][q]), sb, out[j][1][q]);
                    }
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            if (++nflush == kRbFlush) {
#pragma unroll
                for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
                    for (uint32_t q = 0; q < 4u; ++q) {
                        out[j][0][q] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][0][q]);
                        out[j][1][q] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][1][q]);
                        corr[j][q] = 0.0f;
                    }
                }
                nflush = 0;
            }
            cur = nxt;
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            out[j][0][q] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][0][q]);
            out[j][1][q] = __builtin_fmaf(-kRbBiasF, corr[j][q], out[j][1][q]);
        }
    }
    if constexpr (KW > 1u) {
        /* each wave's partials in its own tile, behind its last transpose's reads */
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) red(wave)[t * kWave + lane] = out[0][t >> 2][t & 3u];
        __syncthreads();
        if (kph != 0u) return;
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
            float a = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) a += red(rtb * KW + w)[t * kWave + lane];
            out[0][t >> 2][t & 3u] = a;
        }
    }
    const float rsc0 = pad ? 0.0f : row_scale<F>(c, row0 + lr);
    const float rsc1 = pad ? 0.0f : row_scale<F>(c, row0 + lr + 8u);
#pragma unroll
    for (uint32_t j = 0; j < NT; ++j) {
#pragma unroll
        for (uint32_t q = 0; q < 4u; ++q) {
            const uint32_t rj = j * kRows + lc * 4u + q;
            if (rj < nrows) {
                uint16_t* yr = Y + (size_t)(rs + rj) * y_ld + part * fy + tin * 16u;
                yr[lr]      = f32_to_bf16(okr[j][q] ? out[j][0][q] * rsc0 : 0.0f);
                yr[lr + 8u] = f32_to_bf16(okr[j][q] ? out[j][1][q] * rsc1 : 0.0f);
            }
        }
    }
    }
    };
    /* A wave whose tile is all of its K (KW 1) takes TPW tiles in turn: the run search and the
     * rows above are paid once for them, which a narrow-K projection (two or three units a tile)
     * otherwise pays as a third of its work. */
    for (uint32_t tw = 0; tw < TPW; ++tw) tile((by * RTB + rtb) * TPW + tw);
}

/* The kernel around the body, whose blocks return where their work ends: CH `r4dchain` is the
 * chained form (r4d_chain.h), every block waiting before its first read and adding once after
 * its last write. */
template <class F, uint32_t KW, uint32_t RTB, bool MAP, uint32_t NT, uint32_t TPW, class CH,
          bool DOT_ONLY = false>
__global__ __launch_bounds__(KW * RTB * kWave)
void moe_iqr_kernel(R2D_MOEIQR_PARAMS) {
    if (CH::on) r2d_chain_wait();
    moe_iqr_body<F, KW, RTB, MAP, NT, TPW, DOT_ONLY>(X, XS, c_0, c_1, c_2, c_3, sorted, off, Y, map, T, fy,
                                                     n_expert, inv_k, x_ld, xs_ld, y_ld, mode, run_tiles,
                                                     inv_ft);
    if (CH::on) r2d_chain_done();
}

template <class F, uint32_t KW, uint32_t RTB, class CH>
__global__ __launch_bounds__(KW * RTB * kWave)
__attribute__((amdgpu_waves_per_eu(4, 4)))
void moe_iqr_dot_kernel(R2D_MOEIQR_PARAMS) {
    if (CH::on) r2d_chain_wait();
    moe_iqr_body<F, KW, RTB, false, 1u, 1u, true>(X, XS, c_0, c_1, c_2, c_3, sorted, off, Y, map, T, fy,
                                                  n_expert, inv_k, x_ld, xs_ld, y_ld, mode, run_tiles,
                                                  inv_ft);
    if (CH::on) r2d_chain_done();
}

/* Three-bucket run map for prefill (nrows <= 16, 17..32, 33..64 + tail) packed into
 * (4 + 2 * cap) uint32_t scratch buffer:
 *   map[0] = cnt_s, map[1] = cnt_m, map[2] = cnt_l, map[3] = 0
 *   Bucket S (0 <= mb < cnt_s):           map[4 + 2*mb],            map[5 + 2*mb]
 *   Bucket M (0 <= mb < cnt_m):           map[4 + 2*(cnt_s + mb)],  map[5 + 2*(cnt_s + mb)]
 *   Bucket L (0 <= mb < cnt_l):           map[4 + 2*(cap - 1 - mb)], map[5 + 2*(cap - 1 - mb)] */
__global__ __launch_bounds__(256) void moe_iqr_blockmap3_kernel(
    const int32_t* __restrict__ off, uint32_t n_expert, uint32_t T, uint32_t cap,
    uint32_t* __restrict__ map, uint32_t skip_tail) {
    constexpr uint32_t NT = 256, NW = NT / kWave, kTiles = (kMaxExpert + NT) / NT;
    __shared__ uint32_t s_cs[kMaxExpert + 1], s_cm[kMaxExpert + 1], s_cl[kMaxExpert + 1];
    __shared__ int32_t  s_wts[kTiles][NW], s_wtm[kTiles][NW], s_wtl[kTiles][NW];
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;

    int32_t lo[kTiles], hi[kTiles];
#pragma unroll
    for (uint32_t i = 0; i < kTiles; ++i) {
        const uint32_t e = tid + i * NT;
        lo[i] = off[e < n_expert ? e : n_expert];
        hi[i] = off[e + 1u < n_expert ? e + 1u : n_expert];
    }
    const uint32_t live = (uint32_t)off[n_expert];
#pragma unroll
    for (uint32_t i = 0; i < kTiles; ++i) {
        const uint32_t e = tid + i * NT;
        if (e < n_expert) {
            const uint32_t run = (uint32_t)(hi[i] - lo[i]);
            const uint32_t full = run >> 7;
            const uint32_t rem = run & 127u;
            s_cs[e] = (rem > 0u && rem <= 16u) ? 1u : 0u;
            s_cm[e] = (rem > 16u && rem <= 32u) ? 1u : 0u;
            s_cl[e] = full + (rem > 32u ? 1u : 0u);
        }
    }
    if (tid == 0u) {
        s_cs[n_expert] = 0u;
        s_cm[n_expert] = 0u;
        s_cl[n_expert] = (!skip_tail && T > live) ? ((T - live + 127u) >> 7) : 0u;
    }
    __syncthreads();

    uint32_t carry_s = 0u, carry_m = 0u, carry_l = 0u;
    for (uint32_t b = 0u, tl = 0u; b <= n_expert; b += NT, ++tl) {
        const uint32_t e = b + tid;
        const int32_t vs = e <= n_expert ? (int32_t)s_cs[e] : 0;
        const int32_t vm = e <= n_expert ? (int32_t)s_cm[e] : 0;
        const int32_t vl = e <= n_expert ? (int32_t)s_cl[e] : 0;
        const int32_t xs = wave_incl_scan_i32(vs, lane);
        const int32_t xm = wave_incl_scan_i32(vm, lane);
        const int32_t xl = wave_incl_scan_i32(vl, lane);
        if (lane == kWave - 1u) {
            s_wts[tl][wave] = xs;
            s_wtm[tl][wave] = xm;
            s_wtl[tl][wave] = xl;
        }
        lds_barrier();
        int32_t below_s = 0, tot_s = 0, below_m = 0, tot_m = 0, below_l = 0, tot_l = 0;
#pragma unroll
        for (uint32_t k = 0; k < NW; ++k) {
            const int32_t cs = s_wts[tl][k];
            const int32_t cm = s_wtm[tl][k];
            const int32_t cl = s_wtl[tl][k];
            below_s += (k < wave) ? cs : 0;
            tot_s   += cs;
            below_m += (k < wave) ? cm : 0;
            tot_m   += cm;
            below_l += (k < wave) ? cl : 0;
            tot_l   += cl;
        }
        if (e <= n_expert) {
            s_cs[e] = carry_s + (uint32_t)(below_s + xs - vs);
            s_cm[e] = carry_m + (uint32_t)(below_m + xm - vm);
            s_cl[e] = carry_l + (uint32_t)(below_l + xl - vl);
        }
        carry_s += (uint32_t)tot_s;
        carry_m += (uint32_t)tot_m;
        carry_l += (uint32_t)tot_l;
    }
    if (tid == 0u) {
        map[0] = carry_s;
        map[1] = carry_m;
        map[2] = carry_l;
        map[3] = 0u;
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < kTiles; ++i) {
        const uint32_t e = tid + i * NT;
        if (e >= n_expert) continue;
        const uint32_t run = (uint32_t)(hi[i] - lo[i]);
        if (run == 0u) continue;
        const uint32_t full = run >> 7;
        const uint32_t rem  = run & 127u;
        uint32_t ol = s_cl[e];
        for (uint32_t b = 0u; b < full; ++b, ++ol) {
            if (ol < cap) {
                const uint32_t idx = 4u + 2u * (cap - 1u - ol);
                map[idx]      = e;
                map[idx + 1u] = (uint32_t)lo[i] + (b << 7);
            }
        }
        if (rem > 32u) {
            if (ol < cap) {
                const uint32_t idx = 4u + 2u * (cap - 1u - ol);
                map[idx]      = e;
                map[idx + 1u] = (uint32_t)lo[i] + (full << 7);
            }
        } else if (rem > 16u) {
            const uint32_t om = carry_s + s_cm[e];
            if (om < cap) {
                const uint32_t idx = 4u + 2u * om;
                map[idx]      = e;
                map[idx + 1u] = (uint32_t)lo[i] + (full << 7);
            }
        } else if (rem > 0u) {
            const uint32_t os = s_cs[e];
            if (os < cap) {
                const uint32_t idx = 4u + 2u * os;
                map[idx]      = e;
                map[idx + 1u] = (uint32_t)lo[i] + (full << 7);
            }
        }
    }
    const uint32_t tail = (!skip_tail && T > live) ? ((T - live + 127u) >> 7) : 0u;
    const uint32_t ol0 = s_cl[n_expert];
    for (uint32_t b = tid; b < tail; b += NT) {
        const uint32_t ol = ol0 + b;
        if (ol < cap) {
            const uint32_t idx = 4u + 2u * (cap - 1u - ol);
            map[idx]      = kTail;
            map[idx + 1u] = live + (b << 7);
        }
    }
}

/* 16x128x128 short-run prefill kernel for nrows <= 16: 2M x 4N waves (all 8 waves active for
 * nrows > 8, 4 waves active for nrows <= 8; every wave decodes 16 weight cols into sW). */
template <class F, bool CompleteRun = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void moe_iqr_pf_i8_16_kernel(R2D_MOEIQR_PARAMS) {
    using D = Dec<F>;
    static_assert(D::MAD && F::SC == kRowF32 && F::LRB == 0,
                  "moe_iqr_pf_i8_16_kernel requires TrellisMad with kRowF32");
    typedef unsigned int v4u __attribute__((ext_vector_type(4)));
    typedef unsigned int v2u __attribute__((ext_vector_type(2)));
    typedef __attribute__((address_space(1))) const v4u* iqr_g4;
    typedef __attribute__((address_space(1))) v2u* iqr_gu2w;

    const uint32_t mb = blockIdx.y;
    const uint32_t cnt_s = map[0];
    if (mb >= cnt_s) return;
    const uint32_t ycol0 = blockIdx.x * 128u;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const bool vec_y = ((y_ld & 3u) == 0u) && ((((uintptr_t)Y) & 7u) == 0u);

    auto zero_rows = [&](uint32_t ra, uint32_t rb) {
        if (vec_y) {
            const uint32_t c = (tid & 31u) * 4u;
            for (uint32_t r = ra + (tid >> 5); r < rb; r += 8u)
                *(iqr_gu2w)(Y + (size_t)r * y_ld + ycol0 + c) = v2u{ 0u, 0u };
        } else {
            for (uint32_t x = tid; x < (rb - ra) * 128u; x += 256u)
                Y[(size_t)(ra + (x >> 7)) * y_ld + ycol0 + (x & 127u)] = 0;
        }
    };

    const uint32_t e  = (uint32_t)__builtin_amdgcn_readfirstlane((int)map[4u + 2u * mb]);
    const uint32_t rs = (uint32_t)__builtin_amdgcn_readfirstlane((int)map[5u + 2u * mb]);
    const uint32_t oe = (uint32_t)__builtin_amdgcn_readfirstlane(off[e + 1u]);
    uint32_t re = oe < T ? oe : T;
    if (re > rs + 16u) re = rs + 16u;
    if (re <= rs) return;
    const uint32_t nrows = re - rs;

    const uint32_t a_sorted = mode & 1u, cshift = (mode >> 1) & 3u, ash = (mode >> 3) & 1u;
    const uint32_t cls = e & ((1u << cshift) - 1u);
    const IqrCls& C = cls == 0u ? c_0 : cls == 1u ? c_1 : cls == 2u ? c_2 : c_3;
    const uint32_t fc = C.fc, ft = fy / 16u;
    const uint32_t ty0 = blockIdx.x * 8u;
    const uint32_t part = inv_ft ? __umulhi(ty0, inv_ft) : 0u;
    const uint32_t tin0 = ty0 - part * ft;
    const uint32_t j0 = tin0 * 16u;
    if (!CompleteRun && j0 >= fc) {
        zero_rows(rs, re);
        return;
    }

    __shared__ __attribute__((aligned(16))) uint32_t sA[32][16];
    __shared__ __attribute__((aligned(16))) uint32_t sW[32][128];
    __shared__ __attribute__((aligned(16))) uint32_t sP[8][32][4];
    __shared__ int32_t s_tok[16];
    __shared__ float s_xs[16];

    Ctx c{};
    c.W = uniform((const uint8_t*)C.w[e >> cshift]);
    c.S = uniform((const uint8_t*)C.s[e >> cshift]);
    c.tab = nullptr;
    c.N = C.n;
    c.nkb = C.k / kBlock;
    c.run_tiles = CompleteRun ? 16u : run_tiles;

    constexpr Form ff{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
    const uint32_t R2D_IQR_GADDR* ab = r2d_gptr<uint32_t>(c.W + aux_off(ff, c.N, (int64_t)c.nkb * 128));
    const uint32_t A_mad = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[0]);
    const uint32_t B_mad = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[1]);
    const uint32_t m3f   = r2d_mask_3f();
    const float R2D_IQR_GADDR* cf = r2d_gptr<float>(c.S + cf_off(ff, c.N, (int64_t)c.nkb * 128));
    const float* cf_u = uniform(cf);

    const uint32_t wm = wave >> 2, wn = wave & 3u;
    const uint32_t ty = lane >> 3, tx = lane & 7u;
    const bool w_act = (wm * 8u < nrows);
    const uint32_t rt = part * (fc / 16u) + tin0 + wave;
    const bool w_live = CompleteRun || (j0 + wave * 16u) < fc;
    const bool sp_ok = !CompleteRun && (c.run_tiles == 8u) && (((fc / 16u) & 7u) == 0u) && ((tin0 & 7u) == 0u);

    if (tid < 16u) {
        int32_t tk = -1;
        if (tid < nrows) {
            const int32_t f = a_sorted ? (int32_t)(rs + tid) : sorted[rs + tid];
            tk = a_sorted ? f : (f < 0 ? -1 : (int32_t)slot_token((uint32_t)f, inv_k));
        }
        s_tok[tid] = tk;
    }
    typename D::Raw cur{};
    if (c.nkb > 0u) {
        if (sp_ok) {
            D::fetch_d(c, rt, 0u, lane, w_live, cur.d);
            *(v4u*)&sP[wave][lane][0] = v4u{ cur.d[D::pdw(0)], cur.d[D::pdw(1)],
                                             cur.d[D::pdw(2)], cur.d[D::pdw(3)] };
        } else {
            cur = D::fetch(c, rt, 0u, lane, w_live);
        }
    }
    lds_barrier();

    const uint32_t arow = tid >> 3, aseg = tid & 7u;
    const uint32_t ax = arow ^ (aseg << 1), ak = aseg * 4u;
    const int32_t atk = (tid < 128u) ? s_tok[arow] : -1;
    const bool aok = (atk >= 0);
    const int8_t* asrc = X + (size_t)(aok ? atk : 0) * x_ld + aseg * 16u;

    const bool aok_t = (tid < 16u) && (s_tok[tid] >= 0);
    const float* astp = XS + (size_t)(aok_t ? s_tok[tid] : 0) * xs_ld;

    float out[2][4], corr[2];
#pragma unroll
    for (uint32_t r = 0; r < 2u; ++r) {
        corr[r] = 0.0f;
#pragma unroll
        for (uint32_t cc = 0; cc < 4u; ++cc) out[r][cc] = 0.0f;
    }
    uint32_t nflush = 0;

    v4u a_pre = (aok && c.nkb > 0u) ? *(iqr_g4)(asrc) : v4u{ 0u, 0u, 0u, 0u };
    float xs_pre = (aok_t && c.nkb > 0u) ? astp[0] : 0.0f;

    for (uint32_t kb = 0; kb < c.nkb; ++kb) {
        if (kb > 0u) {
            if (sp_ok) {
                *(v4u*)&sP[wave][lane][0] = v4u{ cur.d[D::pdw(0)], cur.d[D::pdw(1)],
                                                 cur.d[D::pdw(2)], cur.d[D::pdw(3)] };
            }
            lds_barrier();
        }
        if (sp_ok) {
            const v4u pv = *(const v4u*)&sP[(wave + 7u) & 7u][lane][0];
            cur.p[0] = pv[0]; cur.p[1] = pv[1]; cur.p[2] = pv[2]; cur.p[3] = pv[3];
        }
        const uint32_t xorb_w = (lane & 7u) << 2;
        if (w_live) {
            uint32_t cw[4][D::NW], mw[4][D::NW];
            D::columns(cur, cw);
            D::mids(cw, mw);
#pragma unroll
            for (uint32_t g = 0; g < 4u; ++g) {
                uint32_t w4[4];
#pragma unroll
                for (uint32_t u = 0; u < 4u; ++u) {
                    const uint32_t q = 4u * g + u;
                    uint32_t v[4];
#pragma unroll
                    for (uint32_t ec = 0; ec < 4u; ++ec) {
                        const uint32_t st = D::state(cw, mw, q, ec);
                        const uint32_t h = r2d_mad_u24_ss(st, A_mad, B_mad) & m3f;
                        v[ec] = (uint32_t)r2d_udot4((int)h, 0x01010101, -126);
                    }
                    w4[3u - u] = pack4(pack2(v[0], v[1]), pack2(v[2], v[3]));
                }
                const uint32_t r0_w = wave * 16u + (12u - 4u * g);
                *(v4u*)&sW[lane][r0_w ^ xorb_w] = v4u{ w4[0], w4[1], w4[2], w4[3] };
            }
        } else {
#pragma unroll
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t r0_w = wave * 16u + (12u - 4u * g);
                *(v4u*)&sW[lane][r0_w ^ xorb_w] = v4u{ 0u, 0u, 0u, 0u };
            }
        }
        if (tid < 128u) {
            sA[ak + 0u][ax] = a_pre[0]; sA[ak + 1u][ax] = a_pre[1];
            sA[ak + 2u][ax] = a_pre[2]; sA[ak + 3u][ax] = a_pre[3];
        }
        if (tid < 16u) s_xs[tid] = xs_pre;
        lds_barrier();

        const float fb = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__float_as_int(cf_u[kb])));
        if (kb + 1u < c.nkb) {
            const uint32_t kbn = kb + 1u;
            if (sp_ok) {
                D::fetch_d(c, rt, kbn, lane, w_live, cur.d);
            } else {
                cur = D::fetch(c, rt, kbn, lane, w_live);
            }
            if (aok) a_pre = *(iqr_g4)(asrc + kbn * 128u);
            if (aok_t) xs_pre = astp[kbn >> ash];
        }

        if (w_act) {
            int acc[2][4];
#pragma unroll
            for (uint32_t r = 0; r < 2u; ++r)
#pragma unroll
                for (uint32_t cc = 0; cc < 4u; ++cc) acc[r][cc] = kRbBias;
            const uint32_t abase = wm * 8u + ty * 2u;
            const uint32_t bbase = wn * 32u + tx * 4u;
            auto mma16 = [&](const v2u& av, const v4u& b0) {
#pragma unroll
                for (uint32_t r = 0; r < 2u; ++r)
#pragma unroll
                    for (uint32_t cc = 0; cc < 4u; ++cc)
                        acc[r][cc] = r2d_sdot4((int)av[r], (int)b0[cc], acc[r][cc]);
            };
            v2u av0 = *(const v2u*)&sA[0u][abase];
            v4u b00 = *(const v4u*)&sW[0u][bbase];
#pragma unroll 1
            for (uint32_t kp = 0u; kp < 32u; kp += 2u) {
                const uint32_t kp1 = kp + 1u;
                const uint32_t xora1 = (kp1 & 28u) >> 1, xorb1 = (kp1 & 7u) << 2;
                const v2u av1 = *(const v2u*)&sA[kp1][abase ^ xora1];
                const v4u b01 = *(const v4u*)&sW[kp1][bbase ^ xorb1];
                mma16(av0, b00);
                if (kp1 + 1u < 32u) {
                    const uint32_t kp2 = kp1 + 1u;
                    const uint32_t xora2 = (kp2 & 28u) >> 1, xorb2 = (kp2 & 7u) << 2;
                    av0 = *(const v2u*)&sA[kp2][abase ^ xora2];
                    b00 = *(const v4u*)&sW[kp2][bbase ^ xorb2];
                }
                mma16(av1, b01);
            }
            const uint32_t rbase = wm * 8u + ty * 2u;
#pragma unroll
            for (uint32_t r = 0; r < 2u; ++r) {
                const float sb = fb * s_xs[rbase + r];
                corr[r] += sb;
#pragma unroll
                for (uint32_t cc = 0; cc < 4u; ++cc)
                    out[r][cc] = __builtin_fmaf(__int_as_float(acc[r][cc]), sb, out[r][cc]);
            }
            if (++nflush == kRbFlush) {
#pragma unroll
                for (uint32_t r = 0; r < 2u; ++r) {
#pragma unroll
                    for (uint32_t cc = 0; cc < 4u; ++cc)
                        out[r][cc] = __builtin_fmaf(-kRbBiasF, corr[r], out[r][cc]);
                    corr[r] = 0.0f;
                }
                nflush = 0;
            }
        }
    }

    if (w_act) {
        const uint32_t rbase = wm * 8u + ty * 2u;
        const uint32_t c0 = wn * 32u + tx * 4u;
        const uint32_t wn0 = part * fc + j0;
        const bool ok0 = (j0 + c0) < fc;
        float rsc[4];
#pragma unroll
        for (uint32_t cc = 0; cc < 4u; ++cc)
            rsc[cc] = ok0 ? row_scale<F>(c, wn0 + c0 + cc) : 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 2u; ++r)
#pragma unroll
            for (uint32_t cc = 0; cc < 4u; ++cc)
                out[r][cc] = __builtin_fmaf(-kRbBiasF, corr[r], out[r][cc]);

        if (vec_y && (wm * 8u + 8u <= nrows)) {
#pragma unroll
            for (uint32_t r = 0; r < 2u; ++r) {
                const bool row_ok = (s_tok[rbase + r] >= 0);
                float v[4];
#pragma unroll
                for (uint32_t cc = 0; cc < 4u; ++cc) v[cc] = row_ok ? out[r][cc] * rsc[cc] : 0.0f;
                uint16_t* yp = Y + (size_t)(rs + rbase + r) * y_ld + ycol0;
                *(iqr_gu2w)(yp + c0) = v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
            }
        } else if (vec_y) {
#pragma unroll
            for (uint32_t r = 0; r < 2u; ++r) {
                const uint32_t rr = rbase + r;
                if (rr < nrows) {
                    const bool row_ok = (s_tok[rr] >= 0);
                    float v[4];
#pragma unroll
                    for (uint32_t cc = 0; cc < 4u; ++cc) v[cc] = row_ok ? out[r][cc] * rsc[cc] : 0.0f;
                    uint16_t* yp = Y + (size_t)(rs + rr) * y_ld + ycol0;
                    *(iqr_gu2w)(yp + c0) = v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
                }
            }
        } else {
#pragma unroll
            for (uint32_t r = 0; r < 2u; ++r) {
                const uint32_t rr = rbase + r;
                if (rr >= nrows) break;
                const bool row_ok = (s_tok[rr] >= 0);
                uint16_t* yp = Y + (size_t)(rs + rr) * y_ld + ycol0;
#pragma unroll
                for (uint32_t cc = 0; cc < 4u; ++cc)
                    yp[c0 + cc] = f32_to_bf16(row_ok ? out[r][cc] * rsc[cc] : 0.0f);
            }
        }
    }
}

/* 32x128x128 medium-run prefill kernel for 17 <= nrows <= 32: 4M x 2N waves (4x4 thread tile,
 * every wave decodes 16 weight cols into sW). */
template <class F, bool CompleteRun = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void moe_iqr_pf_i8_32_kernel(R2D_MOEIQR_PARAMS) {
    using D = Dec<F>;
    static_assert(D::MAD && F::SC == kRowF32 && F::LRB == 0,
                  "moe_iqr_pf_i8_32_kernel requires TrellisMad with kRowF32");
    typedef unsigned int v4u __attribute__((ext_vector_type(4)));
    typedef unsigned int v2u __attribute__((ext_vector_type(2)));
    typedef __attribute__((address_space(1))) const v4u* iqr_g4;
    typedef __attribute__((address_space(1))) v2u* iqr_gu2w;

    const uint32_t mb = blockIdx.y;
    const uint32_t cnt_s = map[0];
    const uint32_t cnt_m = map[1];
    if (mb >= cnt_m) return;
    const uint32_t ycol0 = blockIdx.x * 128u;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const bool vec_y = ((y_ld & 3u) == 0u) && ((((uintptr_t)Y) & 7u) == 0u);

    auto zero_rows = [&](uint32_t ra, uint32_t rb) {
        if (vec_y) {
            const uint32_t c = (tid & 31u) * 4u;
            for (uint32_t r = ra + (tid >> 5); r < rb; r += 8u)
                *(iqr_gu2w)(Y + (size_t)r * y_ld + ycol0 + c) = v2u{ 0u, 0u };
        } else {
            for (uint32_t x = tid; x < (rb - ra) * 128u; x += 256u)
                Y[(size_t)(ra + (x >> 7)) * y_ld + ycol0 + (x & 127u)] = 0;
        }
    };

    const uint32_t slot = cnt_s + mb;
    const uint32_t e  = (uint32_t)__builtin_amdgcn_readfirstlane((int)map[4u + 2u * slot]);
    const uint32_t rs = (uint32_t)__builtin_amdgcn_readfirstlane((int)map[5u + 2u * slot]);
    const uint32_t oe = (uint32_t)__builtin_amdgcn_readfirstlane(off[e + 1u]);
    uint32_t re = oe < T ? oe : T;
    if (re > rs + 32u) re = rs + 32u;
    if (re <= rs) return;
    const uint32_t nrows = re - rs;

    const uint32_t a_sorted = mode & 1u, cshift = (mode >> 1) & 3u, ash = (mode >> 3) & 1u;
    const uint32_t cls = e & ((1u << cshift) - 1u);
    const IqrCls& C = cls == 0u ? c_0 : cls == 1u ? c_1 : cls == 2u ? c_2 : c_3;
    const uint32_t fc = C.fc, ft = fy / 16u;
    const uint32_t ty0 = blockIdx.x * 8u;
    const uint32_t part = inv_ft ? __umulhi(ty0, inv_ft) : 0u;
    const uint32_t tin0 = ty0 - part * ft;
    const uint32_t j0 = tin0 * 16u;
    if (!CompleteRun && j0 >= fc) {
        zero_rows(rs, re);
        return;
    }

    __shared__ __attribute__((aligned(16))) uint32_t sA[32][32];
    __shared__ __attribute__((aligned(16))) uint32_t sW[32][128];
    __shared__ __attribute__((aligned(16))) uint32_t sP[8][32][4];
    __shared__ int32_t s_tok[32];
    __shared__ float s_xs[32];

    Ctx c{};
    c.W = uniform((const uint8_t*)C.w[e >> cshift]);
    c.S = uniform((const uint8_t*)C.s[e >> cshift]);
    c.tab = nullptr;
    c.N = C.n;
    c.nkb = C.k / kBlock;
    c.run_tiles = CompleteRun ? 16u : run_tiles;

    constexpr Form ff{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
    const uint32_t R2D_IQR_GADDR* ab = r2d_gptr<uint32_t>(c.W + aux_off(ff, c.N, (int64_t)c.nkb * 128));
    const uint32_t A_mad = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[0]);
    const uint32_t B_mad = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[1]);
    const uint32_t m3f   = r2d_mask_3f();
    const float R2D_IQR_GADDR* cf = r2d_gptr<float>(c.S + cf_off(ff, c.N, (int64_t)c.nkb * 128));
    const float* cf_u = uniform(cf);

    const uint32_t wm = wave >> 1, wn = wave & 1u;
    const uint32_t ty = lane >> 4, tx = lane & 15u;
    const bool w_act = (wm * 8u < nrows);
    const uint32_t rt = part * (fc / 16u) + tin0 + wave;
    const bool w_live = CompleteRun || (j0 + wave * 16u) < fc;
    const bool sp_ok = !CompleteRun && (c.run_tiles == 8u) && (((fc / 16u) & 7u) == 0u) && ((tin0 & 7u) == 0u);

    if (tid < 32u) {
        int32_t tk = -1;
        if (tid < nrows) {
            const int32_t f = a_sorted ? (int32_t)(rs + tid) : sorted[rs + tid];
            tk = a_sorted ? f : (f < 0 ? -1 : (int32_t)slot_token((uint32_t)f, inv_k));
        }
        s_tok[tid] = tk;
    }
    typename D::Raw cur{};
    if (c.nkb > 0u) {
        if (sp_ok) {
            D::fetch_d(c, rt, 0u, lane, w_live, cur.d);
            *(v4u*)&sP[wave][lane][0] = v4u{ cur.d[D::pdw(0)], cur.d[D::pdw(1)],
                                             cur.d[D::pdw(2)], cur.d[D::pdw(3)] };
        } else {
            cur = D::fetch(c, rt, 0u, lane, w_live);
        }
    }
    lds_barrier();

    const uint32_t arow = tid >> 3, aseg = tid & 7u;
    const uint32_t ax = arow ^ (aseg << 2), ak = aseg * 4u;
    const int32_t atk = s_tok[arow];
    const bool aok = (atk >= 0);
    const int8_t* asrc = X + (size_t)(aok ? atk : 0) * x_ld + aseg * 16u;

    const bool aok_t = (tid < 32u) && (s_tok[tid] >= 0);
    const float* astp = XS + (size_t)(aok_t ? s_tok[tid] : 0) * xs_ld;

    float out[4][4], corr[4];
#pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
        corr[r] = 0.0f;
#pragma unroll
        for (uint32_t cc = 0; cc < 4u; ++cc) out[r][cc] = 0.0f;
    }
    uint32_t nflush = 0;

    v4u a_pre = (aok && c.nkb > 0u) ? *(iqr_g4)(asrc) : v4u{ 0u, 0u, 0u, 0u };
    float xs_pre = (tid < 32u && aok_t && c.nkb > 0u) ? astp[0] : 0.0f;

    for (uint32_t kb = 0; kb < c.nkb; ++kb) {
        if (kb > 0u) {
            if (sp_ok) {
                *(v4u*)&sP[wave][lane][0] = v4u{ cur.d[D::pdw(0)], cur.d[D::pdw(1)],
                                                 cur.d[D::pdw(2)], cur.d[D::pdw(3)] };
            }
            lds_barrier();
        }
        if (sp_ok) {
            const v4u pv = *(const v4u*)&sP[(wave + 7u) & 7u][lane][0];
            cur.p[0] = pv[0]; cur.p[1] = pv[1]; cur.p[2] = pv[2]; cur.p[3] = pv[3];
        }
        const uint32_t xorb_w = (lane & 7u) << 2;
        if (w_live) {
            uint32_t cw[4][D::NW], mw[4][D::NW];
            D::columns(cur, cw);
            D::mids(cw, mw);
#pragma unroll
            for (uint32_t g = 0; g < 4u; ++g) {
                uint32_t w4[4];
#pragma unroll
                for (uint32_t u = 0; u < 4u; ++u) {
                    const uint32_t q = 4u * g + u;
                    uint32_t v[4];
#pragma unroll
                    for (uint32_t ec = 0; ec < 4u; ++ec) {
                        const uint32_t st = D::state(cw, mw, q, ec);
                        const uint32_t h = r2d_mad_u24_ss(st, A_mad, B_mad) & m3f;
                        v[ec] = (uint32_t)r2d_udot4((int)h, 0x01010101, -126);
                    }
                    w4[3u - u] = pack4(pack2(v[0], v[1]), pack2(v[2], v[3]));
                }
                const uint32_t r0_w = wave * 16u + (12u - 4u * g);
                *(v4u*)&sW[lane][r0_w ^ xorb_w] = v4u{ w4[0], w4[1], w4[2], w4[3] };
            }
        } else {
#pragma unroll
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t r0_w = wave * 16u + (12u - 4u * g);
                *(v4u*)&sW[lane][r0_w ^ xorb_w] = v4u{ 0u, 0u, 0u, 0u };
            }
        }
        sA[ak + 0u][ax] = a_pre[0]; sA[ak + 1u][ax] = a_pre[1];
        sA[ak + 2u][ax] = a_pre[2]; sA[ak + 3u][ax] = a_pre[3];
        if (tid < 32u) s_xs[tid] = xs_pre;
        lds_barrier();

        const float fb = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__float_as_int(cf_u[kb])));
        if (kb + 1u < c.nkb) {
            const uint32_t kbn = kb + 1u;
            if (sp_ok) {
                D::fetch_d(c, rt, kbn, lane, w_live, cur.d);
            } else {
                cur = D::fetch(c, rt, kbn, lane, w_live);
            }
            if (aok) a_pre = *(iqr_g4)(asrc + kbn * 128u);
            if (tid < 32u && aok_t) xs_pre = astp[kbn >> ash];
        }

        if (w_act) {
            int acc[4][4];
#pragma unroll
            for (uint32_t r = 0; r < 4u; ++r)
#pragma unroll
                for (uint32_t cc = 0; cc < 4u; ++cc) acc[r][cc] = kRbBias;
            const uint32_t abase = wm * 8u + ty * 4u;
            const uint32_t bbase = wn * 64u + tx * 4u;
            auto mma32 = [&](const v4u& av, const v4u& bv) {
#pragma unroll
                for (uint32_t r = 0; r < 4u; ++r)
#pragma unroll
                    for (uint32_t cc = 0; cc < 4u; ++cc)
                        acc[r][cc] = r2d_sdot4((int)av[r], (int)bv[cc], acc[r][cc]);
            };
            v4u av0 = *(const v4u*)&sA[0u][abase];
            v4u bv0 = *(const v4u*)&sW[0u][bbase];
#pragma unroll 1
            for (uint32_t kp = 0u; kp < 32u; kp += 2u) {
                const uint32_t kp1 = kp + 1u;
                const uint32_t xora1 = kp1 & 28u, xorb1 = (kp1 & 7u) << 2;
                const v4u av1 = *(const v4u*)&sA[kp1][abase ^ xora1];
                const v4u bv1 = *(const v4u*)&sW[kp1][bbase ^ xorb1];
                mma32(av0, bv0);
                if (kp1 + 1u < 32u) {
                    const uint32_t kp2 = kp1 + 1u;
                    const uint32_t xora2 = kp2 & 28u, xorb2 = (kp2 & 7u) << 2;
                    av0 = *(const v4u*)&sA[kp2][abase ^ xora2];
                    bv0 = *(const v4u*)&sW[kp2][bbase ^ xorb2];
                }
                mma32(av1, bv1);
            }

            const uint32_t rbase = wm * 8u + ty * 4u;
#pragma unroll
            for (uint32_t r = 0; r < 4u; ++r) {
                const float sb = fb * s_xs[rbase + r];
                corr[r] += sb;
#pragma unroll
                for (uint32_t cc = 0; cc < 4u; ++cc)
                    out[r][cc] = __builtin_fmaf(__int_as_float(acc[r][cc]), sb, out[r][cc]);
            }
            if (++nflush == kRbFlush) {
#pragma unroll
                for (uint32_t r = 0; r < 4u; ++r) {
#pragma unroll
                    for (uint32_t cc = 0; cc < 4u; ++cc)
                        out[r][cc] = __builtin_fmaf(-kRbBiasF, corr[r], out[r][cc]);
                    corr[r] = 0.0f;
                }
                nflush = 0;
            }
        }
    }

    if (w_act) {
        const uint32_t rbase = wm * 8u + ty * 4u;
        const uint32_t c0 = wn * 64u + tx * 4u;
        const uint32_t wn0 = part * fc + j0;
        const bool ok0 = (j0 + c0) < fc;
        float rsc[4];
#pragma unroll
        for (uint32_t cc = 0; cc < 4u; ++cc)
            rsc[cc] = ok0 ? row_scale<F>(c, wn0 + c0 + cc) : 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < 4u; ++r)
#pragma unroll
            for (uint32_t cc = 0; cc < 4u; ++cc)
                out[r][cc] = __builtin_fmaf(-kRbBiasF, corr[r], out[r][cc]);

        if (vec_y && (wm * 8u + 8u <= nrows)) {
#pragma unroll
            for (uint32_t r = 0; r < 4u; ++r) {
                const bool row_ok = (s_tok[rbase + r] >= 0);
                float v[4];
#pragma unroll
                for (uint32_t cc = 0; cc < 4u; ++cc) v[cc] = row_ok ? out[r][cc] * rsc[cc] : 0.0f;
                uint16_t* yp = Y + (size_t)(rs + rbase + r) * y_ld + ycol0;
                *(iqr_gu2w)(yp + c0) = v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
            }
        } else if (vec_y) {
#pragma unroll
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint32_t rr = rbase + r;
                if (rr < nrows) {
                    const bool row_ok = (s_tok[rr] >= 0);
                    float v[4];
#pragma unroll
                    for (uint32_t cc = 0; cc < 4u; ++cc) v[cc] = row_ok ? out[r][cc] * rsc[cc] : 0.0f;
                    uint16_t* yp = Y + (size_t)(rs + rr) * y_ld + ycol0;
                    *(iqr_gu2w)(yp + c0) = v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
                }
            }
        } else {
#pragma unroll
            for (uint32_t r = 0; r < 4u; ++r) {
                const uint32_t rr = rbase + r;
                if (rr >= nrows) break;
                const bool row_ok = (s_tok[rr] >= 0);
                uint16_t* yp = Y + (size_t)(rs + rr) * y_ld + ycol0;
#pragma unroll
                for (uint32_t cc = 0; cc < 4u; ++cc)
                    yp[c0 + cc] = f32_to_bf16(row_ok ? out[r][cc] * rsc[cc] : 0.0f);
            }
        }
    }
}

/* Full-rate V620 (gfx1030) v_dot4c_i32_i8 run-aligned prefill kernel for IQR TrellisMad+kRowF32:
 * 128x128x128 tile (sA[2][32][64], s_tok[128], s_xs[128], ~37,888 B LDS), 256 threads (8x1 waves),
 * amdgpu_waves_per_eu(4, 6), inline 4-row MAD decode straight to sW[32][128],
 * transposed grid (N/128, gx) for L2 activation reuse, wait-free vectorized uint2 stores. */
template <class F, bool CompleteRun = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 6)))
void moe_iqr_pf_i8_kernel(R2D_MOEIQR_PARAMS, uint32_t map_cap) {
    using D = Dec<F>;
    static_assert(D::MAD && F::SC == kRowF32 && F::LRB == 0,
                  "moe_iqr_pf_i8_kernel requires TrellisMad with kRowF32");
    typedef unsigned int v4u __attribute__((ext_vector_type(4)));
    typedef unsigned int v2u __attribute__((ext_vector_type(2)));
    typedef __attribute__((address_space(1))) const v4u* iqr_g4;
    typedef __attribute__((address_space(1))) v2u* iqr_gu2w;

    const uint32_t mb = blockIdx.y;
    const uint32_t cnt_l = map[2];
    if (mb >= cnt_l) return;
    const uint32_t ycol0 = blockIdx.x * 128u;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const bool vec_y = ((y_ld & 3u) == 0u) && ((((uintptr_t)Y) & 7u) == 0u);

    auto zero_rows = [&](uint32_t ra, uint32_t rb) {
        if (vec_y) {
            const uint32_t c = (tid & 31u) * 4u;
            for (uint32_t r = ra + (tid >> 5); r < rb; r += 8u)
                *(iqr_gu2w)(Y + (size_t)r * y_ld + ycol0 + c) = v2u{ 0u, 0u };
        } else {
            for (uint32_t x = tid; x < (rb - ra) * 128u; x += 256u)
                Y[(size_t)(ra + (x >> 7)) * y_ld + ycol0 + (x & 127u)] = 0;
        }
    };

    const uint32_t slot = map_cap - 1u - mb;
    const uint32_t e  = (uint32_t)__builtin_amdgcn_readfirstlane((int)map[4u + 2u * slot]);
    const uint32_t rs = (uint32_t)__builtin_amdgcn_readfirstlane((int)map[5u + 2u * slot]);
    if (e == kTail) {
        zero_rows(rs, rs + 128u < T ? rs + 128u : T);
        return;
    }
    const uint32_t oe = (uint32_t)__builtin_amdgcn_readfirstlane(off[e + 1u]);
    uint32_t re = oe < T ? oe : T;
    if (re > rs + 128u) re = rs + 128u;
    if (re <= rs) return;
    const uint32_t nrows = re - rs;

    const uint32_t a_sorted = mode & 1u, cshift = (mode >> 1) & 3u, ash = (mode >> 3) & 1u;
    const uint32_t cls = e & ((1u << cshift) - 1u);
    const IqrCls& C = cls == 0u ? c_0 : cls == 1u ? c_1 : cls == 2u ? c_2 : c_3;
    const uint32_t fc = C.fc, ft = fy / 16u;
    const uint32_t ty0 = blockIdx.x * 8u;
    const uint32_t part = inv_ft ? __umulhi(ty0, inv_ft) : 0u;
    const uint32_t tin0 = ty0 - part * ft;
    const uint32_t j0 = tin0 * 16u;
    if (!CompleteRun && j0 >= fc) {
        zero_rows(rs, re);
        return;
    }

    __shared__ __attribute__((aligned(16))) uint32_t sA[2][32][64];
    __shared__ __attribute__((aligned(16))) uint32_t sW[32][128];
    __shared__ __attribute__((aligned(16))) uint32_t sP[8][32][4];
    __shared__ int32_t s_tok[128];
    __shared__ float s_xs[128];

    Ctx c{};
    c.W = uniform((const uint8_t*)C.w[e >> cshift]);
    c.S = uniform((const uint8_t*)C.s[e >> cshift]);
    c.tab = nullptr;
    c.N = C.n;
    c.nkb = C.k / kBlock;
    c.run_tiles = CompleteRun ? 16u : run_tiles;

    constexpr Form ff{ F::KIND, F::B, F::LV, F::L, F::LRB, F::SC, 0 };
    const uint32_t R2D_IQR_GADDR* ab = r2d_gptr<uint32_t>(c.W + aux_off(ff, c.N, (int64_t)c.nkb * 128));
    const uint32_t A_mad = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[0]);
    const uint32_t B_mad = (uint32_t)__builtin_amdgcn_readfirstlane((int)ab[1]);
    const uint32_t m3f   = r2d_mask_3f();
    const float R2D_IQR_GADDR* cf = r2d_gptr<float>(c.S + cf_off(ff, c.N, (int64_t)c.nkb * 128));
    const float* cf_u = uniform(cf);

    const uint32_t wm = wave, ty = lane >> 4, tx = lane & 15u;
    const bool has_hi = (nrows > 64u);
    const bool w_act0 = (wm * 8u < nrows);
    const bool w_act1 = (64u + wm * 8u < nrows);
    const uint32_t rt = part * (fc / 16u) + tin0 + wave;
    const bool w_live = CompleteRun || (j0 + wave * 16u) < fc;
    const bool sp_ok = !CompleteRun && (c.run_tiles == 8u) && (((fc / 16u) & 7u) == 0u) && ((tin0 & 7u) == 0u);

    if (tid < 128u) {
        int32_t tk = -1;
        if (tid < nrows) {
            const int32_t f = a_sorted ? (int32_t)(rs + tid) : sorted[rs + tid];
            tk = a_sorted ? f : (f < 0 ? -1 : (int32_t)slot_token((uint32_t)f, inv_k));
        }
        s_tok[tid] = tk;
    }
    typename D::Raw cur{};
    if (c.nkb > 0u) {
        if (sp_ok) {
            D::fetch_d(c, rt, 0u, lane, w_live, cur.d);
            *(v4u*)&sP[wave][lane][0] = v4u{ cur.d[D::pdw(0)], cur.d[D::pdw(1)],
                                             cur.d[D::pdw(2)], cur.d[D::pdw(3)] };
        } else {
            cur = D::fetch(c, rt, 0u, lane, w_live);
        }
    }
    lds_barrier();

    const uint32_t arow = tid >> 2, aseg = tid & 3u;
    const uint32_t ax = arow ^ (aseg << 3), ak = aseg * 8u;
    const int32_t atk0 = s_tok[arow];
    const bool aok0 = (atk0 >= 0);
    const int8_t* asrc0 = X + (size_t)(aok0 ? atk0 : 0) * x_ld + aseg * 32u;
    const int32_t atk1 = has_hi ? s_tok[arow + 64u] : -1;
    const bool aok1 = (atk1 >= 0);
    const int8_t* asrc1 = X + (size_t)(aok1 ? atk1 : 0) * x_ld + aseg * 32u;

    const bool aok_t = (tid < 128u) && (s_tok[tid] >= 0);
    const float* astp = XS + (size_t)(aok_t ? s_tok[tid] : 0) * xs_ld;

    float out0[4][8], corr0[4];
    float out1[4][8], corr1[4];
#pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
        corr0[r] = 0.0f;
        corr1[r] = 0.0f;
#pragma unroll
        for (uint32_t cc = 0; cc < 8u; ++cc) {
            out0[r][cc] = 0.0f;
            out1[r][cc] = 0.0f;
        }
    }
    uint32_t nflush = 0;

    for (uint32_t kb = 0; kb < c.nkb; ++kb) {
        if (kb > 0u) {
            if (sp_ok) {
                *(v4u*)&sP[wave][lane][0] = v4u{ cur.d[D::pdw(0)], cur.d[D::pdw(1)],
                                                 cur.d[D::pdw(2)], cur.d[D::pdw(3)] };
            }
            lds_barrier();
        }
        v4u a_loc0{ 0u, 0u, 0u, 0u }, a_loc1{ 0u, 0u, 0u, 0u };
        if (w_act0 && aok0) {
            const uint32_t koff = kb * 128u;
            a_loc0 = *(iqr_g4)(asrc0 + koff);
            a_loc1 = *(iqr_g4)(asrc0 + koff + 16u);
        }
        v4u a_hi0{ 0u, 0u, 0u, 0u }, a_hi1{ 0u, 0u, 0u, 0u };
        if (has_hi && w_act1 && aok1) {
            const uint32_t koff = kb * 128u;
            a_hi0 = *(iqr_g4)(asrc1 + koff);
            a_hi1 = *(iqr_g4)(asrc1 + koff + 16u);
        }
        const float xs_loc = (tid < 128u && aok_t) ? astp[kb >> ash] : 0.0f;
        if (sp_ok) {
            const v4u pv = *(const v4u*)&sP[(wave + 7u) & 7u][lane][0];
            cur.p[0] = pv[0]; cur.p[1] = pv[1]; cur.p[2] = pv[2]; cur.p[3] = pv[3];
        }
        const uint32_t xorb_w = (lane & 7u) << 2;
        if (w_live) {
            uint32_t cw[4][D::NW], mw[4][D::NW];
            D::columns(cur, cw);
            D::mids(cw, mw);
#pragma unroll
            for (uint32_t g = 0; g < 4u; ++g) {
                uint32_t w4[4];
#pragma unroll
                for (uint32_t u = 0; u < 4u; ++u) {
                    const uint32_t q = 4u * g + u;
                    uint32_t v[4];
#pragma unroll
                    for (uint32_t ec = 0; ec < 4u; ++ec) {
                        const uint32_t st = D::state(cw, mw, q, ec);
                        const uint32_t h = r2d_mad_u24_ss(st, A_mad, B_mad) & m3f;
                        v[ec] = (uint32_t)r2d_udot4((int)h, 0x01010101, -126);
                    }
                    w4[3u - u] = pack4(pack2(v[0], v[1]), pack2(v[2], v[3]));
                }
                const uint32_t r0_w = wave * 16u + (12u - 4u * g);
                *(v4u*)&sW[lane][r0_w ^ xorb_w] = v4u{ w4[0], w4[1], w4[2], w4[3] };
            }
        } else {
#pragma unroll
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint32_t r0_w = wave * 16u + (12u - 4u * g);
                *(v4u*)&sW[lane][r0_w ^ xorb_w] = v4u{ 0u, 0u, 0u, 0u };
            }
        }
        if (w_act0) {
            sA[0][ak + 0u][ax] = a_loc0[0]; sA[0][ak + 1u][ax] = a_loc0[1];
            sA[0][ak + 2u][ax] = a_loc0[2]; sA[0][ak + 3u][ax] = a_loc0[3];
            sA[0][ak + 4u][ax] = a_loc1[0]; sA[0][ak + 5u][ax] = a_loc1[1];
            sA[0][ak + 6u][ax] = a_loc1[2]; sA[0][ak + 7u][ax] = a_loc1[3];
        }
        if (has_hi && w_act1) {
            sA[1][ak + 0u][ax] = a_hi0[0]; sA[1][ak + 1u][ax] = a_hi0[1];
            sA[1][ak + 2u][ax] = a_hi0[2]; sA[1][ak + 3u][ax] = a_hi0[3];
            sA[1][ak + 4u][ax] = a_hi1[0]; sA[1][ak + 5u][ax] = a_hi1[1];
            sA[1][ak + 6u][ax] = a_hi1[2]; sA[1][ak + 7u][ax] = a_hi1[3];
        }
        if (tid < 128u) s_xs[tid] = xs_loc;
        lds_barrier();

        const float fb = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__float_as_int(cf_u[kb])));
        if (kb + 1u < c.nkb) {
            const uint32_t kbn = kb + 1u;
            if (sp_ok) {
                D::fetch_d(c, rt, kbn, lane, w_live, cur.d);
            } else {
                cur = D::fetch(c, rt, kbn, lane, w_live);
            }
        }

        const bool do_flush = (nflush + 1u == kRbFlush);
        const uint32_t a_row_base = wm * 8u + ty * 4u;
        const uint32_t w_col0 = tx * 4u;
        const uint32_t w_col1 = w_col0 + 64u;
        auto run_dot = [&](float (&out)[4][8], float (&corr)[4], uint32_t xs_off, uint32_t abuf) {
            int acc[4][8];
#pragma unroll
            for (uint32_t r = 0; r < 4u; ++r)
#pragma unroll
                for (uint32_t cc = 0; cc < 8u; ++cc) acc[r][cc] = kRbBias;
            auto mma_half = [&](const v4u& av, const v4u& bw, uint32_t coff) {
                const uint32_t au[4] = { av[0], av[1], av[2], av[3] };
                const uint32_t bu[4] = { bw[0], bw[1], bw[2], bw[3] };
#pragma unroll
                for (uint32_t r = 0; r < 4u; ++r)
#pragma unroll
                    for (uint32_t cc = 0; cc < 4u; ++cc)
                        acc[r][coff + cc] = r2d_sdot4((int)au[r], (int)bu[cc], acc[r][coff + cc]);
            };
#pragma unroll 1
            for (uint32_t kp = 0u; kp < 32u; ++kp) {
                const uint32_t xora = kp & 24u, xorb = (kp & 7u) << 2;
                const v4u av = *(const v4u*)&sA[abuf][kp][a_row_base ^ xora];
                const v4u b0 = *(const v4u*)&sW[kp][w_col0 ^ xorb];
                const v4u b1 = *(const v4u*)&sW[kp][w_col1 ^ xorb];
                mma_half(av, b0, 0u);
                mma_half(av, b1, 4u);
            }
#pragma unroll
            for (uint32_t r = 0; r < 4u; ++r) {
                const float sb = fb * s_xs[xs_off + a_row_base + r];
                corr[r] += sb;
#pragma unroll
                for (uint32_t cc = 0; cc < 8u; ++cc)
                    out[r][cc] = __builtin_fmaf(__int_as_float(acc[r][cc]), sb, out[r][cc]);
            }
            if (do_flush) {
#pragma unroll
                for (uint32_t r = 0; r < 4u; ++r) {
#pragma unroll
                    for (uint32_t cc = 0; cc < 8u; ++cc)
                        out[r][cc] = __builtin_fmaf(-kRbBiasF, corr[r], out[r][cc]);
                    corr[r] = 0.0f;
                }
            }
        };

        if (w_act0) run_dot(out0, corr0, 0u, 0u);
        if (has_hi && w_act1) run_dot(out1, corr1, 64u, 1u);
        nflush = do_flush ? 0u : (nflush + 1u);
    }

    if (w_act0) {
        const uint32_t rbase = wm * 8u + ty * 4u;
        const uint32_t c0 = tx * 4u, c1 = c0 + 64u;
        const uint32_t wn0 = part * fc + j0;
        const bool ok0 = (j0 + c0) < fc, ok1 = (j0 + c1) < fc;
        float rsc[8];
#pragma unroll
        for (uint32_t cc = 0; cc < 4u; ++cc) {
            rsc[cc]      = ok0 ? row_scale<F>(c, wn0 + c0 + cc) : 0.0f;
            rsc[cc + 4u] = ok1 ? row_scale<F>(c, wn0 + c1 + cc) : 0.0f;
        }
        auto store_half = [&](float (&out)[4][8], float (&corr)[4], uint32_t row_off) {
#pragma unroll
            for (uint32_t r = 0; r < 4u; ++r)
#pragma unroll
                for (uint32_t cc = 0; cc < 8u; ++cc)
                    out[r][cc] = __builtin_fmaf(-kRbBiasF, corr[r], out[r][cc]);

            if (vec_y && (row_off + wm * 8u + 8u <= nrows)) {
#pragma unroll
                for (uint32_t r = 0; r < 4u; ++r) {
                    const uint32_t rr = row_off + rbase + r;
                    const bool row_ok = (s_tok[rr] >= 0);
                    float v[8];
#pragma unroll
                    for (uint32_t cc = 0; cc < 8u; ++cc) v[cc] = row_ok ? out[r][cc] * rsc[cc] : 0.0f;
                    uint16_t* yp = Y + (size_t)(rs + rr) * y_ld + ycol0;
                    *(iqr_gu2w)(yp + c0) = v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
                    *(iqr_gu2w)(yp + c1) = v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
                }
            } else if (vec_y) {
#pragma unroll
                for (uint32_t r = 0; r < 4u; ++r) {
                    const uint32_t rr = row_off + rbase + r;
                    if (rr < nrows) {
                        const bool row_ok = (s_tok[rr] >= 0);
                        float v[8];
#pragma unroll
                        for (uint32_t cc = 0; cc < 8u; ++cc) v[cc] = row_ok ? out[r][cc] * rsc[cc] : 0.0f;
                        uint16_t* yp = Y + (size_t)(rs + rr) * y_ld + ycol0;
                        *(iqr_gu2w)(yp + c0) = v2u{ bf16x2_rne(v[0], v[1]), bf16x2_rne(v[2], v[3]) };
                        *(iqr_gu2w)(yp + c1) = v2u{ bf16x2_rne(v[4], v[5]), bf16x2_rne(v[6], v[7]) };
                    }
                }
            } else {
#pragma unroll
                for (uint32_t r = 0; r < 4u; ++r) {
                    const uint32_t rr = row_off + rbase + r;
                    if (rr >= nrows) break;
                    const bool row_ok = (s_tok[rr] >= 0);
                    uint16_t* yp = Y + (size_t)(rs + rr) * y_ld + ycol0;
#pragma unroll
                    for (uint32_t cc = 0; cc < 4u; ++cc) {
                        yp[c0 + cc] = f32_to_bf16(row_ok ? out[r][cc] * rsc[cc] : 0.0f);
                        yp[c1 + cc] = f32_to_bf16(row_ok ? out[r][cc + 4u] * rsc[cc + 4u] : 0.0f);
                    }
                }
            }
        };
        store_half(out0, corr0, 0u);
        if (has_hi && w_act1) store_half(out1, corr1, 64u);
    }
}
#undef R2D_MOEIQR_PARAMS

/* Token tiles a block of the run map's grid: a run of up to 64 rows decodes its expert once. */
constexpr uint32_t kMapTiles = 4;
/* The routed rows between which a narrow-K wave takes two weight tiles. Flash-Next's down
 * projection (2560 x 384:256, 512 experts, top 10), us a launch at one tile -> two: 10 rows 11.1 ->
 * 11.9 (too few waves to fill the card), 20 rows level, 30 rows 21.1 -> 20.3, 80 rows 48.0 -> 44.1,
 * 160 rows 88.1 -> 78.4, 240 rows 134.8 -> 129.2, and 320 to 480 rows 4-6 % slower again. */
constexpr uint32_t kTwoTileMinRows = 24, kTwoTileMaxRows = 256;
/* The routed rows from which a wide-K tile is one wave's instead of four waves' share: fewer waves
 * pay the run search and the partial sum through LDS, once enough runs fill the card. Flash-Next's
 * gate_up (768:512 x 2560), us a launch at four waves -> one: 10 rows 15.5 -> 16.3, 20 rows 24.8 ->
 * 24.2, 40 rows 46.3 -> 41.0, 80 rows 81.7 -> 69.7, 160 rows 188 -> 168, 320 rows 380 -> 332,
 * 640 rows 642 -> 522. */
constexpr uint32_t kOneWaveMinRows = 20;

/* The forms built: the computed trellis under one f32 scale a row at two to six bits. */
#define R2D_MOEIQR_FORMS(X)                                                                       \
    X(2, 15) X(2, 16) X(3, 16) X(4, 16) X(5, 16) X(6, 16)

struct Launch {
    const int8_t* x;
    const float* xs;
    IqrCls c[4];
    const int32_t *sorted, *off;
    uint16_t* y;
    uint32_t* map;
    uint32_t T, N, n_expert, inv_k, x_ld, xs_ld, y_ld, mode, run_tiles, inv_ft;
    uint32_t gx, gx_s, gx_m, gx_l, nkb;
    bool chain;   /* the chained form (r4d_chain.h) */
    bool pf_i8;
    bool dot_only;
    bool low_t;
    bool complete_run;
};

template <class F, bool CompleteRun>
int launch_prefill_form(const Launch& g, RadStream stream) {
    int rc;
    rc = R2D_EMIT(stream, (moe_iqr_pf_i8_16_kernel<F, CompleteRun>), dim3(g.N / 128u, g.gx_s), dim3(256), 0,
                  g.x, g.xs, g.c[0], g.c[1], g.c[2], g.c[3], g.sorted, g.off, g.y,
                  (const uint32_t*)g.map, g.T, g.N / (g.mode >> 8), g.n_expert, g.inv_k,
                  g.x_ld, g.xs_ld, g.y_ld, g.mode, g.run_tiles, g.inv_ft);
    if (rc == RAD_OK)
        rc = R2D_EMIT(stream, (moe_iqr_pf_i8_32_kernel<F, CompleteRun>), dim3(g.N / 128u, g.gx_m),
                      dim3(256), 0, g.x, g.xs, g.c[0], g.c[1], g.c[2], g.c[3], g.sorted,
                      g.off, g.y, (const uint32_t*)g.map, g.T, g.N / (g.mode >> 8), g.n_expert,
                      g.inv_k, g.x_ld, g.xs_ld, g.y_ld, g.mode, g.run_tiles, g.inv_ft);
    if (rc == RAD_OK)
        rc = R2D_EMIT(stream, (moe_iqr_pf_i8_kernel<F, CompleteRun>), dim3(g.N / 128u, g.gx_l), dim3(256),
                      0, g.x, g.xs, g.c[0], g.c[1], g.c[2], g.c[3], g.sorted, g.off, g.y,
                      (const uint32_t*)g.map, g.T, g.N / (g.mode >> 8), g.n_expert, g.inv_k,
                      g.x_ld, g.xs_ld, g.y_ld, g.mode, g.run_tiles, g.inv_ft, g.gx);
    return rc;
}

template <class F>
int launch_form(const Launch& g, RadStream stream) {
    int rc;
    const bool yfast = (g.mode & 32u) != 0u;
    auto make_grid = [&](uint32_t ny) -> dim3 {
        return yfast ? dim3(ny, g.gx) : dim3(g.gx, ny);
    };
#define R2D_MOEIQR_ED(kw_, rtb_, map_, nt_, tpw_, ch_, do_)                                       \
    rc = R2D_EMIT(stream, (moe_iqr_kernel<F, kw_, rtb_, map_, nt_, tpw_, ch_, do_>),              \
                  make_grid(g.N / (16u * rtb_ * tpw_)), dim3(kw_ * rtb_ * kWave), 0, g.x, g.xs,   \
                  g.c[0], g.c[1], g.c[2], g.c[3], g.sorted, g.off, g.y, (const uint32_t*)g.map,   \
                  g.T, g.N / (g.mode >> 8), g.n_expert, g.inv_k, g.x_ld, g.xs_ld, g.y_ld, g.mode, \
                  g.run_tiles, g.inv_ft)
#define R2D_MOEIQR_E(kw_, rtb_, map_, nt_, tpw_, ch_) R2D_MOEIQR_ED(kw_, rtb_, map_, nt_, tpw_, ch_, false)
#define R2D_MOEIQR_GO(kw_, rtb_, map_, nt_, tpw_)                                                \
    do { if (g.chain) R2D_MOEIQR_E(kw_, rtb_, map_, nt_, tpw_, r4dchain);                        \
         else         R2D_MOEIQR_E(kw_, rtb_, map_, nt_, tpw_, R2dUnchained); } while (0)
#define R2D_MOEIQR_GOD(kw_, rtb_, map_, nt_, tpw_)                                               \
    do { if (g.chain)                                                                            \
             rc = R2D_EMIT(stream, (moe_iqr_dot_kernel<F, kw_, rtb_, r4dchain>),                 \
                           make_grid(g.N / (16u * rtb_ * tpw_)), dim3(kw_ * rtb_ * kWave), 0,    \
                           g.x, g.xs, g.c[0], g.c[1], g.c[2], g.c[3], g.sorted, g.off, g.y,      \
                           (const uint32_t*)g.map, g.T, g.N / (g.mode >> 8), g.n_expert,         \
                           g.inv_k, g.x_ld, g.xs_ld, g.y_ld, g.mode, g.run_tiles, g.inv_ft);     \
         else                                                                                    \
             rc = R2D_EMIT(stream, (moe_iqr_dot_kernel<F, kw_, rtb_, R2dUnchained>),             \
                           make_grid(g.N / (16u * rtb_ * tpw_)), dim3(kw_ * rtb_ * kWave), 0,    \
                           g.x, g.xs, g.c[0], g.c[1], g.c[2], g.c[3], g.sorted, g.off, g.y,      \
                           (const uint32_t*)g.map, g.T, g.N / (g.mode >> 8), g.n_expert,         \
                           g.inv_k, g.x_ld, g.xs_ld, g.y_ld, g.mode, g.run_tiles, g.inv_ft); } while (0)
#define R2D_MOEIQR_GO6D(kw_, rtb_, map_, nt_, tpw_)                                              \
    do { if (g.chain) R2D_MOEIQR_ED(kw_, rtb_, map_, nt_, tpw_, r4dchain, true);                 \
         else         R2D_MOEIQR_ED(kw_, rtb_, map_, nt_, tpw_, R2dUnchained, true); } while (0)
    /* The run map's grid (prefill): a wave a weight tile down all of its K, four tiles a block,
     * kMapTiles token tiles a decode. The decode grid: a wave a tile and a block four, except that
     * a wide K (eight 128-K blocks and up) under kOneWaveMinRows routed rows is shared between
     * four waves a tile, and a narrow one between kTwoTileMinRows and kTwoTileMaxRows rows gives a
     * wave two tiles in turn and a block eight. */
    const bool wide_k = g.nkb >= 8u && (g.T < kOneWaveMinRows || (g.N / 16u) % 4u);
    const bool two = !wide_k && g.nkb < 8u && g.N % (16u * 8u) == 0u &&
                     g.T >= kTwoTileMinRows && g.T <= kTwoTileMaxRows;
    if (g.map && g.pf_i8) {
        if constexpr (F::B == 2 && F::L == 15) {
            if (g.complete_run) return launch_prefill_form<F, true>(g, stream);
        }
        return launch_prefill_form<F, false>(g, stream);
    } else if (g.map)                       R2D_MOEIQR_GO(1u, 4u, true, kMapTiles, 1u);
    else if (g.dot_only && g.nkb >= 8u && (g.N % 32u) == 0u) R2D_MOEIQR_GO6D(2u, 2u, false, 1u, 1u);
    else if (g.dot_only && wide_k)          R2D_MOEIQR_GOD(4u, 1u, false, 1u, 1u);
    else if (g.dot_only && !two && g.low_t) R2D_MOEIQR_GOD(1u, 4u, false, 1u, 1u);
    else if (g.dot_only && !two)            R2D_MOEIQR_GO6D(1u, 4u, false, 1u, 1u);
    else if (wide_k)                        R2D_MOEIQR_GO(4u, 1u, false, 1u, 1u);
    else if (!two)                          R2D_MOEIQR_GO(1u, 4u, false, 1u, 1u);
    else                                    R2D_MOEIQR_GO(1u, 4u, false, 1u, 2u);
#undef R2D_MOEIQR_GO6D
#undef R2D_MOEIQR_GOD
#undef R2D_MOEIQR_GO
#undef R2D_MOEIQR_E
#undef R2D_MOEIQR_ED
    return rc;
}

/* moe_gemm_q's operands (r4d_moe.hip's moe_gemm_launch): [0] a [1] a_scale [2] w [3] w_scale
 * [4] sorted [5] off, then the further classes' tables and y. */
int moe_iqr_launch(const RadArgs* a, RadStream stream, int ncls) {
    if (ncls != 2 && ncls != 4) return R2D_NO(RAD_E_INVAL);
    const RadTensor* Aq     = r2d_opt(a, 0);
    const RadTensor* As     = r2d_opt(a, 1);
    const RadTensor* sorted = r2d_opt(a, 4);
    const RadTensor* off    = r2d_opt(a, 5);
    const RadTensor* Wc[4]  = { r2d_opt(a, 2), r2d_opt(a, 6),
                                ncls == 4 ? r2d_opt(a, 8) : nullptr,
                                ncls == 4 ? r2d_opt(a, 10) : nullptr };
    const RadTensor* Wsc[4] = { r2d_opt(a, 3), r2d_opt(a, 7),
                                ncls == 4 ? r2d_opt(a, 9) : nullptr,
                                ncls == 4 ? r2d_opt(a, 11) : nullptr };
    const RadTensor* Y      = r2d_opt(a, ncls == 4 ? 12 : 8);
    if (!Aq || !As || !sorted || !off || !Y) return R2D_NO(RAD_E_INVAL);
    if (!Aq->data || !As->data || !sorted->data || !off->data || !Y->data)
        return R2D_NO(RAD_E_INVAL);

    static const char* const kNk[4][2] = { { "N", "K" }, { "N_1", "K_1" }, { "N_2", "K_2" },
                                           { "N_3", "K_3" } };
    long long Nc[4] = { 0, 0, 0, 0 }, Kc[4] = { 0, 0, 0, 0 };
    Nc[0] = r2d_geti_or(a, "N", 0);
    Kc[0] = r2d_geti_or(a, "K", 0);
    for (int q = 1; q < ncls; ++q) {
        Nc[q] = r2d_geti_or(a, ncls == 4 ? kNk[q][0] : "N_odd", Nc[0]);
        Kc[q] = r2d_geti_or(a, ncls == 4 ? kNk[q][1] : "K_odd", Kc[0]);
    }
    const long long parts = r2d_geti_or(a, "parts", 1);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 0);
    if (parts <= 0 || parts > 255 || n_expert <= 0 || top_k <= 0) return R2D_NO(RAD_E_SHAPE);
    if (n_expert > (long long)kMaxExpert) return R2D_NO(RAD_E_UNSUPPORTED);
    if (r2d_geti_or(a, "group", kBlock) != (long long)kBlock) return R2D_NO(RAD_E_SHAPE);
    const long long a_group = r2d_geti_or(a, "a_group", kBlock);
    if (a_group != (long long)kBlock && a_group != 2 * (long long)kBlock)
        return R2D_NO(RAD_E_UNSUPPORTED);

    /* Every class holds one form: the tables' dtype is the layout's word (r4d_iqr.h). */
    const uint32_t wdt = Wc[0] ? Wc[0]->dtype : 0u;
    if (!is_weight_dtype(wdt)) return R2D_NO(RAD_E_DTYPE);
    const uint32_t word_ = wdt & kWordMask;
    const Form fm = form(word_);
    if (fm.kind != kTrellisMad || fm.scale != kRowF32 || fm.lrb != 0 || fm.lrun < 4)
        return R2D_NO(RAD_E_DTYPE);
    const long long run = (long long)1 << fm.lrun;

    long long N = 0, K = 0;
    Launch g{};
    for (int q = 0; q < ncls; ++q) {
        const long long cnt = (n_expert + ncls - 1 - q) / ncls;
        if (!Wc[q] || !Wsc[q] || Nc[q] <= 0 || Kc[q] <= 0) return R2D_NO(RAD_E_INVAL);
        if (Wc[q]->dtype != wdt || Wsc[q]->dtype != (R2D_DT_IQR_S | word_))
            return R2D_NO(RAD_E_DTYPE);
        /* Pointer tables, one entry an expert (the core's weight_table_tensor). */
        if (Wc[q]->rank != 3 || Wsc[q]->rank != 3 || Wc[q]->stride[0] != 0 ||
            Wsc[q]->stride[0] != 0 || Wc[q]->shape[0] < cnt || Wsc[q]->shape[0] < cnt ||
            (cnt > 0 && (!Wc[q]->data || !Wsc[q]->data)))
            return R2D_NO(RAD_E_SHAPE);
        /* A part of a class is whole 16-row tiles and whole trellis runs; K whole 128s and whole
         * activation scale groups. */
        if (Kc[q] % a_group || Nc[q] % (16 * parts) || (Nc[q] / parts) % run)
            return R2D_NO(RAD_E_SHAPE);
        g.c[q].w = (const void* const*)Wc[q]->data;
        g.c[q].s = (const void* const*)Wsc[q]->data;
        g.c[q].n = (uint32_t)Nc[q];
        g.c[q].fc = (uint32_t)(Nc[q] / parts);
        g.c[q].pad_ = 0;
        g.c[q].k = (uint32_t)Kc[q];
        if (Nc[q] > N) N = Nc[q];
        if (Kc[q] > K) K = Kc[q];
    }
    for (int q = ncls; q < 4; ++q) g.c[q] = g.c[0];
    if (Aq->dtype != RAD_I8 || As->dtype != RAD_F32 || Y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);

    long long T = 0, M = 0, Ms = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &T);
    if (y_ld < 0 || T <= 0) return R2D_NO(RAD_E_STRIDE);
    const long long a_ld = r2d_rows_pitch(Aq, K, &M);
    if (a_ld < 0 || M <= 0) return R2D_NO(RAD_E_STRIDE);
    const long long as_ld = r2d_rows_pitch(As, K / a_group, &Ms);
    if (as_ld < 0 || Ms < M) return R2D_NO(RAD_E_STRIDE);
    if (r2d_numel(sorted) < T || r2d_numel(off) < n_expert + 1) return R2D_NO(RAD_E_SHAPE);
    const char* ord = r2d_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return R2D_NO(RAD_E_UNSUPPORTED);
    if (M < (a_sorted ? T : (T + top_k - 1) / top_k)) return R2D_NO(RAD_E_SHAPE);

    g.nkb = (uint32_t)(K / kBlock);
    const bool band = r2d_moe_in_decode_band(T, n_expert);
    /* a narrow-K projection and the run map's grid take four weight tiles a block */
    if (((!band || g.nkb < 8u) && (N / 16) % 4) || (N / parts) % 16) return R2D_NO(RAD_E_SHAPE);
    g.x = (const int8_t*)Aq->data;
    g.xs = (const float*)As->data;
    g.sorted = (const int32_t*)sorted->data;
    g.off = (const int32_t*)off->data;
    g.y = (uint16_t*)Y->data;
    g.T = (uint32_t)T;
    g.N = (uint32_t)N;
    g.n_expert = (uint32_t)n_expert;
    if (top_k * T > (long long)1 << 31) return R2D_NO(RAD_E_SHAPE);
    g.inv_k = top_k == 1 ? 0u : (uint32_t)(((uint64_t)1 << 32) / (uint64_t)top_k + 1u);
    g.x_ld = (uint32_t)a_ld;
    g.xs_ld = (uint32_t)as_ld;
    g.y_ld = (uint32_t)y_ld;
    g.run_tiles = (uint32_t)(run / 16);
    /* a part's tiles as a reciprocal (slot_token's bound: a tile index is far below 2^32 / tiles) */
    if (parts > 1 && N / parts < 32) return R2D_NO(RAD_E_SHAPE);
    g.inv_ft = parts > 1 ? (uint32_t)(((uint64_t)1 << 32) / (uint64_t)(N / parts / 16) + 1u) : 0u;
    const uint32_t cshift = ncls == 4 ? 2u : 1u;
    const bool skip_tail = r2d_geti_or(a, "no_zero_tail", 0) != 0 ||
                           r2d_geti_or(a, "skip_tail", 0) != 0;
    g.mode = (a_sorted ? 1u : 0u) | cshift << 1 | (a_group == 2 * (long long)kBlock ? 8u : 0u) |
             (skip_tail ? 16u : 0u) | (uint32_t)parts << 8;
    // The measured B2/L15 projections use run256, so every 128-column
    // output block has eight live waves, and the run128 LDS predecessor
    // sharing is never active. Keep the original direct predecessor fetch.
#if defined(R2D_BUILD_TARGET)
    g.complete_run = r2d_moe_complete_run(R2D_BUILD_TARGET, ncls, Nc[0], Kc[0], Nc[1], Kc[1],
                                         M, T, parts, n_expert, top_k, a_sorted, skip_tail,
                                         a_group, wdt);
#endif

    if (band) {
        g.map = nullptr;
        /* A tile of r rows holds at most r runs, so T slots serve every tile: slot x is run
         * x % 16 of tile x / 16, and the last tile's slots end with its rows. */
        g.gx = (uint32_t)T;
        g.dot_only = (T <= 16LL * top_k);
        g.low_t = (T <= 8LL * top_k);
        /* The band's one launch has a chained form; the run map's two launches stay plain. */
        g.chain = r2d_geti_or(a, "chain", 0) != 0;
    } else {
        g.chain = false;
        g.dot_only = false;
        g.low_t = false;
        const long long cap = r2d_moe_blockmap_cap(T, n_expert, kRows * kMapTiles);
        const bool use_pf_i8 = !g.chain && ((g.N / (g.mode >> 8)) % 128u == 0u);
        const long long need_bytes = r2d_moe_blockmap_bytes(cap) + (use_pf_i8 ? 16 : 0);
        if (!a->scratch || a->scratch_bytes < need_bytes)
            return R2D_NO(RAD_E_SCRATCH);
        g.map = (uint32_t*)a->scratch;
        if (use_pf_i8) {
            const int rc = R2D_EMIT(stream, moe_iqr_blockmap3_kernel, dim3(1), dim3(256), 0,
                                    g.off, g.n_expert, g.T, (uint32_t)cap, g.map,
                                    skip_tail ? 1u : 0u);
            if (rc != RAD_OK) return rc;
            g.gx = (uint32_t)cap;
            g.gx_s = (uint32_t)std::max<long long>(1, std::min<long long>({ 65535LL, n_expert, T }));
            g.gx_m = (uint32_t)std::max<long long>(1, std::min<long long>({ 65535LL, n_expert, T / 17 }));
            g.gx_l = (uint32_t)std::max<long long>(
                1, std::min<long long>({ 65535LL, cap, T / 33 + (T + 127) / 128 + 1 }));
            g.pf_i8 = true;
        } else {
            const int rc = r2d_moe_blockmap_emit(stream, g.off, g.n_expert, g.T, kRows * kMapTiles,
                                                 (uint32_t)cap, g.map, skip_tail);
            if (rc != RAD_OK) return rc;
            g.gx = (uint32_t)cap;
            g.pf_i8 = false;
        }
    }
    if (g.gx >= 1u && g.gx <= 65535u) g.mode |= 32u;

    int rc = R2D_NO(RAD_E_DTYPE);
#define R2D_MOEIQR_CASE(b_, l_)                                                                   \
    if (fm.bits == b_ && fm.L == l_)                                                              \
        rc = launch_form<FormT<kTrellisMad, b_, 0, l_, 0, kRowF32>>(g, stream);
    R2D_MOEIQR_FORMS(R2D_MOEIQR_CASE)
#undef R2D_MOEIQR_CASE
    if (rc != RAD_OK) return rc;
    R2D_MOEIQR_CHK();
    return RAD_OK;
}

int64_t moe_iqr_scratch(const RadArgs* a) {
    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    const long long top_k    = r2d_geti_or(a, "top_k", 0);
    const long long M        = r2d_geti_or(a, "M", 0);
    if (n_expert <= 0 || n_expert > (long long)kMaxExpert || top_k <= 0 || M <= 0) return 0;
    const long long T = M * top_k;
    if (r2d_moe_in_decode_band(T, n_expert)) return 0;
    return r2d_moe_blockmap_bytes(r2d_moe_blockmap_cap(T, n_expert, kRows * kMapTiles)) + 16;
}

}  // namespace

extern "C" int r2d_rad_moe_gemm_iqr(const RadArgs* a, RadStream s) {
    return moe_iqr_launch(a, s, 2);
}
extern "C" int r2d_rad_moe_gemm_iqr_mod4(const RadArgs* a, RadStream s) {
    return moe_iqr_launch(a, s, 4);
}
extern "C" int64_t r2d_rad_moe_gemm_iqr_scratch(const RadArgs* a) { return moe_iqr_scratch(a); }
