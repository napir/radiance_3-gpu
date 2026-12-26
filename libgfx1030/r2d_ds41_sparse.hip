// R2D -- DeepSeek-V4.1's sparse ops. Each kernel rounds where its libref function does
// (libref/ref_sparse_kv.cpp) and sums in libref's order, so the outputs are libref's bits:
//
//   index_score       one thread an entry (or HS waves an entry group, each a slice of the heads,
//                     the head sum then closed in head order from LDS): the dot in d order,
//                     rounded to bf16, relu x the rounded head weight, rounded, the head sum in head
//                     order, rounded.
//   index_candidates  one 1024-thread block a row: block maxima, the newest block pinned, an
//   index_topk        exact radix select of the k largest (value desc, position asc: libref's
//                     partial_sort order), then an ordered compaction. index_topk at decode
//                     heights over long rows splits a row into chunks (each keeps its exact top-k,
//                     which holds every global winner) and merges them in a second launch.
//   attn_sparse_sink  one workgroup a (d half, head group, row): every score q.k in d order (keys
//                     transposed through a wave-private LDS tile so the loads stay coalesced), the
//                     max, p = exp(s - max) by glibc's expf algorithm (the same double table and
//                     polynomial, so p is std::exp's float), sum p and sum p k in key order, then
//                     exp(sink - max), the division and one bf16 rounding.
//
// Block-scaled E4M3 caches (attn_sparse_sink latent_format e4m3_e4m3_16, index_score key_format
// e4m3_ue8m0_32; rad_kv_fp8.h) are widened as they are read to the very bf16 words a bf16 cache
// holds for an exact entry (code x scale is exact), and everything after the read is the bf16
// form's: such a cache gives the bf16 cache's bits in every form.
//
// q.k and q_h.k_j multiply two bf16 values, exact in f32, so a fused multiply-add rounds exactly
// where libref's multiply-then-add does; p k is not exact and stays an unfused multiply and add.
//
// On gfx1030 (no hardware WMMA), all M >= 1 run exact scalar/decode kernels matching libref's bits
// (<= kWmRows uses ds41_attn_dec_kernel / index_score waves; > kWmRows uses ds41_attn_sparse_sink_kernel).
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_plugin.h"
#include "rad_kv_fp8.h"

#include <climits>
#include <cmath>
#include <cstdint>

extern __shared__ __align__(16) unsigned char r2d_ds41_sparse_dyn[];

namespace {

constexpr float kDsInf = __builtin_huge_valf();

/* ================================================================== scalar helpers */

/* rad_f32_to_bf16 (abi/rad_plugin.h): NaN quieted, everything else to nearest even. */
__device__ __forceinline__ uint32_t ds_bf16_bits(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x0040u) & 0xffffu;
    return ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) & 0xffffu;
}
__device__ __forceinline__ float ds_round_bf16(float f) { return __uint_as_float(ds_bf16_bits(f) << 16); }
__device__ __forceinline__ float ds_bf(uint32_t h) { return __uint_as_float((h & 0xffffu) << 16); }

/* libref's seq_of_row: the s with cu[s] <= row < cu[s+1], by bisection. */
__device__ __forceinline__ int ds_seq_of_row(const int* cu, long cs, int S, long row) {
    int lo = 0, hi = S;
    while (hi - lo > 1) {
        const int mid = lo + ((hi - lo) >> 1);
        if ((long)cu[(long)mid * cs] <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}

/* glibc's expf (sysdeps/ieee754/flt-32/e_expf.c, EXP2F_TABLE_BITS 5): 2^(k/32) from a table and a
 * cubic for 2^(r/32), in double, rounded once to float. A host replica of exactly these steps
 * matched libm's expf on 685k arguments (subnormal and overflow edges included). */
__constant__ unsigned long long kDsExp2fTab[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
    0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
    0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
    0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
    0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
    0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};
__device__ __forceinline__ float ds_expf(float x) {
    const uint32_t ux = __float_as_uint(x);
    const uint32_t abstop = (ux >> 20) & 0x7ffu;
    if (abstop >= 0x42bu) {                          /* |x| >= 88, or inf/nan */
        if (ux == 0xff800000u) return 0.0f;
        if (abstop >= 0x7f8u) return x + x;
        if (x > 0x1.62e42ep6f) return kDsInf;
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = (double)x;
    double z = 0x1.71547652b82fep+5 * xd;            /* x * 32 / ln 2 */
    double kd = z + 0x1.8p+52;
    const unsigned long long ki = (unsigned long long)__double_as_longlong(kd);
    kd -= 0x1.8p+52;
    const double r = z - kd;
    unsigned long long t = kDsExp2fTab[ki % 32];
    t += ki << 47;
    const double s = __longlong_as_double((long long)t);
    z = 0x1.c6af84b912394p-20 * r + 0x1.ebfce50fac4f3p-13;
    const double r2 = r * r;
    double y = 0x1.62e42ff0c52d6p-6 * r + 1.0;
    y = z * r2 + y;
    y = y * s;
    return (float)y;
}

/* An order-preserving image of a float with -0 folded onto +0 (libref's comparator calls them
 * equal). A candidate is > -inf, so its key is > 0x007fffff; 0 marks "not a candidate". */
__device__ __forceinline__ uint32_t ds_key(float v) {
    const uint32_t u = __float_as_uint(v + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* ds_wave_sync removed (no longer needed without LDS key transpose tiles). */

/* ================================================================== block-scaled E4M3 entries
 *
 * rad_kv_fp8.h's entries: n E4M3 codes, then a scale byte a block (the latent: E4M3 a block of 16,
 * attn_sparse_sink latent_format e4m3_e4m3_16; the index keys: a power of two a block of 32,
 * index_score key_format e4m3_ue8m0_32), zeros to 16 bytes. A value is code x scale in f32,
 * exact, and its bf16 is the product's high half, so a widened entry is bit for bit the bf16
 * cache's row and every kernel below computes on the very words it reads from a bf16 cache. */
constexpr int kDsLatScales = 512;                    /* the latent entry's scale bytes start here */
constexpr int kDsIdxScales = 128;                    /* the index entry's */

/* An E4M3 scale/code byte -> f32 (software, bit-exact to rad_kvf_e4m3 across all 256 values). */
__device__ __forceinline__ float ds_e4m3s(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t mag  = b & 0x7fu;
    const uint32_t ex   = mag >> 3;
    const uint32_t mn   = mag & 0x07u;
    const float nrm = __uint_as_float(((ex + 120u) << 23) | (mn << 20));
    const float sub = (float)mn * (1.0f / 512.0f);
    const uint32_t val = (mag == 0x7fu) ? 0x7fc00000u : __float_as_uint(ex ? nrm : sub);
    return __uint_as_float(val | sign);
}
/* Two E4M3 codes (bytes 0,1 or, HI, 2,3 of c) to f32. */
template <bool HI>
__device__ __forceinline__ float2 ds_e4m3x2(uint32_t c) {
    const uint32_t s = HI ? 16u : 0u;
    return make_float2(ds_e4m3s((c >> s) & 0xffu), ds_e4m3s((c >> (s + 8u)) & 0xffu));
}
__device__ __forceinline__ float ds_ue8m0s(uint32_t b) { return __uint_as_float((b & 0xffu) << 23); }

/* Two codes x sc as a bf16 pair word (lo = the first). The products are exact; their low halves
 * are zero, so the high halves are the bf16 values. */
template <bool HI>
__device__ __forceinline__ uint32_t ds_f8w(uint32_t c, float sc) {
    const float2 v = ds_e4m3x2<HI>(c);
    return __builtin_amdgcn_perm(__float_as_uint(v.y * sc), __float_as_uint(v.x * sc), 0x07060302u);
}
/* Eight codes (c0: values 0-3, c1: 4-7) x sc as the 16 bytes a bf16 row holds for them. */
__device__ __forceinline__ uint4 ds_f8x8(uint32_t c0, uint32_t c1, float sc) {
    return make_uint4(ds_f8w<false>(c0, sc), ds_f8w<true>(c0, sc), ds_f8w<false>(c1, sc), ds_f8w<true>(c1, sc));
}

/* A latent key's 16-byte piece pc (columns 8 pc .. 8 pc + 7) as bf16 words: the row's own bytes,
 * or (f8, an E4M3 entry at p) widened. With a branch: for the forms that may load under one. */
template <bool LF8>
__device__ __forceinline__ uint4 ds_kpiece(const uint16_t* p, int pc, bool f8) {
    if (!LF8 || !f8) return *(const uint4*)(p + pc * 8);
    const unsigned char* b = (const unsigned char*)p;
    const uint2 c = *(const uint2*)(b + pc * 8);
    return ds_f8x8(c.x, c.y, ds_e4m3s(b[kDsLatScales + (pc >> 1)]));
}
template <bool LF8>
__device__ __forceinline__ uint4 ds_kpiece_lds(const uint16_t* p, int pc, bool f8, const float* se4) {
    if (!LF8 || !f8) return *(const uint4*)(p + pc * 8);
    const unsigned char* b = (const unsigned char*)p;
    const uint2 c = *(const uint2*)(b + pc * 8);
    const float sc = se4[b[kDsLatScales + (pc >> 1)]];
    auto fw = [&](uint32_t code) -> uint32_t {
        const uint32_t lo = __float_as_uint(se4[code & 0xffu] * sc);
        const uint32_t hi = __float_as_uint(se4[(code >> 8) & 0xffu] * sc);
        return (lo >> 16) | (hi & 0xffff0000u);
    };
    auto fwh = [&](uint32_t code) -> uint32_t {
        const uint32_t lo = __float_as_uint(se4[(code >> 16) & 0xffu] * sc);
        const uint32_t hi = __float_as_uint(se4[code >> 24] * sc);
        return (lo >> 16) | (hi & 0xffff0000u);
    };
    return make_uint4(fw(c.x), fwh(c.x), fw(c.y), fwh(c.y));
}
/* A latent key's DPT (1 or 2) columns at dcol (even when 2) as a word, the first in the low half. */
template <int DPT, bool LF8>
__device__ __forceinline__ uint32_t ds_kcols(const uint16_t* p, int dcol, bool f8) {
    if (!LF8 || !f8) return DPT == 2 ? *(const uint32_t*)(p + dcol) : (uint32_t)p[dcol];
    const unsigned char* b = (const unsigned char*)p;
    const float sc = ds_e4m3s(b[kDsLatScales + dcol / 16]);
    const uint32_t c = DPT == 2 ? (uint32_t)*(const uint16_t*)(b + dcol) : (uint32_t)b[dcol];
    return ds_f8w<false>(c, sc) & (DPT == 2 ? 0xffffffffu : 0xffffu);
}
template <int DPT, bool LF8>
__device__ __forceinline__ float2 ds_kcols_lds(const uint16_t* p, int dcol, bool f8, const float* se4) {
    if (!LF8 || !f8) {
        if constexpr (DPT == 2) {
            const uint32_t w = *(const uint32_t*)(p + dcol);
            return make_float2(bf16w_lo(w), bf16w_hi(w));
        } else {
            return make_float2(bf16_to_f32((uint16_t)ldg_u16(p + dcol)), 0.0f);
        }
    }
    const unsigned char* b = (const unsigned char*)p;
    const float sc = se4[b[kDsLatScales + (dcol >> 4)]];
    if constexpr (DPT == 2) {
        const uint32_t c = (uint32_t)*(const uint16_t*)(b + dcol);
        return make_float2(se4[c & 0xffu] * sc, se4[c >> 8] * sc);
    } else {
        return make_float2(se4[b[dcol]] * sc, 0.0f);
    }
}

/* Global (not flat) loads at a byte offset. */
typedef unsigned int ds_gv4u __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ds_gld16(const void* p, long off) {
    const ds_gv4u v = *(__attribute__((address_space(1))) const ds_gv4u*)((const unsigned char*)p + off);
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ uint32_t ds_gld32(const void* p, long off) {
    return *(__attribute__((address_space(1))) const uint32_t*)((const unsigned char*)p + off);
}
__device__ __forceinline__ uint32_t ds_gld8(const void* p, long off) {
    return *(__attribute__((address_space(1))) const unsigned char*)((const unsigned char*)p + off);
}

/* Branch-free dual loads (every lane loads the same shapes; ds_dual_cvt8 then picks per lane): the raw
 * bytes of pieces c .. c+7 (c a multiple of 8) of a key, a bf16 row's 8 x 16 bytes or (f8) an
 * E4M3 entry's 64 code bytes (r[0..3]; r[4..7] reread them) and its 4 scale bytes in s. */
__device__ __forceinline__ void ds_dual_ld8(uint4 (&r)[8], uint32_t& s, const uint16_t* p, int c, bool f8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = ds_gld16(p, f8 ? c * 8 + (i & 3) * 16 : (c + i) * 16);
    s = ds_gld32(p, f8 ? kDsLatScales + c / 2 : 0);
}
__device__ __forceinline__ void ds_dual_cvt8(uint4 (&o)[8], const uint4 (&r)[8], uint32_t s, bool f8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint4 w = r[i >> 1];
        const uint4 x = ds_f8x8((i & 1) ? w.z : w.x, (i & 1) ? w.w : w.y, ds_e4m3s(s >> (8 * (i >> 1))));
        o[i] = f8 ? x : r[i];
    }
}
__device__ __forceinline__ void ds_f8_ld4(uint4 (&r)[4], uint32_t& s, const uint16_t* p, int c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = ds_gld16(p, c * 8 + i * 16);
    s = ds_gld32(p, kDsLatScales + c / 2);
}
__device__ __forceinline__ void ds_f8_cvt8(uint4 (&o)[8], const uint4 (&r)[4], uint32_t s) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint4 w = r[i >> 1];
        o[i] = ds_f8x8((i & 1) ? w.z : w.x, (i & 1) ? w.w : w.y, ds_e4m3s(s >> (8 * (i >> 1))));
    }
}

/* ================================================================== index_score */
/* q, w and pos start at the run's first row (row_part); row0 is that row's index in cu_seqlens.
 * M is the score's rows (the pass height, which picks the form), Mv how many of them the step
 * holds: a row from Mv on is past the step and scores -inf without a read. */
struct DsScoreArgs {
    const uint16_t* q;
    const uint16_t* w;
    const uint16_t* kc;
    const int* bt;
    const int* pos;
    const int* cu;
    float* sc;
    long qr, wr, wc, btr, btc, nblk, ps, cs, sr, scs, row0;
    int nbt, S, M, Mv, C, H, ratio, cbs, slot;     /* slot: cache elements (KF8: bytes) a slot */
    float wscale;
};

/* Entry j's key at block blk: bf16 elements, or (KF8) the E4M3 entry's bytes. */
template <bool KF8>
__device__ __forceinline__ const uint16_t* ds_iptr(const DsScoreArgs& a, long blk, long j) {
    const long off = (blk * a.cbs + (j * a.ratio) % a.cbs) * (long)a.slot;
    return KF8 ? (const uint16_t*)((const unsigned char*)a.kc + off) : a.kc + off;
}

/* One thread an entry; HS waves of a block share 32 entries, each wave a slice of the heads (its
 * q then uniform, read through scalar loads). A thread holds its key as 128 floats. CH: the
 * chained form (r2d_chain.h), launched at decode heights when the row's `chain` is set; so for
 * every kernel below that takes it. */
template <int HS, bool KF8, class CH, bool Slice>
__device__ __forceinline__ void ds41_index_score_exact(DsScoreArgs a, int col0, int global_c) {
    if (CH::on) r2d_chain_wait();
    constexpr int DM = 128, EPB = 256 / HS;
    float* part = (float*)r2d_ds41_sparse_dyn;       /* [H][EPB], HS > 1 */
    /* The wave index through readfirstlane, so a wave's head slice (and its q) is provably uniform
     * and q stays in scalar loads. */
    const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int grp = wave / HS, sub = wave % HS;
    const int e = grp * 32 + lane;
    const long lb = (long)blockIdx.x * EPB, local_j = lb + e;
    const long jb = lb + (Slice ? (long)col0 : 0L), j = jb + e;
    const int hp = (a.H + HS - 1) / HS, h0 = sub * hp, h1 = min(a.H, h0 + hp);
    for (long m = blockIdx.y; m < a.M; m += gridDim.y) {
        float* srow = a.sc + m * a.sr;
        const long reach = m < a.Mv ? ((long)a.pos[m * a.ps] + 1) / a.ratio : 0;
        if (jb >= reach) {                           /* block-uniform: no key in this block */
            if (sub == 0 && local_j < a.C) srow[local_j * a.scs] = -kDsInf;
            continue;
        }
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, a.row0 + m);
        const uint16_t* kp = nullptr;
        if (local_j < a.C && (!Slice || j < global_c) && j < reach) {
            const long col = (j * a.ratio) / a.cbs;
            if (col < a.nbt) {
                const long blk = a.bt[(long)s * a.btr + col * a.btc];
                if (blk >= 0 && blk < a.nblk)
                    kp = ds_iptr<KF8>(a, blk, j);
            }
        }
        float acc = 0.0f;
        if (kp) {
            float k[DM];
            if constexpr (KF8) {
                /* 128 codes, then a power-of-two scale a block of 32: code x scale, the bf16 value */
                const unsigned char* b = (const unsigned char*)kp;
                const uint32_t s4 = *(const uint32_t*)(b + kDsIdxScales);
#pragma unroll
                for (int c = 0; c < DM / 16; ++c) {
                    const uint4 v = *(const uint4*)(b + c * 16);
                    const float sc = ds_ue8m0s(s4 >> (8 * (c >> 1)));
                    const uint32_t cw[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 lo = ds_e4m3x2<false>(cw[e]), hi = ds_e4m3x2<true>(cw[e]);
                        k[c * 16 + e * 4 + 0] = lo.x * sc; k[c * 16 + e * 4 + 1] = lo.y * sc;
                        k[c * 16 + e * 4 + 2] = hi.x * sc; k[c * 16 + e * 4 + 3] = hi.y * sc;
                    }
                }
            } else {
#pragma unroll
                for (int c = 0; c < DM / 8; ++c) {
                    const uint4 v = *(const uint4*)(kp + c * 8);
                    k[c * 8 + 0] = bf16w_lo(v.x); k[c * 8 + 1] = bf16w_hi(v.x);
                    k[c * 8 + 2] = bf16w_lo(v.y); k[c * 8 + 3] = bf16w_hi(v.y);
                    k[c * 8 + 4] = bf16w_lo(v.z); k[c * 8 + 5] = bf16w_hi(v.z);
                    k[c * 8 + 6] = bf16w_lo(v.w); k[c * 8 + 7] = bf16w_hi(v.w);
                }
            }
            const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr);
            const uint16_t* wrow = a.w + m * a.wr;
            for (int h = h0; h < h1; h += 4) {
                const int nh = min(4, h1 - h);
                const uint32_t* q0 = qrow + (long)h * (DM / 2);
                const uint32_t* q1 = qrow + (long)(nh > 1 ? h + 1 : h) * (DM / 2);
                const uint32_t* q2 = qrow + (long)(nh > 2 ? h + 2 : h) * (DM / 2);
                const uint32_t* q3 = qrow + (long)(nh > 3 ? h + 3 : h) * (DM / 2);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                for (int i = 0; i < DM / 2; ++i) {
                    const uint32_t w0 = q0[i], w1 = q1[i], w2 = q2[i], w3 = q3[i];
                    d0 = __builtin_fmaf(bf16w_lo(w0), k[2 * i], d0);
                    d1 = __builtin_fmaf(bf16w_lo(w1), k[2 * i], d1);
                    d2 = __builtin_fmaf(bf16w_lo(w2), k[2 * i], d2);
                    d3 = __builtin_fmaf(bf16w_lo(w3), k[2 * i], d3);
                    d0 = __builtin_fmaf(bf16w_hi(w0), k[2 * i + 1], d0);
                    d1 = __builtin_fmaf(bf16w_hi(w1), k[2 * i + 1], d1);
                    d2 = __builtin_fmaf(bf16w_hi(w2), k[2 * i + 1], d2);
                    d3 = __builtin_fmaf(bf16w_hi(w3), k[2 * i + 1], d3);
                }
                const float dd[4] = { d0, d1, d2, d3 };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u >= nh) break;
                    const int hh = h + u;
                    const float dot = ds_round_bf16(dd[u]);
                    const float wh = ds_round_bf16(ds_bf(wrow[(long)hh * a.wc]) * a.wscale);
                    const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh);
                    if (HS == 1) acc = acc + c;
                    else part[hh * EPB + e] = c;
                }
            }
        }
        if (HS > 1) {
            __syncthreads();
            if (sub == 0 && kp) {
                acc = 0.0f;
                for (int hh = 0; hh < a.H; ++hh) acc = acc + part[hh * EPB + e];
            }
            __syncthreads();
        }
        if (sub == 0 && local_j < a.C) srow[local_j * a.scs] = kp ? ds_round_bf16(acc) : -kDsInf;
    }
    if (CH::on) r2d_chain_done();
}

template <int HS, bool KF8, class CH>
__global__ __launch_bounds__(256) void ds41_index_score_kernel(DsScoreArgs a) {
    ds41_index_score_exact<HS, KF8, CH, false>(a, 0, a.C);
}
template <int HS, class CH>
__global__ __launch_bounds__(256) void ds41_index_score_pos_kernel(DsScoreArgs a, int col0, int global_c) {
    ds41_index_score_exact<HS, true, CH, true>(a, col0, global_c);
}

/* Prefill/multi-row tiled index_score for HS == 1, S == 1: 8 waves co-load & decode 32 keys into
 * sk[128][33] ONCE across 8 query rows (eliminating both uncoalesced key loads across rows and the
 * 128-VGPR float k[128] spill). Each wave scores one query row against its 32 keys in exact head
 * and d order so outputs remain bit-identical to ds41_index_score_kernel. */
template <bool KF8, class CH>
__global__ __launch_bounds__(256) void ds41_index_score_tiled8_kernel(DsScoreArgs a) {
    if (CH::on) r2d_chain_wait();
    constexpr int DM = 128;
    __shared__ float sk[DM][33];
    __shared__ long s_reach[8];
    __shared__ uint8_t s_valid[32];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int k_idx = tid >> 3;
    const int ch = tid & 7;
    const long jb = (long)blockIdx.x * 32;
    const long jk = jb + k_idx;
    const long j = jb + lane;

    for (long m0 = (long)blockIdx.y * 8; m0 < a.M; m0 += (long)gridDim.y * 8) {
        if (tid < 8) {
            const long mm = m0 + tid;
            s_reach[tid] = (mm < a.Mv) ? ((long)a.pos[mm * a.ps] + 1) / a.ratio : 0;
        }
        __syncthreads();
        long max_reach = 0;
#pragma unroll
        for (int r = 0; r < 8; ++r) max_reach = s_reach[r] > max_reach ? s_reach[r] : max_reach;

        if (jb >= max_reach) {
            const long mm = m0 + wave;
            if (mm < a.M && j < a.C) a.sc[mm * a.sr + j * a.scs] = -kDsInf;
            __syncthreads();
            continue;
        }

        const uint16_t* kp = nullptr;
        if (jk < a.C && jk < max_reach) {
            const long col = (jk * a.ratio) / a.cbs;
            if (col < a.nbt) {
                const long blk = a.bt[col * a.btc];
                if (blk >= 0 && blk < a.nblk) kp = ds_iptr<KF8>(a, blk, jk);
            }
        }
        if (ch == 0) s_valid[k_idx] = kp ? 1u : 0u;
        if (kp) {
            if constexpr (KF8) {
                const unsigned char* b = (const unsigned char*)kp;
                const uint32_t s4 = *(const uint32_t*)(b + kDsIdxScales);
                const float sc = ds_ue8m0s(s4 >> (8 * (ch >> 1)));
                const uint4 v = *(const uint4*)(b + ch * 16);
                const uint32_t cw[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int ei = 0; ei < 4; ++ei) {
                    const float2 lo = ds_e4m3x2<false>(cw[ei]), hi = ds_e4m3x2<true>(cw[ei]);
                    sk[ch * 16 + ei * 4 + 0][k_idx] = lo.x * sc;
                    sk[ch * 16 + ei * 4 + 1][k_idx] = lo.y * sc;
                    sk[ch * 16 + ei * 4 + 2][k_idx] = hi.x * sc;
                    sk[ch * 16 + ei * 4 + 3][k_idx] = hi.y * sc;
                }
            } else {
                const uint4 v0 = *(const uint4*)(kp + ch * 16);
                const uint4 v1 = *(const uint4*)(kp + ch * 16 + 8);
                sk[ch * 16 +  0][k_idx] = bf16w_lo(v0.x); sk[ch * 16 +  1][k_idx] = bf16w_hi(v0.x);
                sk[ch * 16 +  2][k_idx] = bf16w_lo(v0.y); sk[ch * 16 +  3][k_idx] = bf16w_hi(v0.y);
                sk[ch * 16 +  4][k_idx] = bf16w_lo(v0.z); sk[ch * 16 +  5][k_idx] = bf16w_hi(v0.z);
                sk[ch * 16 +  6][k_idx] = bf16w_lo(v0.w); sk[ch * 16 +  7][k_idx] = bf16w_hi(v0.w);
                sk[ch * 16 +  8][k_idx] = bf16w_lo(v1.x); sk[ch * 16 +  9][k_idx] = bf16w_hi(v1.x);
                sk[ch * 16 + 10][k_idx] = bf16w_lo(v1.y); sk[ch * 16 + 11][k_idx] = bf16w_hi(v1.y);
                sk[ch * 16 + 12][k_idx] = bf16w_lo(v1.z); sk[ch * 16 + 13][k_idx] = bf16w_hi(v1.z);
                sk[ch * 16 + 14][k_idx] = bf16w_lo(v1.w); sk[ch * 16 + 15][k_idx] = bf16w_hi(v1.w);
            }
        }
        __syncthreads();

        const long m = m0 + wave;
        const long reach = s_reach[wave];
        const bool active = m < a.M && j < a.C && j < reach && s_valid[lane];
        float acc = 0.0f;
        if (active) {
            const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr);
            const uint16_t* wrow = a.w + m * a.wr;
            for (int h = 0; h < a.H; h += 4) {
                const int nh = min(4, a.H - h);
                const uint32_t* q0 = qrow + (long)h * (DM / 2);
                const uint32_t* q1 = qrow + (long)(nh > 1 ? h + 1 : h) * (DM / 2);
                const uint32_t* q2 = qrow + (long)(nh > 2 ? h + 2 : h) * (DM / 2);
                const uint32_t* q3 = qrow + (long)(nh > 3 ? h + 3 : h) * (DM / 2);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll 8
                for (int i = 0; i < DM / 2; ++i) {
                    const uint32_t w0 = q0[i], w1 = q1[i], w2 = q2[i], w3 = q3[i];
                    const float k0 = sk[2 * i][lane];
                    const float k1 = sk[2 * i + 1][lane];
                    d0 = __builtin_fmaf(bf16w_lo(w0), k0, d0);
                    d1 = __builtin_fmaf(bf16w_lo(w1), k0, d1);
                    d2 = __builtin_fmaf(bf16w_lo(w2), k0, d2);
                    d3 = __builtin_fmaf(bf16w_lo(w3), k0, d3);
                    d0 = __builtin_fmaf(bf16w_hi(w0), k1, d0);
                    d1 = __builtin_fmaf(bf16w_hi(w1), k1, d1);
                    d2 = __builtin_fmaf(bf16w_hi(w2), k1, d2);
                    d3 = __builtin_fmaf(bf16w_hi(w3), k1, d3);
                }
                const float dd[4] = { d0, d1, d2, d3 };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u >= nh) break;
                    const int hh = h + u;
                    const float dot = ds_round_bf16(dd[u]);
                    const float wh = ds_round_bf16(ds_bf(wrow[(long)hh * a.wc]) * a.wscale);
                    const float cv = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh);
                    acc = acc + cv;
                }
            }
        }
        if (m < a.M && j < a.C) a.sc[m * a.sr + j * a.scs] = active ? ds_round_bf16(acc) : -kDsInf;
        __syncthreads();
    }
    if (CH::on) r2d_chain_done();
}

template <class T>
__device__ __forceinline__ const T* ds_rfl_ptr(const T* p) {
    const uintptr_t u = (uintptr_t)p;
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)(u & 0xffffffffu));
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t)(u >> 32));
    return (const T*)((uintptr_t)lo | ((uintptr_t)hi << 32));
}

/* H=32 batched-LDS 8-head tiled index_score for HS == 1, S == 1: keeps wave-uniform scalar Q
 * loads (zero dh[32] live state), halves sk LDS read trips via h += 8, and batches 8 key loads
 * (4x ds_read2_b32) per waitcnt in i += 4 steps. Bit-identical to ds41_index_score_tiled8_kernel. */
template <bool KF8, class CH>
__global__ __launch_bounds__(256, 3) void ds41_index_score_tiled8_h32_kernel(DsScoreArgs a) {
    if (CH::on) r2d_chain_wait();
    constexpr int DM = 128;
    __shared__ float sk[DM][33];
    __shared__ long s_reach[8];
    __shared__ uint8_t s_valid[32];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int k_idx = tid >> 3;
    const int ch = tid & 7;
    const long jb = (long)blockIdx.x * 32;
    const long jk = jb + k_idx;
    const long j = jb + lane;

    for (long m0 = (long)blockIdx.y * 8; m0 < a.M; m0 += (long)gridDim.y * 8) {
        if (tid < 8) {
            const long mm = m0 + tid;
            s_reach[tid] = (mm < a.Mv) ? ((long)a.pos[mm * a.ps] + 1) / a.ratio : 0;
        }
        __syncthreads();
        long max_reach = 0;
#pragma unroll
        for (int r = 0; r < 8; ++r) max_reach = s_reach[r] > max_reach ? s_reach[r] : max_reach;

        if (jb >= max_reach) {
            const long mm = m0 + wave;
            if (mm < a.M && j < a.C) a.sc[mm * a.sr + j * a.scs] = -kDsInf;
            __syncthreads();
            continue;
        }

        const uint16_t* kp = nullptr;
        if (jk < a.C && jk < max_reach) {
            const long col = (jk * a.ratio) / a.cbs;
            if (col < a.nbt) {
                const long blk = a.bt[col * a.btc];
                if (blk >= 0 && blk < a.nblk) kp = ds_iptr<KF8>(a, blk, jk);
            }
        }
        if (ch == 0) s_valid[k_idx] = kp ? 1u : 0u;
        if (kp) {
            if constexpr (KF8) {
                const unsigned char* b = (const unsigned char*)kp;
                const uint32_t s4 = *(const uint32_t*)(b + kDsIdxScales);
                const float sc = ds_ue8m0s(s4 >> (8 * (ch >> 1)));
                const uint4 v = *(const uint4*)(b + ch * 16);
                const uint32_t cw[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int ei = 0; ei < 4; ++ei) {
                    const float2 lo = ds_e4m3x2<false>(cw[ei]), hi = ds_e4m3x2<true>(cw[ei]);
                    sk[ch * 16 + ei * 4 + 0][k_idx] = lo.x * sc;
                    sk[ch * 16 + ei * 4 + 1][k_idx] = lo.y * sc;
                    sk[ch * 16 + ei * 4 + 2][k_idx] = hi.x * sc;
                    sk[ch * 16 + ei * 4 + 3][k_idx] = hi.y * sc;
                }
            } else {
                const uint4 v0 = *(const uint4*)(kp + ch * 16);
                const uint4 v1 = *(const uint4*)(kp + ch * 16 + 8);
                sk[ch * 16 +  0][k_idx] = bf16w_lo(v0.x); sk[ch * 16 +  1][k_idx] = bf16w_hi(v0.x);
                sk[ch * 16 +  2][k_idx] = bf16w_lo(v0.y); sk[ch * 16 +  3][k_idx] = bf16w_hi(v0.y);
                sk[ch * 16 +  4][k_idx] = bf16w_lo(v0.z); sk[ch * 16 +  5][k_idx] = bf16w_hi(v0.z);
                sk[ch * 16 +  6][k_idx] = bf16w_lo(v0.w); sk[ch * 16 +  7][k_idx] = bf16w_hi(v0.w);
                sk[ch * 16 +  8][k_idx] = bf16w_lo(v1.x); sk[ch * 16 +  9][k_idx] = bf16w_hi(v1.x);
                sk[ch * 16 + 10][k_idx] = bf16w_lo(v1.y); sk[ch * 16 + 11][k_idx] = bf16w_hi(v1.y);
                sk[ch * 16 + 12][k_idx] = bf16w_lo(v1.z); sk[ch * 16 + 13][k_idx] = bf16w_hi(v1.z);
                sk[ch * 16 + 14][k_idx] = bf16w_lo(v1.w); sk[ch * 16 + 15][k_idx] = bf16w_hi(v1.w);
            }
        }
        __syncthreads();

        const long m = m0 + wave;
        const long reach = s_reach[wave];
        const bool active = m < a.M && j < a.C && j < reach && s_valid[lane];
        float acc = 0.0f;
        if (active) {
            const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr);
            const uint16_t* wrow = a.w + m * a.wr;
            for (int h = 0; h < 32; h += 8) {
                const uint32_t* qh = qrow + (long)h * (DM / 2);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
#pragma unroll 2
                for (int i = 0; i < DM / 2; i += 4) {
                    const float kv[8] = {
                        sk[2 * i + 0][lane], sk[2 * i + 1][lane],
                        sk[2 * i + 2][lane], sk[2 * i + 3][lane],
                        sk[2 * i + 4][lane], sk[2 * i + 5][lane],
                        sk[2 * i + 6][lane], sk[2 * i + 7][lane],
                    };
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t* qi = qh + i + u;
                        const uint32_t w0 = qi[0 * 64], w1 = qi[1 * 64];
                        const uint32_t w2 = qi[2 * 64], w3 = qi[3 * 64];
                        const uint32_t w4 = qi[4 * 64], w5 = qi[5 * 64];
                        const uint32_t w6 = qi[6 * 64], w7 = qi[7 * 64];
                        const float k0 = kv[2 * u], k1 = kv[2 * u + 1];
                        d0 = __builtin_fmaf(bf16w_lo(w0), k0, d0);
                        d1 = __builtin_fmaf(bf16w_lo(w1), k0, d1);
                        d2 = __builtin_fmaf(bf16w_lo(w2), k0, d2);
                        d3 = __builtin_fmaf(bf16w_lo(w3), k0, d3);
                        d4 = __builtin_fmaf(bf16w_lo(w4), k0, d4);
                        d5 = __builtin_fmaf(bf16w_lo(w5), k0, d5);
                        d6 = __builtin_fmaf(bf16w_lo(w6), k0, d6);
                        d7 = __builtin_fmaf(bf16w_lo(w7), k0, d7);
                        d0 = __builtin_fmaf(bf16w_hi(w0), k1, d0);
                        d1 = __builtin_fmaf(bf16w_hi(w1), k1, d1);
                        d2 = __builtin_fmaf(bf16w_hi(w2), k1, d2);
                        d3 = __builtin_fmaf(bf16w_hi(w3), k1, d3);
                        d4 = __builtin_fmaf(bf16w_hi(w4), k1, d4);
                        d5 = __builtin_fmaf(bf16w_hi(w5), k1, d5);
                        d6 = __builtin_fmaf(bf16w_hi(w6), k1, d6);
                        d7 = __builtin_fmaf(bf16w_hi(w7), k1, d7);
                    }
                }
                const float dd[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float dot = ds_round_bf16(dd[u]);
                    const float wh = ds_round_bf16(ds_bf(wrow[(long)(h + u) * a.wc]) * a.wscale);
                    const float cv = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh);
                    acc = acc + cv;
                }
            }
        }
        if (m < a.M && j < a.C) a.sc[m * a.sr + j * a.scs] = active ? ds_round_bf16(acc) : -kDsInf;
        __syncthreads();
    }
    if (CH::on) r2d_chain_done();
}

/* ================================================================== exact top-k by radix select
 *
 * One block of 1024 threads selects, among n keys (0 = not a candidate), the K largest under (key
 * desc, index asc). Three histogram passes (11, 11, 10 bits) find the K-th key T and how many keys
 * equal to T are taken (`need`, the lowest-indexed ones); an emit pass then walks the keys in index
 * order with a block scan, so each taken key knows its rank. A thread folds runs of one digit into
 * a single LDS add, which keeps the first pass (most keys share their top bits) off the atomic
 * unit. Up to kDsCache keys stay in LDS after the first pass. */
constexpr int kDsSelThreads = 1024;
constexpr int kDsCache = 8192;
constexpr int kDsCacheUse = kDsCache;               /* rows up to this many keys run from LDS */

struct DsSelShared {
    uint32_t hist[2048];
    uint32_t ws[33];
    uint32_t prefix, need, total, all, digit;
};

__device__ __forceinline__ uint32_t ds_block_excl_scan(uint32_t v, uint32_t* ws, uint32_t* total) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const uint32_t inc = r2d_wave_prefix_u32(v, lane);
    if (lane == 31) ws[wave] = inc;
    __syncthreads();
    if (wave == 0) {
        const uint32_t w = ws[lane];
        const uint32_t wi = r2d_wave_prefix_u32(w, lane);
        ws[lane] = wi - w;
        if (lane == 31) ws[32] = wi;
    }
    __syncthreads();
    const uint32_t r = ws[wave] + inc - v;
    *total = ws[32];
    __syncthreads();
    return r;
}

/* The digit (from the top) whose cumulative count reaches `need`; updates need and total. */
__device__ __forceinline__ void ds_find_digit(DsSelShared* s, int nbins) {
    const int t = threadIdx.x;
    const uint32_t need = s->need;
    const int r0 = 2 * t, r1 = 2 * t + 1;
    const uint32_t c0 = r0 < nbins ? s->hist[nbins - 1 - r0] : 0u;
    const uint32_t c1 = r1 < nbins ? s->hist[nbins - 1 - r1] : 0u;
    uint32_t total;
    const uint32_t above = ds_block_excl_scan(c0 + c1, s->ws, &total);
    if (c0 && above < need && need <= above + c0) {
        s->digit = (uint32_t)(nbins - 1 - r0);
        s->need = need - above;
    } else if (c1 && above + c0 < need && need <= above + c0 + c1) {
        s->digit = (uint32_t)(nbins - 1 - r1);
        s->need = need - above - c0;
    }
    if (t == 0) s->total = total;
    __syncthreads();
}

template <class Get>
__device__ void ds_select(const Get& get, uint32_t n, uint32_t K, uint32_t* cache, DsSelShared* s) {
    const int t = threadIdx.x;
    for (int i = t; i < 2048; i += kDsSelThreads) s->hist[i] = 0u;
    if (t == 0) { s->need = K; s->prefix = 0u; s->all = 0u; }
    __syncthreads();
    {
        uint32_t cur = ~0u, cnt = 0u;
        for (uint32_t i = t; i < n; i += kDsSelThreads) {
            const uint32_t key = get(i);
            if (cache) cache[i] = key;
            if (key) {
                const uint32_t d = key >> 21;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
    }
    __syncthreads();
    ds_find_digit(s, 2048);
    if (s->total <= K) {                             /* every candidate is taken */
        __syncthreads();
        if (t == 0) s->all = 1u;
        __syncthreads();
        return;
    }
    uint32_t prefix = s->digit;
    for (int pass = 1; pass < 3; ++pass) {
        const int shift = pass == 1 ? 10 : 0, nbits = pass == 1 ? 11 : 10, hi = shift + nbits;
        const uint32_t mask = (1u << nbits) - 1u;
        __syncthreads();
        for (int i = t; i < 2048; i += kDsSelThreads) s->hist[i] = 0u;
        __syncthreads();
        uint32_t cur = ~0u, cnt = 0u;
        for (uint32_t i = t; i < n; i += kDsSelThreads) {
            const uint32_t key = cache ? cache[i] : get(i);
            if (key && (key >> hi) == prefix) {
                const uint32_t d = (key >> shift) & mask;
                if (d == cur) ++cnt;
                else {
                    if (cnt) atomicAdd(&s->hist[cur], cnt);
                    cur = d;
                    cnt = 1u;
                }
            }
        }
        if (cnt) atomicAdd(&s->hist[cur], cnt);
        __syncthreads();
        ds_find_digit(s, 1 << nbits);
        prefix = (prefix << nbits) | s->digit;
    }
    __syncthreads();
    if (t == 0) s->prefix = prefix;
    __syncthreads();
}

/* Walks the keys in index order: emit(i, take, out) for every i < n, `out` the taken key's rank in
 * index order; then finish(count taken). */
template <class Get, class Emit, class Finish>
__device__ void ds_emit(const Get& get, uint32_t n, const uint32_t* cache, DsSelShared* s,
                        const Emit& emit, const Finish& finish) {
    const bool all = s->all != 0u;
    const uint32_t T = all ? 0u : s->prefix, need = all ? 0u : s->need;
    uint32_t base_gt = 0u, base_eq = 0u;
    for (uint32_t i0 = 0; i0 < n; i0 += kDsSelThreads) {
        const uint32_t i = i0 + threadIdx.x;
        const uint32_t key = i < n ? (cache ? cache[i] : get(i)) : 0u;
        const uint32_t gt = key > T ? 1u : 0u;
        const uint32_t eq = (T != 0u && key == T) ? 1u : 0u;
        uint32_t tot;
        const uint32_t ex = ds_block_excl_scan(gt | (eq << 16), s->ws, &tot);
        const uint32_t eq_rank = base_eq + (ex >> 16);
        const bool take = gt || (eq && eq_rank < need);
        const uint32_t out = base_gt + (ex & 0xffffu) + min(eq_rank, need);
        if (i < n) emit(i, take, out);
        base_gt += tot & 0xffffu;
        base_eq += tot >> 16;
    }
    finish(base_gt + min(base_eq, need));
}

/* ------------------------------------------------------------------ index_topk */
/* keep: index_candidates' bits, a bit a block of `block` positions (bshift = log2(block) when
 * block is a power of two, else -1). */
struct DsTopkArgs {
    const float* sc;
    const int* keep;
    const int* pos;
    int* sel;
    long sr, scs, kr, kcs, ps, selr, selc;
    int M, C, K, ratio, block, bshift;
};

__device__ __forceinline__ long ds_topk_reach(const DsTopkArgs& a, long m) {
    long reach = ((long)a.pos[m * a.ps] + 1) / a.ratio;
    if (reach > a.C) reach = a.C;
    return reach < 0 ? 0 : reach;
}

/* The key of position j0 + i of a row: not a candidate outside keep's blocks or at -inf (or NaN). */
struct DsTopkKey {
    const float* row;
    const int* krow;
    long scs, kcs, j0;
    int block, bshift;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        const long j = j0 + (long)i;
        if (krow) {
            const uint32_t b = bshift >= 0 ? (uint32_t)j >> bshift : (uint32_t)j / (uint32_t)block;
            if (!(((uint32_t)krow[(long)(b >> 5) * kcs] >> (b & 31u)) & 1u)) return 0u;
        }
        const float v = row[j * scs];
        return v > -kDsInf ? ds_key(v) : 0u;
    }
};

template <class CH>
__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_kernel(DsTopkArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    if (CH::on) r2d_chain_wait();
    for (long m = blockIdx.x; m < a.M; m += gridDim.x) {
        const uint32_t n = (uint32_t)ds_topk_reach(a, m);
        const DsTopkKey get{ a.sc + m * a.sr, a.keep ? a.keep + m * a.kr : nullptr, a.scs, a.kcs, 0,
                             a.block, a.bshift };
        uint32_t* c = n <= (uint32_t)kDsCacheUse ? cache : nullptr;
        ds_select(get, n, (uint32_t)a.K, c, &s);
        int* srow = a.sel + m * a.selr;
        const long selc = a.selc;
        const int K = a.K;
        ds_emit(get, n, c, &s,
                [&](uint32_t i, bool take, uint32_t out) { if (take) srow[(long)out * selc] = (int)i; },
                [&](uint32_t tot) {
                    for (long t = (long)tot + threadIdx.x; t < K; t += kDsSelThreads) srow[t * selc] = -1;
                });
        __syncthreads();
    }
    if (CH::on) r2d_chain_done();
}

/* The decode form over long rows. Stage 1: each (chunk, row) keeps its chunk's exact top-K as
 * (key << 32 | position), in position order, and its count. A row's winner is among its chunk's
 * K best, so stage 2's top-K over the chunks in order (position order again) is the row's. */
struct DsSplitArgs {
    DsTopkArgs t;
    unsigned long long* cand;
    int* cnt;
    int nch, chunk;
};

template <class CH>
__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_split1_kernel(DsSplitArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    if (CH::on) r2d_chain_wait();
    const int c = blockIdx.x;
    const long m = blockIdx.y;
    const long j0 = (long)c * a.chunk;
    long n = ds_topk_reach(a.t, m) - j0;
    n = n < 0 ? 0 : (n > a.chunk ? a.chunk : n);
    const DsTopkKey get{ a.t.sc + m * a.t.sr, a.t.keep ? a.t.keep + m * a.t.kr : nullptr, a.t.scs,
                         a.t.kcs, j0, a.t.block, a.t.bshift };
    ds_select(get, (uint32_t)n, (uint32_t)a.t.K, cache, &s);
    unsigned long long* out = a.cand + (m * a.nch + c) * (long)a.t.K;
    int* cnt = a.cnt + m * a.nch + c;
    ds_emit(get, (uint32_t)n, cache, &s,
            [&](uint32_t i, bool take, uint32_t o) {
                if (take)
                    out[o] = ((unsigned long long)cache[i] << 32) |
                             (unsigned long long)(uint32_t)(j0 + (long)i);
            },
            [&](uint32_t tot) { if (threadIdx.x == 0) *cnt = (int)tot; });
    if (CH::on) r2d_chain_done();
}

struct DsCandKey {
    const unsigned long long* cr;
    const int* cn;
    uint32_t K;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        return (int)(i % K) < cn[i / K] ? (uint32_t)(cr[i] >> 32) : 0u;
    }
};

template <class CH>
__global__ __launch_bounds__(kDsSelThreads) void ds41_index_topk_split2_kernel(DsSplitArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    if (CH::on) r2d_chain_wait();
    for (long m = blockIdx.x; m < a.t.M; m += gridDim.x) {
        const unsigned long long* cr = a.cand + m * a.nch * (long)a.t.K;
        const uint32_t n = (uint32_t)a.nch * (uint32_t)a.t.K;
        const DsCandKey get{ cr, a.cnt + m * a.nch, (uint32_t)a.t.K };
        uint32_t* c = n <= (uint32_t)kDsCacheUse ? cache : nullptr;
        ds_select(get, n, (uint32_t)a.t.K, c, &s);
        int* srow = a.t.sel + m * a.t.selr;
        const long selc = a.t.selc;
        const int K = a.t.K;
        ds_emit(get, n, c, &s,
                [&](uint32_t i, bool take, uint32_t out) {
                    if (take) srow[(long)out * selc] = (int)(uint32_t)(cr[i] & 0xffffffffull);
                },
                [&](uint32_t tot) {
                    for (long t = (long)tot + threadIdx.x; t < K; t += kDsSelThreads) srow[t * selc] = -1;
                });
        __syncthreads();
    }
    if (CH::on) r2d_chain_done();
}

/* A single decode row, equal padded position ranges on each of four ranks.
 * The score tensor is local; the cache and candidate block mask retain global coordinates. */
constexpr int kDsPosK = 512;
struct DsPosPairsArgs {
    const float* score;
    const int* keep;
    const int* pos;
    unsigned long long* out;
    unsigned long long* scratch;
    long scs, kcs;
    int local_c, global_c, col0, ratio, nch;
};
struct DsPosKey {
    const float* row;
    const int* keep;
    long scs, kcs;
    int local0, global0;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const {
        const int j = global0 + (int)i;
        if (keep && !(((uint32_t)keep[(long)(j >> 8) * kcs] >> ((j >> 3) & 31)) & 1u)) return 0u;
        const float v = row[(long)(local0 + (int)i) * scs];
        return v > -kDsInf ? ds_key(v) : 0u;
    }
};
struct DsPackedKey {
    const unsigned long long* p;
    __device__ __forceinline__ uint32_t operator()(uint32_t i) const { return (uint32_t)(p[i] >> 32); }
};
constexpr int kDsPosChunk = 8192;
template <class CH>
__global__ __launch_bounds__(kDsSelThreads) void ds41_index_pos_pairs_kernel(DsPosPairsArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    if (CH::on) r2d_chain_wait();
    const int local0 = (int)blockIdx.x * kDsPosChunk;
    const int global0 = a.col0 + local0;
    const long reach = min((long)a.global_c, max(0L, ((long)*a.pos + 1) / a.ratio));
    const long n = max(0L, min(min((long)kDsPosChunk, (long)a.local_c - local0), reach - global0));
    const DsPosKey get{a.score, a.keep, a.scs, a.kcs, local0, global0};
    unsigned long long* out = a.nch == 1 ? a.out : a.scratch + (long)blockIdx.x * kDsPosK;
    ds_select(get, (uint32_t)n, kDsPosK, cache, &s);
    ds_emit(get, (uint32_t)n, cache, &s,
            [&](uint32_t i, bool take, uint32_t o) {
                if (take) out[o] = ((unsigned long long)cache[i] << 32) | (uint32_t)(global0 + (int)i);
            },
            [&](uint32_t tot) {
                for (uint32_t t = tot + threadIdx.x; t < kDsPosK; t += kDsSelThreads) out[t] = 0ull;
            });
    if (CH::on) r2d_chain_done();
}
/* The packed list is in global position order with zero padding after each contiguous interval.
 * The original selector's tie-to-lower-index rule is thus still tie-to-lower-global-position.
 * Keep actual selected keys for the local merge; emit I32 IDs for the final TP4 merge. */
struct DsPosMergeArgs {
    const unsigned long long* input;
    unsigned long long* pairs;
    int* sel;
    int n;
};
template <bool Pairs, class CH>
__global__ __launch_bounds__(kDsSelThreads) void ds41_index_pos_merge_kernel(DsPosMergeArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    if (CH::on) r2d_chain_wait();
    const DsPackedKey get{a.input};
    uint32_t* c = a.n <= kDsCacheUse ? cache : nullptr;
    ds_select(get, (uint32_t)a.n, kDsPosK, c, &s);
    ds_emit(get, (uint32_t)a.n, c, &s,
            [&](uint32_t i, bool take, uint32_t o) {
                if (take) {
                    if constexpr (Pairs) a.pairs[o] = a.input[i];
                    else a.sel[o] = (int)(uint32_t)a.input[i];
                }
            },
            [&](uint32_t tot) {
                for (uint32_t t = tot + threadIdx.x; t < kDsPosK; t += kDsSelThreads) {
                    if constexpr (Pairs) a.pairs[t] = 0ull;
                    else a.sel[t] = -1;
                }
            });
    if (CH::on) r2d_chain_done();
}

/* ------------------------------------------------------------------ index_candidates */
/* keep: a bit a block, word b / 32 of a row holding blocks [32 (b / 32), 32 (b / 32) + 32). */
struct DsCandArgs {
    const float* sc;
    const int* pos;
    int* keep;
    long sr, scs, ps, kr, kcs;
    int M, C, block, KB, ratio;
};

/* Block b's score: the max of its positions (std::max(cur, v): a NaN never replaces), +inf when
 * pinned. A -inf block is never kept, so it is not a candidate. */
struct DsBlockKey {
    const float* row;
    long scs, C, block, pin;
    __device__ __forceinline__ uint32_t operator()(uint32_t b) const {
        float bs = -kDsInf;
        const long j0 = (long)b * block;
        const long j1 = j0 + block < C ? j0 + block : C;
        for (long j = j0; j < j1; ++j) {
            const float v = row[j * scs];
            bs = bs < v ? v : bs;
        }
        if ((long)b == pin) bs = kDsInf;
        return bs > -kDsInf ? ds_key(bs) : 0u;
    }
};

static_assert(kDsSelThreads % 32 == 0, "index_candidates writes a wave's ballot as a keep word");

template <class CH>
__global__ __launch_bounds__(kDsSelThreads) void ds41_index_candidates_kernel(DsCandArgs a) {
    __shared__ DsSelShared s;
    __shared__ uint32_t cache[kDsCache];
    if (CH::on) r2d_chain_wait();
    const long nb = ((long)a.C + a.block - 1) / a.block;
    for (long m = blockIdx.x; m < a.M; m += gridDim.x) {
        const long reach = ((long)a.pos[m * a.ps] + 1) / a.ratio;
        const long pin = (reach >= 1 && (reach - 1) / a.block < nb) ? (reach - 1) / a.block : -1;
        const DsBlockKey get{ a.sc + m * a.sr, a.scs, a.C, a.block, pin };
        uint32_t* c = nb <= kDsCacheUse ? cache : nullptr;
        ds_select(get, (uint32_t)nb, (uint32_t)a.KB, c, &s);
        int* krow = a.keep + m * a.kr;
        const long kcs = a.kcs;
        /* ds_emit walks the blocks kDsSelThreads at a time, thread t on block i0 + t, so a wave's
         * 32 lanes hold one word's blocks and its lane 0 the word's first: the wave's ballot of
         * `take` is the word. Past the last block the lanes do not run and their bits are 0; a
         * wave whose lane 0 does not run holds no block. */
        ds_emit(get, (uint32_t)nb, c, &s,
                [&](uint32_t b, bool take, uint32_t) {
                    const uint32_t word = __builtin_amdgcn_ballot_w32(take);
                    if ((threadIdx.x & 31u) == 0u) krow[(long)(b >> 5) * kcs] = (int)word;
                },
                [&](uint32_t) {});
        __syncthreads();
    }
    if (CH::on) r2d_chain_done();
}

/* ================================================================== attn_sparse_sink */
struct DsAttnArgs {
    const uint16_t* q;
    const uint16_t* wc;
    const int* wbt;
    const int* wused;
    const uint16_t* cc;
    const int* cbt;
    const int* sel;
    const int* pos;
    const int* cu;
    const float* sink;
    uint16_t* out;
    long qr, outr, wbtr, wbtc, nwblk, cbtr, cbtc, ncblk, selr, selc, wus, ps, cs, sks;
    int nwbt, bs, ncbt, cbs, ratio, S, M, H, win, nk, nkp;
    int cslot;                                       /* compressed cache elements (LF8: bytes) a slot */
    float scale;
};

/* Selected entry c at block blk: bf16 elements, or (LF8) the E4M3 entry's bytes. */
template <bool LF8>
__device__ __forceinline__ const uint16_t* ds_cptr(const DsAttnArgs& a, long blk, long c) {
    const long off = (blk * a.cbs + (c * a.ratio) % a.cbs) * (long)a.cslot;
    return LF8 ? (const uint16_t*)((const unsigned char*)a.cc + off) : a.cc + off;
}

constexpr int kDsAttnD = 512;
__device__ __align__(16) uint16_t kDsZeroKey[kDsAttnD];

/* 16 / 2 bytes at p by a global (not flat) load. */
typedef unsigned int ds_v4u __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ds_ldg16(const uint16_t* p, int i) {
    const ds_v4u v = ((__attribute__((address_space(1))) const ds_v4u*)p)[i];
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ uint32_t ds_ldg16b(const uint16_t* p, long dcol) {
    return *(__attribute__((address_space(1))) const uint16_t*)(p + dcol);
}

/* An offset of 0 the compiler cannot see through, made after the running sums and before the
 * next 16 key bytes are unpacked: the q reads and key conversions of 8 columns cannot be hoisted
 * above the previous columns' fmas. */
template <int HS>
__device__ __forceinline__ int ds_dec_step(const float (&acc)[HS], uint32_t (&w)[4]) {
    int z;
    if constexpr (HS == 1)
        asm volatile("v_mov_b32 %0, 0" : "=v"(z), "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]) : "v"(acc[0]));
    else if constexpr (HS == 2)
        asm volatile("v_mov_b32 %0, 0" : "=v"(z), "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3])
                     : "v"(acc[0]), "v"(acc[1]));
    else if constexpr (HS == 4)
        asm volatile("v_mov_b32 %0, 0" : "=v"(z), "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3])
                     : "v"(acc[0]), "v"(acc[1]), "v"(acc[2]), "v"(acc[3]));
    else
        asm volatile("v_mov_b32 %0, 0" : "=v"(z), "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3])
                     : "v"(acc[0]), "v"(acc[1]), "v"(acc[2]), "v"(acc[3]),
                       "v"(acc[4]), "v"(acc[5]), "v"(acc[6]), "v"(acc[7]));
    return z;
}

/* The HS-head dot with q read straight from its bf16 row by scalar loads (wave-uniform
 * addresses: qw the row's words at this chunk, ho[h] head h's word offset), so the q values take
 * neither LDS bandwidth nor VGPRs. */
template <int HS>
__device__ __forceinline__ void ds_dec_dot_s(float (&acc)[HS], const uint4 (&r)[8], const uint32_t* qw,
                                             const int (&ho)[HS]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t wk[4] = { r[i].x, r[i].y, r[i].z, r[i].w };
        const int z = __builtin_amdgcn_readfirstlane(ds_dec_step<HS>(acc, wk));
        const uint32_t* qi = qw + z + i * 4;
#pragma unroll
        for (int h = 0; h < HS; ++h) {
            const uint32_t* qh = qi + ho[h];
            const uint32_t qq[4] = { qh[0], qh[1], qh[2], qh[3] };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[h] = __builtin_fmaf(bf16w_lo(qq[e]), bf16w_lo(wk[e]), acc[h]);
                acc[h] = __builtin_fmaf(bf16w_hi(qq[e]), bf16w_hi(wk[e]), acc[h]);
            }
        }
    }
}

/* Direct E4M3 -> f32 dot against scalar-loaded Q for 64 latent columns (r[0..3], scales in s)
 * without BF16 packing/unpacking through LDS. */
template <int HS>
__device__ __forceinline__ void ds_f8_dot_s(float (&acc)[HS], const uint4 (&r)[4], uint32_t s,
                                            const float* se4, const uint32_t* qw,
                                            const int (&ho)[HS]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float sc = se4[(s >> (8 * i)) & 0xffu];
        uint32_t cw[4] = { r[i].x, r[i].y, r[i].z, r[i].w };
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint32_t wsub[4] = { cw[sub * 2], cw[sub * 2 + 1], 0u, 0u };
            const int z = __builtin_amdgcn_readfirstlane(ds_dec_step<HS>(acc, wsub));
            const float kf[8] = {
                se4[wsub[0] & 0xffu] * sc, se4[(wsub[0] >> 8) & 0xffu] * sc,
                se4[(wsub[0] >> 16) & 0xffu] * sc, se4[wsub[0] >> 24] * sc,
                se4[wsub[1] & 0xffu] * sc, se4[(wsub[1] >> 8) & 0xffu] * sc,
                se4[(wsub[1] >> 16) & 0xffu] * sc, se4[wsub[1] >> 24] * sc,
            };
            const uint32_t* qi = qw + z + i * 8 + sub * 4;
#pragma unroll
            for (int h = 0; h < HS; ++h) {
                const uint32_t* qh = qi + ho[h];
                const uint32_t qq[4] = { qh[0], qh[1], qh[2], qh[3] };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[h] = __builtin_fmaf(bf16w_lo(qq[e]), kf[2 * e], acc[h]);
                    acc[h] = __builtin_fmaf(bf16w_hi(qq[e]), kf[2 * e + 1], acc[h]);
                }
            }
        }
    }
}

/* Direct-load 4x16B E4M3 or BF16 helper for 32 latent columns (c multiple of 4). */
__device__ __forceinline__ void ds_dual_ld4(uint4 (&r)[4], uint32_t& s, const uint16_t* p, int c, bool f8) {
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = ds_gld16(p, f8 ? c * 8 + (i & 1) * 16 : (c + i) * 16);
    s = f8 ? ds_ldg16b((const uint16_t*)((const unsigned char*)p + kDsLatScales + c / 2), 0) : 0u;
}
__device__ __forceinline__ void ds_dual_cvt4(uint4 (&o)[4], const uint4 (&r)[4], uint32_t s, bool f8) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 w = r[i >> 1];
        const uint4 x = ds_f8x8((i & 1) ? w.z : w.x, (i & 1) ? w.w : w.y, ds_e4m3s(s >> (8 * (i >> 1))));
        o[i] = f8 ? x : r[i];
    }
}
template <int HS>
__device__ __forceinline__ void ds_dec_dot_s4(float (&acc)[HS], const uint4 (&r)[4], const uint32_t* qw,
                                              const int (&ho)[HS]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t wk[4] = { r[i].x, r[i].y, r[i].z, r[i].w };
        const int z = __builtin_amdgcn_readfirstlane(ds_dec_step<HS>(acc, wk));
        const uint32_t* qi = qw + z + i * 4;
#pragma unroll
        for (int h = 0; h < HS; ++h) {
            const uint32_t* qh = qi + ho[h];
            const uint32_t qq[4] = { qh[0], qh[1], qh[2], qh[3] };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[h] = __builtin_fmaf(bf16w_lo(qq[e]), bf16w_lo(wk[e]), acc[h]);
                acc[h] = __builtin_fmaf(bf16w_hi(qq[e]), bf16w_hi(wk[e]), acc[h]);
            }
        }
    }
}

__host__ __device__ constexpr long ds_attn_lds_bytes(int nkp, int hg, bool lf8) {
    return ((long)nkp * 8 + (long)hg * nkp * 4 + (long)hg * 8 + 15) / 16 * 16 +
           (lf8 ? 256L * 4L : 0L);
}

/* Workgroup (d half, head group, row). LDS: the row's key pointers (kDsZeroKey = no key),
 * scores then p [HG][nkp], max and den [HG], and (LF8) se4 [256].
 * Compacted below 32 KiB for HG=8, nk=640 so 2 workgroups/CU stay resident; reads keys directly
 * with double-buffered 64B global loads and Q via wave-uniform scalar loads. */
template <int HG, int DS, bool LF8, class CH>
__global__ __launch_bounds__(256, 2) void ds41_attn_sparse_sink_kernel(DsAttnArgs a) {
    constexpr int D = kDsAttnD, NW = 8, DPT = D / DS / 256;
    static_assert(DPT == 1 || DPT == 2, "one or two columns a thread");
    if (CH::on) r2d_chain_wait();
    const uint16_t** kp = (const uint16_t**)r2d_ds41_sparse_dyn;
    float* sp = (float*)(r2d_ds41_sparse_dyn + (long)a.nkp * 8);
    float* smx = sp + (long)HG * a.nkp;
    float* sden = smx + HG;
    const long se4_off = ((long)a.nkp * 8 + (long)HG * a.nkp * 4 + (long)HG * 8 + 15) / 16 * 16;
    float* se4 = (float*)(r2d_ds41_sparse_dyn + se4_off);
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int hg0 = blockIdx.y * HG;
    const int hmax = min(HG, a.H - hg0);
    const int dcol = blockIdx.x * (D / DS) + tid * DPT;
    const uint16_t* zero = kDsZeroKey;
    if constexpr (LF8) se4[tid] = ds_e4m3s((uint32_t)tid);
    for (long m = blockIdx.z; m < a.M; m += gridDim.z) {
        /* ---- the row's keys, in libref's order: the window, then the selections */
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, m);
        const long p = a.pos[m * a.ps];
        long lr = (long)a.cu[(long)(s + 1) * a.cs] - 1;
        lr = lr < 0 ? 0 : (lr >= a.M ? a.M - 1 : lr);
        const long last = a.pos[lr * a.ps];
        const long first = last + 1 - (long)a.wused[(long)s * a.wus];
        for (int k = tid; k < a.nkp; k += 256) {
            const uint16_t* ptr = zero;
            if (k < a.win) {
                const long j = p - a.win + 1 + k, r = j - first;
                if (j >= 0 && r >= 0 && r / a.bs < a.nwbt) {
                    const long blk = a.wbt[(long)s * a.wbtr + (r / a.bs) * a.wbtc];
                    if (blk >= 0 && blk < a.nwblk) ptr = a.wc + (blk * a.bs + r % a.bs) * (long)D;
                }
            } else if (k < a.nk) {
                const long c = a.sel[m * a.selr + (long)(k - a.win) * a.selc];
                if (c >= 0 && (c * a.ratio) / a.cbs < a.ncbt) {
                    const long blk = a.cbt[(long)s * a.cbtr + ((c * a.ratio) / a.cbs) * a.cbtc];
                    if (blk >= 0 && blk < a.ncblk)
                        ptr = ds_cptr<LF8>(a, blk, c);
                }
            }
            kp[k] = ptr;
        }
        __syncthreads();

        /* ---- scores: one lane per key, direct double-buffered global key loads + scalar Q */
        {
            const uint32_t* qw = (const uint32_t*)(a.q + m * a.qr) + (long)hg0 * (D / 2);
            int ho[HG];
#pragma unroll
            for (int h = 0; h < HG; ++h) ho[h] = (h < hmax ? h : 0) * (D / 2);
            for (int kb = wave * 32; kb < a.nk; kb += NW * 32) {
                const int k = kb + lane;
                const uint16_t* kk = k < a.nk ? kp[k] : zero;
                const bool have = kk != zero;
                float acc[HG];
#pragma unroll
                for (int h = 0; h < HG; ++h) acc[h] = 0.0f;
                if constexpr (LF8) {
                    if ((a.win & 31) == 0) {
                        const bool f8_u = kb >= a.win;
                        if (f8_u) {
                            uint4 ra[4], rb[4];
                            uint32_t sa, sb;
                            ds_f8_ld4(ra, sa, kk, 0);
#pragma unroll 1
                            for (int c = 0; c < D / 8; c += 16) {
                                ds_f8_ld4(rb, sb, kk, c + 8);
                                ds_f8_dot_s<HG>(acc, ra, sa, se4, qw + c * 4, ho);
                                const int cn = c + 16 < D / 8 ? c + 16 : c;
                                ds_f8_ld4(ra, sa, kk, cn);
                                ds_f8_dot_s<HG>(acc, rb, sb, se4, qw + (c + 8) * 4, ho);
                            }
                        } else {
                            uint4 ra[4], rb[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) ra[i] = ds_ldg16(kk, i);
#pragma unroll 1
                            for (int c = 0; c < D / 8; c += 8) {
#pragma unroll
                                for (int i = 0; i < 4; ++i) rb[i] = ds_ldg16(kk, c + 4 + i);
                                ds_dec_dot_s4<HG>(acc, ra, qw + c * 4, ho);
                                const int cn = c + 8 < D / 8 ? c + 8 : c;
#pragma unroll
                                for (int i = 0; i < 4; ++i) ra[i] = ds_ldg16(kk, cn + i);
                                ds_dec_dot_s4<HG>(acc, rb, qw + (c + 4) * 4, ho);
                            }
                        }
                    } else {
                        const bool f8 = k >= a.win;
                        uint4 ra[4], rb[4], x[4];
                        uint32_t sa, sb;
                        ds_dual_ld4(ra, sa, kk, 0, f8);
#pragma unroll 1
                        for (int c = 0; c < D / 8; c += 8) {
                            ds_dual_ld4(rb, sb, kk, c + 4, f8);
                            ds_dual_cvt4(x, ra, sa, f8);
                            ds_dec_dot_s4<HG>(acc, x, qw + c * 4, ho);
                            const int cn = c + 8 < D / 8 ? c + 8 : c;
                            ds_dual_ld4(ra, sa, kk, cn, f8);
                            ds_dual_cvt4(x, rb, sb, f8);
                            ds_dec_dot_s4<HG>(acc, x, qw + (c + 4) * 4, ho);
                        }
                    }
                } else {
                    uint4 ra[4], rb[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) ra[i] = ds_ldg16(kk, i);
#pragma unroll 1
                    for (int c = 0; c < D / 8; c += 8) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) rb[i] = ds_ldg16(kk, c + 4 + i);
                        ds_dec_dot_s4<HG>(acc, ra, qw + c * 4, ho);
                        const int cn = c + 8 < D / 8 ? c + 8 : c;
#pragma unroll
                        for (int i = 0; i < 4; ++i) ra[i] = ds_ldg16(kk, cn + i);
                        ds_dec_dot_s4<HG>(acc, rb, qw + (c + 4) * 4, ho);
                    }
                }
                if (k < a.nk) {
#pragma unroll
                    for (int h = 0; h < HG; ++h)
                        sp[(long)h * a.nkp + k] = have ? acc[h] * a.scale : -kDsInf;
                }
            }
        }
        __syncthreads();

        /* ---- per head (one wave each): max floored at -1e30, then p in place (0 for no key) */
        if (wave < HG) {
            float* sh = sp + (long)wave * a.nkp;
            float mx = -1e30f;
            for (int k = lane; k < a.nk; k += 32) {
                const float v = sh[k];
                mx = mx < v ? v : mx;
            }
            mx = r2d_wave_max(mx);
            for (int k = lane; k < a.nkp; k += 32)
                sh[k] = (k < a.nk && kp[k] != zero) ? ds_expf(sh[k] - mx) : 0.0f;
            if (lane == 0) smx[wave] = mx;
        }
        __syncthreads();

        /* ---- sum p k and sum p, key by key in libref's order with branch-free 4-key loads */
        float acc[HG][DPT], den[HG];
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            den[h] = 0.0f;
#pragma unroll
            for (int d = 0; d < DPT; ++d) acc[h][d] = 0.0f;
        }
        int k = 0;
        for (; k + 7 < a.nkp; k += 8) {
            const uint16_t* p[8] = { kp[k],     kp[k + 1], kp[k + 2], kp[k + 3],
                                     kp[k + 4], kp[k + 5], kp[k + 6], kp[k + 7] };
            const bool nz0 = !(p[0] == zero && p[1] == zero && p[2] == zero && p[3] == zero);
            const bool nz1 = !(p[4] == zero && p[5] == zero && p[6] == zero && p[7] == zero);
            if (!nz0 && !nz1) continue;
            float kv[8][DPT];
            if constexpr (LF8) {
                if (k >= a.win) {
                    uint32_t c8[8], sc8[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const unsigned char* b = (const unsigned char*)p[u];
                        if constexpr (DPT == 2) c8[u] = ds_ldg16b((const uint16_t*)(b + dcol), 0);
                        else c8[u] = (uint32_t)ds_gld8(b, dcol);
                        sc8[u] = ds_gld8(b, kDsLatScales + (dcol >> 4));
                    }
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float sc = se4[sc8[u]];
                        kv[u][0] = se4[c8[u] & 0xffu] * sc;
                        if constexpr (DPT == 2) kv[u][1] = se4[c8[u] >> 8] * sc;
                    }
                } else if (k + 7 < a.win) {
                    uint32_t w8[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        if constexpr (DPT == 2) w8[u] = ds_gld32(p[u], (long)dcol * 2);
                        else w8[u] = ds_ldg16b(p[u], dcol);
                    }
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        kv[u][0] = bf16w_lo(w8[u]);
                        if constexpr (DPT == 2) kv[u][1] = bf16w_hi(w8[u]);
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float2 k2 = p[u] != zero
                                              ? ds_kcols_lds<DPT, true>(p[u], dcol, k + u >= a.win, se4)
                                              : make_float2(0.0f, 0.0f);
                        kv[u][0] = k2.x;
                        if constexpr (DPT == 2) kv[u][1] = k2.y;
                    }
                }
            } else {
                uint32_t w8[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if constexpr (DPT == 2) w8[u] = ds_gld32(p[u], (long)dcol * 2);
                    else w8[u] = ds_ldg16b(p[u], dcol);
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    kv[u][0] = bf16w_lo(w8[u]);
                    if constexpr (DPT == 2) kv[u][1] = bf16w_hi(w8[u]);
                }
            }
            auto pv4_accum = [&](int kbase, int koffs) {
#pragma unroll
                for (int h = 0; h < HG; ++h) {
                    const float4 pv = *(const float4*)(sp + (long)h * a.nkp + kbase);
                    const float pk[4] = { pv.x, pv.y, pv.z, pv.w };
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
#pragma unroll
                        for (int d = 0; d < DPT; ++d) {
                            const float prod = pk[u] * kv[koffs + u][d];
                            acc[h][d] = acc[h][d] + prod;
                        }
                    }
                    if (wave == 0) {
#pragma unroll
                        for (int u = 0; u < 4; ++u) den[h] = den[h] + pk[u];
                    }
                }
            };
            if (nz0) pv4_accum(k, 0);
            if (nz1) pv4_accum(k + 4, 4);
        }
        for (; k < a.nkp; k += 4) {
            const uint16_t* p[4] = { kp[k], kp[k + 1], kp[k + 2], kp[k + 3] };
            if (p[0] == zero && p[1] == zero && p[2] == zero && p[3] == zero) continue;
            float kv[4][DPT];
            if constexpr (LF8) {
                if (k >= a.win) {
                    uint32_t c4[4], sc4[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const unsigned char* b = (const unsigned char*)p[u];
                        if constexpr (DPT == 2) c4[u] = ds_ldg16b((const uint16_t*)(b + dcol), 0);
                        else c4[u] = (uint32_t)ds_gld8(b, dcol);
                        sc4[u] = ds_gld8(b, kDsLatScales + (dcol >> 4));
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float sc = se4[sc4[u]];
                        kv[u][0] = se4[c4[u] & 0xffu] * sc;
                        if constexpr (DPT == 2) kv[u][1] = se4[c4[u] >> 8] * sc;
                    }
                } else if (k + 3 < a.win) {
                    uint32_t w4[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        if constexpr (DPT == 2) w4[u] = ds_gld32(p[u], (long)dcol * 2);
                        else w4[u] = ds_ldg16b(p[u], dcol);
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        kv[u][0] = bf16w_lo(w4[u]);
                        if constexpr (DPT == 2) kv[u][1] = bf16w_hi(w4[u]);
                    }
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 k2 = p[u] != zero
                                              ? ds_kcols_lds<DPT, true>(p[u], dcol, k + u >= a.win, se4)
                                              : make_float2(0.0f, 0.0f);
                        kv[u][0] = k2.x;
                        if constexpr (DPT == 2) kv[u][1] = k2.y;
                    }
                }
            } else {
                uint32_t w4[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if constexpr (DPT == 2) w4[u] = ds_gld32(p[u], (long)dcol * 2);
                    else w4[u] = ds_ldg16b(p[u], dcol);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    kv[u][0] = bf16w_lo(w4[u]);
                    if constexpr (DPT == 2) kv[u][1] = bf16w_hi(w4[u]);
                }
            }
#pragma unroll
            for (int h = 0; h < HG; ++h) {
                const float4 pv = *(const float4*)(sp + (long)h * a.nkp + k);
                const float pk[4] = { pv.x, pv.y, pv.z, pv.w };
#pragma unroll
                for (int u = 0; u < 4; ++u) {
#pragma unroll
                    for (int d = 0; d < DPT; ++d) {
                        const float prod = pk[u] * kv[u][d];
                        acc[h][d] = acc[h][d] + prod;
                    }
                }
                if (wave == 0) {
#pragma unroll
                    for (int u = 0; u < 4; ++u) den[h] = den[h] + pk[u];
                }
            }
        }
        if (wave == 0 && lane < hmax) {
            float dn = den[0];
#pragma unroll
            for (int h = 1; h < HG; ++h)
                if (lane == h) dn = den[h];
            sden[lane] = dn + ds_expf(a.sink[(long)(hg0 + lane) * a.sks] - smx[lane]);
        }
        __syncthreads();
        uint16_t* orow = a.out + m * a.outr + (long)hg0 * D + dcol;
#pragma unroll
        for (int h = 0; h < HG; ++h) {
            if (h >= hmax) break;
            const float dn = sden[h];
            if constexpr (DPT == 2) {
                const uint32_t lo = ds_bf16_bits(acc[h][0] / dn), hi = ds_bf16_bits(acc[h][DPT - 1] / dn);
                *(uint32_t*)(orow + (long)h * D) = lo | (hi << 16);
            } else {
                orow[(long)h * D] = (uint16_t)ds_bf16_bits(acc[h][0] / dn);
            }
        }
        __syncthreads();
    }
    if (CH::on) r2d_chain_done();
}

/* ================================================================== attn_sparse_sink, decode band
 *
 * Passes of at most kWmRows rows (decode, speculative verify) run the chains of the kernel above,
 * each in its order and with its roundings, so its bits; only which thread runs a chain changes.
 * (Where two NaNs of different sign meet in one add, which one propagates follows the operand order
 * the compiler picked, in the kernel above as here: such outputs are NaN in both, their sign bit
 * may differ.) A workgroup is a (head group of HG, row) of NT threads:
 *   keys     the row's key pointers in LDS (a zero row for no key), q as f32 in LDS, the expf
 *            table, the sinks.
 *   scores   a lane a key, HS heads at a time: each dot in d order, the key read straight from
 *            global 16 bytes at a time, two 128-byte lines in flight, q broadcast from LDS (four
 *            heads: from its bf16 row by scalar loads). Each
 *            wave keeps its 32 keys' maximum per head (floored at -1e30; a NaN score never wins,
 *            as in `mx < v ? v : mx`); the max is order-free, a -0/+0 choice included (s - max
 *            and sink - max give the same exp either way).
 *   softmax  p = glibc expf(s - max), a thread a key.
 *   PV       a thread owns DPT latent columns x HPT heads and sums p k over the keys in key order;
 *            sum p, key by key, in the first wave of each head part. The keys come either straight
 *            from global (PVD: a wave walks 32-key blocks, one block's loads in flight, no barrier)
 *            or through LDS tiles of NT/64 keys (a thread one 16-byte piece, P tiles in flight in
 *            registers, a barrier a tile). A no-key slot adds p = 0 times a zero row: +0, which
 *            leaves a sum that starts at +0 unchanged.
 * No global load may sit under a branch: the wait-count pass then waits for every load in flight
 * (s_wait_loadcnt 0) and the pipelining is gone; loads past the end read the zero row instead. */
/* ---- */

struct DsDecLds {
    long kp, sp, smx, sden, tab, u, sq, bmax, total;
};
/* nkq: keys rounded up to 32. kp [nkq] pointers, sp [HG][nkq] scores then p, smx / sden [HG] (sden
 * holds the sinks until the den), tab the 32 doubles of the expf table; then, in one region,
 * sq [HG][512] q and bmax [HG][nkq/32] block maxima (scores) or the two key tiles of a tiled PV
 * (2 x nt x 16 bytes; nt = 0 for the direct PV). */
__host__ __device__ constexpr DsDecLds ds_dec_lds(int nkq, int hg, int nt) {
    DsDecLds l{};
    l.kp = 0;
    l.sp = (long)nkq * 8;
    l.smx = l.sp + (long)hg * nkq * 4;
    l.sden = l.smx + (long)hg * 4;
    l.tab = (l.sden + (long)hg * 4 + 15) / 16 * 16;
    l.u = l.tab + 32 * 8;
    l.sq = l.u;
    const long sq_bytes = hg >= 4 ? 0L : (long)hg * kDsAttnD * 4;
    l.bmax = l.sq + sq_bytes;
    const long sc = l.bmax + (long)hg * (nkq / 32) * 4, pv = l.u + 2L * nt * 16;
    l.total = sc > pv ? sc : pv;
    return l;
}

/* ds_expf with the table read from `tab` (an LDS copy of kDsExp2fTab): the same operations. */
__device__ __forceinline__ float ds_expf_tab(float x, const unsigned long long* tab) {
    const uint32_t ux = __float_as_uint(x);
    const uint32_t abstop = (ux >> 20) & 0x7ffu;
    if (abstop >= 0x42bu) {
        if (ux == 0xff800000u) return 0.0f;
        if (abstop >= 0x7f8u) return x + x;
        if (x > 0x1.62e42ep6f) return kDsInf;
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = (double)x;
    double z = 0x1.71547652b82fep+5 * xd;
    double kd = z + 0x1.8p+52;
    const unsigned long long ki = (unsigned long long)__double_as_longlong(kd);
    kd -= 0x1.8p+52;
    const double r = z - kd;
    unsigned long long t = tab[ki % 32];
    t += ki << 47;
    const double s = __longlong_as_double((long long)t);
    z = 0x1.c6af84b912394p-20 * r + 0x1.ebfce50fac4f3p-13;
    const double r2 = r * r;
    double y = 0x1.62e42ff0c52d6p-6 * r + 1.0;
    y = z * r2 + y;
    y = y * s;
    return (float)y;
}

/* ds_dec_step / ds_dec_dot_s moved above ds41_attn_sparse_sink_kernel. */

/* 64 latent columns of one key (8 x 16 bytes) into the HS dots, in d order. With more than one
 * head, step i+1's q reads go out (behind the fence of step i-1's sums) before step i's fmas. */
template <int HS>
__device__ __forceinline__ void ds_dec_dot(float (&acc)[HS], const uint4 (&r)[8], const float* qp) {
    static_assert(HS == 1 || HS == 2 || HS == 4, "head subgroup");
    if constexpr (HS == 1) {
        /* one head: 64 hoisted q floats fit (no spill), and the hoist hides the LDS latency */
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t wk[4] = { r[i].x, r[i].y, r[i].z, r[i].w };
            const float4 qa = *(const float4*)(qp + i * 8);
            const float4 qb = *(const float4*)(qp + i * 8 + 4);
            const float qv[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[0] = __builtin_fmaf(qv[2 * e], bf16w_lo(wk[e]), acc[0]);
                acc[0] = __builtin_fmaf(qv[2 * e + 1], bf16w_hi(wk[e]), acc[0]);
            }
        }
    } else {
        float4 qc[HS][2], qn[HS][2];
        uint32_t wc[4] = { r[0].x, r[0].y, r[0].z, r[0].w }, wn[4];
        {
            const float* qi = qp + ds_dec_step<HS>(acc, wc);
#pragma unroll
            for (int h = 0; h < HS; ++h) {
                qc[h][0] = *(const float4*)(qi + h * kDsAttnD);
                qc[h][1] = *(const float4*)(qi + h * kDsAttnD + 4);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i + 1 < 8) {
                wn[0] = r[i + 1].x; wn[1] = r[i + 1].y; wn[2] = r[i + 1].z; wn[3] = r[i + 1].w;
                const float* qi = qp + ds_dec_step<HS>(acc, wn) + (i + 1) * 8;
#pragma unroll
                for (int h = 0; h < HS; ++h) {
                    qn[h][0] = *(const float4*)(qi + h * kDsAttnD);
                    qn[h][1] = *(const float4*)(qi + h * kDsAttnD + 4);
                }
            }
#pragma unroll
            for (int h = 0; h < HS; ++h) {
                const float qv[8] = { qc[h][0].x, qc[h][0].y, qc[h][0].z, qc[h][0].w,
                                      qc[h][1].x, qc[h][1].y, qc[h][1].z, qc[h][1].w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[h] = __builtin_fmaf(qv[2 * e], bf16w_lo(wc[e]), acc[h]);
                    acc[h] = __builtin_fmaf(qv[2 * e + 1], bf16w_hi(wc[e]), acc[h]);
                }
            }
            if (i + 1 < 8) {
#pragma unroll
                for (int h = 0; h < HS; ++h) { qc[h][0] = qn[h][0]; qc[h][1] = qn[h][1]; }
#pragma unroll
                for (int e = 0; e < 4; ++e) wc[e] = wn[e];
            }
        }
    }
}

/* ds_dec_dot_s / ds_f8_dot_s defined above. */

/* Four keys (their DPT columns in kw) into the HPT heads' sums p k, and sum p in the den wave,
 * each chain in key order (libref's mul, then add). */
template <int HPT, int DPT>
__device__ __forceinline__ void ds_dec_pv4(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kw)[4],
                                           const float* ph, int nkq, int k0, bool dw) {
    float kf[4][DPT];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        kf[u][0] = bf16w_lo(kw[u]);
        if constexpr (DPT == 2) kf[u][DPT - 1] = bf16w_hi(kw[u]);
    }
#pragma unroll
    for (int j = 0; j < HPT; ++j) {
        const float4 pv = *(const float4*)(ph + (long)j * nkq + k0);
        const float pk[4] = { pv.x, pv.y, pv.z, pv.w };
#pragma unroll
        for (int u = 0; u < 4; ++u) {
#pragma unroll
            for (int d = 0; d < DPT; ++d) {
                const float prod = pk[u] * kf[u][d];
                acc[j][d] = acc[j][d] + prod;
            }
        }
        if (dw) {
#pragma unroll
            for (int u = 0; u < 4; ++u) den[j] = den[j] + pk[u];
        }
    }
}

/* The DPT columns at dcol of the 32 keys whose pointers lanes 0..31 hold (a wave-uniform pointer a
 * key, through readlane), straight from global. */
template <int DPT>
__device__ __forceinline__ void ds_dec_pvld(uint32_t (&kv)[32], const uint16_t* lp, int dcol) {
    const unsigned long long v = (unsigned long long)lp;
    const int lo = (int)(uint32_t)v, hi = (int)(uint32_t)(v >> 32);
#pragma unroll
    for (int u = 0; u < 32; ++u) {
        const unsigned long long pu = ((unsigned long long)(uint32_t)__builtin_amdgcn_readlane(hi, u) << 32) |
                                      (uint32_t)__builtin_amdgcn_readlane(lo, u);
        const uint16_t* p = (const uint16_t*)pu + dcol;
        if constexpr (DPT == 2) kv[u] = *(__attribute__((address_space(1))) const uint32_t*)p;
        else kv[u] = ldg_u16(p);
    }
}

template <int HPT, int DPT>
__device__ __forceinline__ void ds_dec_pvsum(float (&acc)[HPT][DPT], float (&den)[HPT], const uint32_t (&kv)[32],
                                             const float* ph, int nkq, int k0, bool dw) {
#pragma unroll
    for (int u0 = 0; u0 < 32; u0 += 4) {
        const uint32_t kw[4] = { kv[u0], kv[u0 + 1], kv[u0 + 2], kv[u0 + 3] };
        ds_dec_pv4<HPT, DPT>(acc, den, kw, ph, nkq, k0 + u0, dw);
    }
}


/* LF8: a tile piece's raw bytes (a bf16 row's 16 or an E4M3 entry's 16 code bytes and its scale
 * byte), the same loads on every lane; ds_tile_cvt widens the piece at the LDS store. */
template <bool LF8>
__device__ __forceinline__ void ds_tile_ld(uint4& r, uint32_t& s, const uint16_t* p, int lc, bool f8) {
    if constexpr (!LF8) {
        r = ds_ldg16(p, lc);
    } else {
        r = ds_gld16(p, f8 ? (lc >> 1) * 16 : lc * 16);
        s = ds_gld8(p, f8 ? kDsLatScales + (lc >> 1) : 0);
    }
}
template <bool LF8>
__device__ __forceinline__ uint4 ds_tile_cvt(uint4 r, uint32_t s, int lc, bool f8) {
    if constexpr (!LF8) return r;
    const uint4 x = ds_f8x8((lc & 1) ? r.z : r.x, (lc & 1) ? r.w : r.y, ds_e4m3s(s));
    return f8 ? x : r;
}

template <int HG, int NT, int DPT, int P, bool PVD, bool LF8, class CH>
__global__ __launch_bounds__(NT) void ds41_attn_dec_kernel(DsAttnArgs a) {
    if (CH::on) r2d_chain_wait();
    constexpr int D = kDsAttnD, NW = NT / 32, NCG = D / DPT, TK = NT / 64;
    constexpr int NHP = (NT / NCG) < HG ? (NT / NCG) : HG;   /* head parts in PV */
    constexpr int HPT = HG / NHP;                           /* heads a PV thread */
    constexpr int HS = HG < 4 ? HG : 4, NSG = HG / HS;      /* heads a score task, tasks a key block */
    constexpr bool QS = HS == 4;                            /* q by scalar loads in the scores */
    static_assert(HG % HS == 0, "head subgroups");
    static_assert(NT % 64 == 0 && 32 % TK == 0 && TK % 4 == 0 && NT >= NCG && HG % NHP == 0 &&
                  (DPT == 1 || DPT == 2) && P >= 1, "layout");
    static_assert(!(LF8 && PVD), "an E4M3 latent takes the tiled PV");
    const int nkq = (a.nk + 31) / 32 * 32, nkb = nkq / 32, ntl = nkq / TK;
    const DsDecLds L = ds_dec_lds(nkq, HG, PVD ? 0 : NT);
    const uint16_t** kp = (const uint16_t**)(r2d_ds41_sparse_dyn + L.kp);
    float* sp = (float*)(r2d_ds41_sparse_dyn + L.sp);
    float* sq = (float*)(r2d_ds41_sparse_dyn + L.sq);
    float* bmax = (float*)(r2d_ds41_sparse_dyn + L.bmax);
    float* smx = (float*)(r2d_ds41_sparse_dyn + L.smx);
    float* sden = (float*)(r2d_ds41_sparse_dyn + L.sden);
    unsigned long long* tab = (unsigned long long*)(r2d_ds41_sparse_dyn + L.tab);
    unsigned char* tiles = r2d_ds41_sparse_dyn + L.u;
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5));
    const int hg0 = blockIdx.x * HG;
    const int hmax = min(HG, a.H - hg0);
    const long m = blockIdx.y;
    const uint16_t* zero = kDsZeroKey;

    /* ---- the row's keys, in libref's order: the window, then the selections */
    {
        const int s = ds_seq_of_row(a.cu, a.cs, a.S, m);
        const long p = a.pos[m * a.ps];
        long lr = (long)a.cu[(long)(s + 1) * a.cs] - 1;
        lr = lr < 0 ? 0 : (lr >= a.M ? a.M - 1 : lr);
        const long last = a.pos[lr * a.ps];
        const long first = last + 1 - (long)a.wused[(long)s * a.wus];
        for (int k = tid; k < nkq; k += NT) {
            const uint16_t* ptr = zero;
            if (k < a.win) {
                const long j = p - a.win + 1 + k, r = j - first;
                if (j >= 0 && r >= 0 && r / a.bs < a.nwbt) {
                    const long blk = a.wbt[(long)s * a.wbtr + (r / a.bs) * a.wbtc];
                    if (blk >= 0 && blk < a.nwblk) ptr = a.wc + (blk * a.bs + r % a.bs) * (long)D;
                }
            } else if (k < a.nk) {
                const long c = a.sel[m * a.selr + (long)(k - a.win) * a.selc];
                if (c >= 0 && (c * a.ratio) / a.cbs < a.ncbt) {
                    const long blk = a.cbt[(long)s * a.cbtr + ((c * a.ratio) / a.cbs) * a.cbtc];
                    if (blk >= 0 && blk < a.ncblk)
                        ptr = ds_cptr<LF8>(a, blk, c);
                }
            }
            kp[k] = ptr;
        }
        const uint32_t* qrow = (const uint32_t*)(a.q + m * a.qr) + (long)hg0 * (D / 2);
        for (int i = tid; i < (QS ? 0 : HG * (D / 2)); i += NT) {
            const int h = i / (D / 2), c = i % (D / 2);
            const uint32_t w = qrow[(long)(h < hmax ? h : 0) * (D / 2) + c];
            *(float2*)(sq + h * D + 2 * c) = make_float2(bf16w_lo(w), bf16w_hi(w));
        }
        if (tid < 32) tab[tid] = kDsExp2fTab[tid];
        if (tid < hmax) sden[tid] = a.sink[(long)(hg0 + tid) * a.sks];   /* the sinks, until the den */
    }
    lds_barrier();

    /* ---- scores: a lane a key, every dot in d order. A wave task is (32 keys, HS heads); the
     * NSG tasks of a key block go to neighbouring waves, so the block's second read hits L0.
     * Four heads read q by scalar loads (QS; LDS-bound otherwise), fewer from LDS. */
    for (int t = wave; t < nkb * NSG; t += NW) {
        const int kb = t / NSG, g = t % NSG;
        const int k = kb * 32 + lane;
        const uint16_t* kk = kp[k];
        const bool have = kk != zero;
        const float* qg = sq + g * HS * D;
        float acc[HS];
#pragma unroll
        for (int h = 0; h < HS; ++h) acc[h] = 0.0f;
        const uint32_t* qw = (const uint32_t*)(a.q + m * a.qr) + (long)hg0 * (D / 2);
        int ho[HS];
#pragma unroll
        for (int h = 0; h < HS; ++h) ho[h] = (g * HS + h < hmax ? g * HS + h : 0) * (D / 2);
        if constexpr (LF8) {
            if ((a.win & 31) == 0) {
                const bool f8_u = __builtin_amdgcn_readfirstlane((int)(kb * 32 >= a.win)) != 0;
                if (f8_u) {
                    uint4 ra[4], rb[4], x[8];
                    uint32_t sa, sb;
                    ds_f8_ld4(ra, sa, kk, 0);
#pragma unroll 1
                    for (int c = 0; c < D / 8; c += 16) {
                        ds_f8_ld4(rb, sb, kk, c + 8);
                        ds_f8_cvt8(x, ra, sa);
                        if constexpr (QS) ds_dec_dot_s<HS>(acc, x, qw + c * 4, ho);
                        else ds_dec_dot<HS>(acc, x, qg + c * 8);
                        const int cn = c + 16 < D / 8 ? c + 16 : c;
                        ds_f8_ld4(ra, sa, kk, cn);
                        ds_f8_cvt8(x, rb, sb);
                        if constexpr (QS) ds_dec_dot_s<HS>(acc, x, qw + (c + 8) * 4, ho);
                        else ds_dec_dot<HS>(acc, x, qg + (c + 8) * 8);
                    }
                } else {
                    uint4 ra[8], rb[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) ra[i] = ds_ldg16(kk, i);
#pragma unroll 1
                    for (int c = 0; c < D / 8; c += 16) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) rb[i] = ds_ldg16(kk, c + 8 + i);
                        if constexpr (QS) ds_dec_dot_s<HS>(acc, ra, qw + c * 4, ho);
                        else ds_dec_dot<HS>(acc, ra, qg + c * 8);
                        const int cn = c + 16 < D / 8 ? c + 16 : c;
#pragma unroll
                        for (int i = 0; i < 8; ++i) ra[i] = ds_ldg16(kk, cn + i);
                        if constexpr (QS) ds_dec_dot_s<HS>(acc, rb, qw + (c + 8) * 4, ho);
                        else ds_dec_dot<HS>(acc, rb, qg + (c + 8) * 8);
                    }
                }
            } else {
                /* The same chain on the widened words: both formats' loads on every lane (dual), the
                 * widening after the previous chunk's dots. */
                const bool f8 = k >= a.win;
                uint4 ra[8], rb[8], x[8];
                uint32_t sa, sb;
                ds_dual_ld8(ra, sa, kk, 0, f8);
#pragma unroll 1
                for (int c = 0; c < D / 8; c += 16) {
                    ds_dual_ld8(rb, sb, kk, c + 8, f8);
                    ds_dual_cvt8(x, ra, sa, f8);
                    if constexpr (QS) ds_dec_dot_s<HS>(acc, x, qw + c * 4, ho);
                    else ds_dec_dot<HS>(acc, x, qg + c * 8);
                    const int cn = c + 16 < D / 8 ? c + 16 : c;
                    ds_dual_ld8(ra, sa, kk, cn, f8);
                    ds_dual_cvt8(x, rb, sb, f8);
                    if constexpr (QS) ds_dec_dot_s<HS>(acc, x, qw + (c + 8) * 4, ho);
                    else ds_dec_dot<HS>(acc, x, qg + (c + 8) * 8);
                }
            }
        } else {
        uint4 ra[8], rb[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) ra[i] = ds_ldg16(kk, i);
        /* No branch around a load (the wait counts would fall back to 0): the last pass reloads
         * its own first half, unused. */
#pragma unroll 1
        for (int c = 0; c < D / 8; c += 16) {
#pragma unroll
            for (int i = 0; i < 8; ++i) rb[i] = ds_ldg16(kk, c + 8 + i);
            if constexpr (QS) ds_dec_dot_s<HS>(acc, ra, qw + c * 4, ho);
            else ds_dec_dot<HS>(acc, ra, qg + c * 8);
            const int cn = c + 16 < D / 8 ? c + 16 : c;
#pragma unroll
            for (int i = 0; i < 8; ++i) ra[i] = ds_ldg16(kk, cn + i);
            if constexpr (QS) ds_dec_dot_s<HS>(acc, rb, qw + (c + 8) * 4, ho);
            else ds_dec_dot<HS>(acc, rb, qg + (c + 8) * 8);
        }
        }
#pragma unroll
        for (int h = 0; h < HS; ++h) {
            const int hh = g * HS + h;
            const float v = have ? acc[h] * a.scale : -kDsInf;
            sp[(long)hh * nkq + k] = v;
            const float t2 = r2d_wave_max(-1e30f < v ? v : -1e30f);
            if (lane == 0) bmax[hh * nkb + kb] = t2;
        }
    }

    /* PV through LDS tiles: the first tiles' loads go out now, under the softmax. A thread carries
     * one 16-byte piece (key lk of the tile, piece lc) of each of P tiles. No load sits under a
     * branch (the wait counts would fall back to 0): past the last tile they read the zero row. */
    const int lk = tid >> 6, lc = tid & 63;
    uint4 rg[PVD ? 1 : P];
    uint32_t rs[PVD ? 1 : P];                            /* LF8: the pieces' scale bytes */
    if constexpr (!PVD) {
#pragma unroll
        for (int s = 0; s < P; ++s) {
            const uint16_t* pp = kp[min(s, ntl - 1) * TK + lk];
            ds_tile_ld<LF8>(rg[s], rs[s], s < ntl ? pp : zero, lc, s * TK + lk >= a.win);
        }
    }
    lds_barrier();

    /* ---- per head: the max, then p in place (0 for no key) */
#pragma unroll 1
    for (int h = 0; h < HG; ++h) {
        float t = -1e30f;
        for (int j = lane; j < nkb; j += 32) t = fmaxf(t, bmax[h * nkb + j]);
        const float mx = r2d_wave_max(t);
        if (tid == 0) smx[h] = mx;
        float* sh = sp + (long)h * nkq;
        for (int k = tid; k < nkq; k += NT) sh[k] = kp[k] != zero ? ds_expf_tab(sh[k] - mx, tab) : 0.0f;
    }
    lds_barrier();                                       /* sq and bmax are dead: tiles may land */

    /* ---- sum p k and sum p, key by key in libref's order */
    const int cg = tid % NCG, hp = tid / NCG;
    const int dcol = cg * DPT;
    float acc[HPT][DPT], den[HPT];
#pragma unroll
    for (int j = 0; j < HPT; ++j) {
        den[j] = 0.0f;
#pragma unroll
        for (int d = 0; d < DPT; ++d) acc[j][d] = 0.0f;
    }
    const bool pvt = hp < NHP;                           /* wave-uniform: NCG is a multiple of 32 */
    const bool dw = cg < 32;
    const float* ph = sp + (long)(pvt ? hp * HPT : 0) * nkq;
    if constexpr (PVD) {
        /* Straight from global: a wave walks 32-key blocks, lane L holding block key L's pointer
         * (handed to the whole wave by readlane), one block's loads in flight while the previous
         * block is summed. Past the last block the loads read the zero row. */
        if (pvt) {
            uint32_t kv[2][32];
            const uint16_t* lp = kp[lane];
            ds_dec_pvld<DPT>(kv[0], lp, dcol);
#pragma unroll 1
            for (int kb = 0; kb < nkb; kb += 2) {
                lp = kb + 1 < nkb ? kp[(kb + 1) * 32 + lane] : zero;
                ds_dec_pvld<DPT>(kv[1], lp, dcol);
                ds_dec_pvsum<HPT, DPT>(acc, den, kv[0], ph, nkq, kb * 32, dw);
                lp = kb + 2 < nkb ? kp[(kb + 2) * 32 + lane] : zero;
                ds_dec_pvld<DPT>(kv[0], lp, dcol);
                if (kb + 1 < nkb) ds_dec_pvsum<HPT, DPT>(acc, den, kv[1], ph, nkq, (kb + 1) * 32, dw);
            }
        }
    } else {
        *(uint4*)(tiles + lk * (D * 2) + lc * 16) = ds_tile_cvt<LF8>(rg[0], rs[0], lc, lk >= a.win);
        {
            const uint16_t* pp = kp[min(P, ntl - 1) * TK + lk];
            ds_tile_ld<LF8>(rg[0], rs[0], P < ntl ? pp : zero, lc, P * TK + lk >= a.win);
        }
        lds_barrier();
#pragma unroll 1
        for (int t0 = 0; t0 < ntl; t0 += P) {
#pragma unroll
            for (int s = 0; s < P; ++s) {
                const int t = t0 + s;
                /* the pointer of the ring's next load first, off the tail of the step */
                const uint16_t* pp = kp[min(t + 1 + P, ntl - 1) * TK + lk];
                if (pvt && t < ntl) {
                    const unsigned char* tb = tiles + (t & 1) * (TK * D * 2) + dcol * 2;
#pragma unroll
                    for (int u0 = 0; u0 < TK; u0 += 4) {
                        uint32_t kw[4];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            if constexpr (DPT == 2) kw[u] = *(const uint32_t*)(tb + (u0 + u) * (D * 2));
                            else kw[u] = *(const uint16_t*)(tb + (u0 + u) * (D * 2));
                        }
                        ds_dec_pv4<HPT, DPT>(acc, den, kw, ph, nkq, t * TK + u0, dw);
                    }
                }
                /* tile t+1 into the other buffer (read last before the previous barrier) */
                const int sn = (s + 1) % P;
                *(uint4*)(tiles + ((t + 1) & 1) * (TK * D * 2) + lk * (D * 2) + lc * 16) =
                    ds_tile_cvt<LF8>(rg[sn], rs[sn], lc, (t + 1) * TK + lk >= a.win);
                ds_tile_ld<LF8>(rg[sn], rs[sn], t + 1 + P < ntl ? pp : zero, lc, (t + 1 + P) * TK + lk >= a.win);
                lds_barrier();
            }
        }
    }
    if (pvt && cg == 0) {
#pragma unroll
        for (int j = 0; j < HPT; ++j) {
            const int h = hp * HPT + j;
            if (h < hmax) sden[h] = den[j] + ds_expf_tab(sden[h] - smx[h], tab);
        }
    }
    lds_barrier();
    if (pvt) {
        uint16_t* orow = a.out + m * a.outr + (long)hg0 * D + dcol;
#pragma unroll
        for (int j = 0; j < HPT; ++j) {
            const int h = hp * HPT + j;
            if (h >= hmax) break;
            const float dn = sden[h];
            if constexpr (DPT == 2) {
                const uint32_t lo = ds_bf16_bits(acc[j][0] / dn), hi = ds_bf16_bits(acc[j][DPT - 1] / dn);
                *(uint32_t*)(orow + (long)h * D) = lo | (hi << 16);
            } else {
                orow[(long)h * D] = (uint16_t)ds_bf16_bits(acc[j][0] / dn);
            }
        }
    }
    if (CH::on) r2d_chain_done();
}

/* Decode threshold for selecting ds41_attn_dec_kernel vs the general scalar kernel; all M >= 1 on
 * gfx1030 run the exact scalar/decode kernels (no gfx12 WMMA prefill path). */
constexpr int kWmRows = 48;

/* ================================================================== launch shims */
/* Linear addressing of an index operand: rank 1 by its stride, anything else only if dense. */
long lin_stride(const RadTensor& t) {
    if (t.rank == 1) return (long)t.stride[0];
    return r2d_contig(&t) ? 1 : -1;
}

bool aligned(const void* p, unsigned bytes) { return ((uintptr_t)p & (uintptr_t)(bytes - 1)) == 0; }

constexpr int kDsChunk = 8192;                       /* index_topk's split: positions a chunk */
constexpr int kDsSplitRows = 16;                     /* ... at up to this many rows */
constexpr int kDsSplitMinChunks = 4;                 /* ... over at least this many chunks */
constexpr int kDsSplitMaxK = 2048;

/* index_candidates' keep words a row: a bit a block of `block` positions over `width`. */
long long keep_words(long long width, long long block) {
    return block < 1 || width < 1 ? 0 : ((width + block - 1) / block + 31) / 32;
}

int64_t topk_split_bytes(long rows, long C, long K) {
    const long nch = (C + kDsChunk - 1) / kDsChunk;
    if (rows < 1 || nch < kDsSplitMinChunks || K < 1 || K > kDsSplitMaxK) return 0;
    return (int64_t)rows * nch * K * 8 + (int64_t)rows * nch * 4 + 16;
}

static_assert(sizeof(DsScoreArgs) <= RAD_CHAIN_KARG_OFF && sizeof(DsSplitArgs) <= RAD_CHAIN_KARG_OFF &&
              sizeof(DsCandArgs) <= RAD_CHAIN_KARG_OFF && sizeof(DsAttnArgs) <= RAD_CHAIN_KARG_OFF,
              "a chained kernel's arguments end below the engine's record");

/* Whether a pass launches its chained form: the row's `chain` (the engine sets it on a row that
 * rad_kernel_chain lists) at a chained launch's heights. */
bool ds_chain(const RadArgs* a, long rows) {
    return r2d_geti_or(a, "chain", 0) != 0 && r2d_chain_rows_ok(rows);
}

template <class CH>
int index_score_emit(RadStream stream, const DsScoreArgs& s, int HS, bool kf8, dim3 grid, uint32_t lds) {
    if (kf8) {
        switch (HS) {
            case 1: return R2D_EMIT(stream, (ds41_index_score_kernel<1, true, CH>), grid, dim3(256), lds, s);
            case 2: return R2D_EMIT(stream, (ds41_index_score_kernel<2, true, CH>), grid, dim3(256), lds, s);
            case 4: return R2D_EMIT(stream, (ds41_index_score_kernel<4, true, CH>), grid, dim3(256), lds, s);
            default: return R2D_EMIT(stream, (ds41_index_score_kernel<8, true, CH>), grid, dim3(256), lds, s);
        }
    }
    switch (HS) {
        case 1: return R2D_EMIT(stream, (ds41_index_score_kernel<1, false, CH>), grid, dim3(256), lds, s);
        case 2: return R2D_EMIT(stream, (ds41_index_score_kernel<2, false, CH>), grid, dim3(256), lds, s);
        case 4: return R2D_EMIT(stream, (ds41_index_score_kernel<4, false, CH>), grid, dim3(256), lds, s);
        default: return R2D_EMIT(stream, (ds41_index_score_kernel<8, false, CH>), grid, dim3(256), lds, s);
    }
}

/* Four rank-major local slices, each a 16-byte multiple for the native f32 gather. */
bool ds_pos_range(const RadArgs* a, long local, int* col0, int* global_c) {
    if (!a || a->world_size != 4 || a->rank < 0 || a->rank >= 4) return false;
    long long g = r2d_geti_or(a, "global_width", 0), start = r2d_geti_or(a, "position0", -1);
    /* Registered graph: the local view contains L=4*ceil(live/16) words. All
     * padded positions are past the one row's causal reach. The global mask's
     * ceil(live/256) words equal ceil(4*L/256), including an odd last page. */
    if (g == 0 && start == -1) {
        if (local < 4 || local % 4 || local > INT_MAX / 8) return false;
        g = 4ll * local;
        start = (long long)a->rank * local;
    }
    if (g < 1 || g > INT_MAX / 2 || local != (g + 15) / 16 * 4 || start != (long long)a->rank * local)
        return false;
    *col0 = (int)start; *global_c = (int)g;
    return true;
}

template <class CH>
int index_score_pos_emit(RadStream stream, const DsScoreArgs& s, int HS, dim3 grid, uint32_t lds,
                         int col0, int global_c) {
    switch (HS) {
        case 1: return R2D_EMIT(stream, (ds41_index_score_pos_kernel<1, CH>), grid, dim3(256), lds, s, col0, global_c);
        case 2: return R2D_EMIT(stream, (ds41_index_score_pos_kernel<2, CH>), grid, dim3(256), lds, s, col0, global_c);
        case 4: return R2D_EMIT(stream, (ds41_index_score_pos_kernel<4, CH>), grid, dim3(256), lds, s, col0, global_c);
        default: return R2D_EMIT(stream, (ds41_index_score_pos_kernel<8, CH>), grid, dim3(256), lds, s, col0, global_c);
    }
}

int index_score_body(const RadArgs* a, RadStream stream, bool slice = false) {
    if (!a || a->n_t < 7 || !a->t) return RAD_E_INVAL;
    const RadTensor &q = a->t[0], &w = a->t[1], &kc = a->t[2], &bt = a->t[3];
    const RadTensor &pos = a->t[4], &cu = a->t[5], &sc = a->t[6];
    const long long H = r2d_geti_or(a, "heads", 0), Dm = r2d_geti_or(a, "dim", 0);
    const long long ratio = r2d_geti_or(a, "ratio", 0);
    const long long part = r2d_geti_or(a, "row_part", -1);
    const float wscale = (float)r2d_getf(a, "wscale", 0.0);
    /* key_format e4m3_ue8m0_32: E4M3 entries (rad_kv_fp8.h), kslots bytes */
    const int kf = rad_kvf_parse(r2d_gets(a, "key_format"));
    if (kf != RAD_KVF_BF16 && kf != RAD_KVF_E4M3_UE8M0_32) return R2D_NO(RAD_E_UNSUPPORTED);
    const bool kf8 = kf == RAD_KVF_E4M3_UE8M0_32;
    const long long kslots = kf8 ? rad_kvf_bytes(kf, Dm) : Dm;
    for (int i = 0; i < 7; ++i)
        if (!a->t[i].data) return R2D_NO(RAD_E_INVAL);
    if (H < 1 || Dm < 1 || ratio < 1 || Dm % ratio || kslots < 1 || kslots % ratio ||
        !std::isfinite(wscale) || q.rank != 2 ||
        q.shape[0] < 1 || q.shape[1] != H * Dm || w.rank != 2 || w.shape[0] != q.shape[0] ||
        w.shape[1] != H || kc.rank != 4 || kc.shape[1] != 1 || kc.shape[3] * ratio != kslots ||
        kc.shape[2] % ratio || bt.rank != 2 || r2d_numel(&pos) != q.shape[0] || r2d_numel(&cu) < 2 ||
        sc.rank != 2 || sc.shape[0] < 1 || (part < 0 && sc.shape[0] != q.shape[0]) || sc.shape[1] < 1)
        return R2D_NO(RAD_E_SHAPE);
    if (q.dtype != RAD_BF16 || w.dtype != RAD_BF16 || kc.dtype != (kf8 ? RAD_F8E4M3 : RAD_BF16) ||
        bt.dtype != RAD_I32 ||
        pos.dtype != RAD_I32 || cu.dtype != RAD_I32 || sc.dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    /* This row: 128-wide keys read 16 bytes at a time, q read as bf16 pairs. */
    if (Dm != 128 || ratio > 16 || (kf8 && !rad_tensor_is_contiguous(&kc))) return R2D_NO(RAD_E_UNSUPPORTED);
    const long S = (long)(r2d_numel(&cu) - 1);
    const long ps = lin_stride(pos), cs = lin_stride(cu);
    if (ps < 0 || cs < 0 || q.stride[1] != 1 || (q.stride[0] & 1) || !aligned(q.data, 4) ||
        !aligned(kc.data, 16) || q.shape[0] > INT_MAX || sc.shape[1] > INT_MAX / 2 ||
        S < 1 || S > INT_MAX || kc.shape[2] < 1 || kc.shape[2] > INT_MAX ||
        bt.shape[0] < S || bt.shape[1] > INT_MAX || H > INT_MAX / 128)
        return R2D_NO(RAD_E_SHAPE);
    if (sc.shape[0] > INT_MAX || (part > 0 && part > (long long)INT_MAX)) return R2D_NO(RAD_E_SHAPE);
    /* A run (row_part p) scores step rows [p R, p R + R), R the score's rows: q, w and pos are read
     * from row p R on; the rows the step does not hold score -inf. */
    const long row0 = part > 0 ? (long)part * (long)sc.shape[0] : 0;
    const long Mv = row0 < (long)q.shape[0]
                        ? ((long)q.shape[0] - row0 < (long)sc.shape[0] ? (long)q.shape[0] - row0
                                                                       : (long)sc.shape[0])
                        : 0;
    const long r0 = Mv > 0 ? row0 : 0;               /* no pointer past the operands */
    DsScoreArgs s{};
    s.q = (const uint16_t*)q.data + r0 * (long)q.stride[0];
    s.w = (const uint16_t*)w.data + r0 * (long)w.stride[0];
    s.kc = (const uint16_t*)kc.data;
    s.bt = (const int*)bt.data;
    s.pos = (const int*)pos.data + r0 * ps;
    s.cu = (const int*)cu.data;
    s.sc = (float*)sc.data;
    s.row0 = row0;
    s.qr = (long)q.stride[0];
    s.wr = (long)w.stride[0];
    s.wc = (long)w.stride[1];
    s.btr = (long)bt.stride[0];
    s.btc = (long)bt.stride[1];
    s.nblk = (long)kc.shape[0];
    s.ps = ps;
    s.cs = cs;
    s.sr = (long)sc.stride[0];
    s.scs = (long)sc.stride[1];
    s.nbt = (int)bt.shape[1];
    s.S = (int)(r2d_numel(&cu) - 1);
    s.M = (int)sc.shape[0];
    s.Mv = (int)Mv;
    s.C = (int)sc.shape[1];
    s.H = (int)H;
    s.ratio = (int)ratio;
    s.cbs = (int)kc.shape[2];
    s.slot = (int)(kslots / ratio);
    s.wscale = wscale;
    /* Head split: more workgroups while the grid is short of the card. The head sum is closed in
     * head order either way, so every split gives the same bits. */
    int HS = 1;
    while (HS < 8 && HS * 2 <= H && ((long)s.C * HS * 2 + 255) / 256 * s.M <= 1024 &&
           (long)H * (256 / (HS * 2)) * 4 <= 32768)
        HS *= 2;
    if (slice) {
        int col0 = 0, global_c = 0;
        if (!kf8 || H != 32 || (ratio != 1 && ratio != 2) || s.M != 1 || s.Mv != 1 || s.S != 1 ||
            q.shape[0] != 1 || part > 0 || sc.stride[1] != 1 || sc.stride[0] < s.C ||
            !ds_pos_range(a, s.C, &col0, &global_c)) return R2D_NO(RAD_E_UNSUPPORTED);
        const int epb = 256 / HS;
        const dim3 grid((unsigned)((s.C + epb - 1) / epb), 1);
        const uint32_t lds = HS > 1 ? (uint32_t)(H * epb * 4) : 0u;
        return ds_chain(a, 1) ? index_score_pos_emit<r4dchain>(stream, s, HS, grid, lds, col0, global_c)
                              : index_score_pos_emit<R2dUnchained>(stream, s, HS, grid, lds, col0, global_c);
    }
    if (HS == 1 && s.S == 1 && s.Mv >= 8 && s.M >= 8) {
        const dim3 gt((unsigned)((s.C + 31) / 32),
                      (unsigned)(((s.M + 7) / 8) < 65535 ? ((s.M + 7) / 8) : 65535));
        const bool chain = ds_chain(a, s.M);
        if (s.H == 32) {
            if (kf8)
                return chain ? R2D_EMIT(stream, (ds41_index_score_tiled8_h32_kernel<true, r4dchain>), gt,
                                        dim3(256), 0u, s)
                             : R2D_EMIT(stream, (ds41_index_score_tiled8_h32_kernel<true, R2dUnchained>), gt,
                                        dim3(256), 0u, s);
            return chain ? R2D_EMIT(stream, (ds41_index_score_tiled8_h32_kernel<false, r4dchain>), gt,
                                    dim3(256), 0u, s)
                         : R2D_EMIT(stream, (ds41_index_score_tiled8_h32_kernel<false, R2dUnchained>), gt,
                                    dim3(256), 0u, s);
        }
        if (kf8)
            return chain ? R2D_EMIT(stream, (ds41_index_score_tiled8_kernel<true, r4dchain>), gt,
                                    dim3(256), 0u, s)
                         : R2D_EMIT(stream, (ds41_index_score_tiled8_kernel<true, R2dUnchained>), gt,
                                    dim3(256), 0u, s);
        return chain ? R2D_EMIT(stream, (ds41_index_score_tiled8_kernel<false, r4dchain>), gt,
                                dim3(256), 0u, s)
                     : R2D_EMIT(stream, (ds41_index_score_tiled8_kernel<false, R2dUnchained>), gt,
                                dim3(256), 0u, s);
    }
    const unsigned gy = (unsigned)(s.M < 65535 ? s.M : 65535);
    const int epb = 256 / HS;
    const dim3 grid((unsigned)((s.C + epb - 1) / epb), gy);
    const uint32_t lds = HS > 1 ? (uint32_t)(H * epb * 4) : 0u;
    if (ds_chain(a, s.M)) return index_score_emit<r4dchain>(stream, s, HS, kf8, grid, lds);
    return index_score_emit<R2dUnchained>(stream, s, HS, kf8, grid, lds);
}

int index_candidates_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3 || !a->t) return RAD_E_INVAL;
    const RadTensor &sc = a->t[0], &pos = a->t[1], &keep = a->t[2];
    const long long block = r2d_geti_or(a, "block", 0), kb = r2d_geti_or(a, "topk_blocks", 0);
    const long long ratio = r2d_geti_or(a, "ratio", 0);
    if (!sc.data || !pos.data || !keep.data) return R2D_NO(RAD_E_INVAL);
    if (block < 1 || kb < 1 || ratio < 1 || sc.rank != 2 || sc.shape[0] < 1 || sc.shape[1] < 1 ||
        r2d_numel(&pos) != sc.shape[0] || keep.rank != 2 || keep.shape[0] != sc.shape[0] ||
        keep.shape[1] != keep_words(sc.shape[1], block))
        return R2D_NO(RAD_E_SHAPE);
    if (sc.dtype != RAD_F32 || pos.dtype != RAD_I32 || keep.dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    const long ps = lin_stride(pos);
    if (ps < 0 || sc.shape[0] > INT_MAX || sc.shape[1] > INT_MAX / 2 || block > INT_MAX)
        return R2D_NO(RAD_E_SHAPE);
    DsCandArgs c{};
    c.sc = (const float*)sc.data;
    c.pos = (const int*)pos.data;
    c.keep = (int*)keep.data;
    c.sr = (long)sc.stride[0];
    c.scs = (long)sc.stride[1];
    c.ps = ps;
    c.kr = (long)keep.stride[0];
    c.kcs = (long)keep.stride[1];
    c.M = (int)sc.shape[0];
    c.C = (int)sc.shape[1];
    c.block = (int)block;
    c.KB = (int)(kb < INT_MAX ? kb : INT_MAX);
    c.ratio = (int)(ratio < INT_MAX ? ratio : INT_MAX);
    const unsigned g = (unsigned)(c.M < 65535 ? c.M : 65535);
    if (ds_chain(a, c.M))
        return R2D_EMIT(stream, ds41_index_candidates_kernel<r4dchain>, dim3(g), dim3(kDsSelThreads), 0, c);
    return R2D_EMIT(stream, ds41_index_candidates_kernel<R2dUnchained>, dim3(g), dim3(kDsSelThreads), 0, c);
}

int index_topk_params(const RadArgs* a, long long* topk, long long* ratio) {
    *topk = r2d_geti_or(a, "topk", 0);
    *ratio = r2d_geti_or(a, "ratio", 0);
    return (*topk < 1 || *ratio < 1) ? RAD_E_SHAPE : RAD_OK;
}

int index_topk_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4 || !a->t) return RAD_E_INVAL;
    const RadTensor &sc = a->t[0], &pos = a->t[2], &sel = a->t[3];
    const RadTensor* keep = a->t[1].data ? &a->t[1] : nullptr;
    long long topk, ratio;
    if (index_topk_params(a, &topk, &ratio) != RAD_OK) return R2D_NO(RAD_E_SHAPE);
    const long long block = r2d_geti_or(a, "block", 0);
    if (!sc.data || !pos.data || !sel.data || sc.rank != 2 || sc.shape[0] < 1 ||
        r2d_numel(&pos) != sc.shape[0] || sel.rank != 2 || sel.shape[0] != sc.shape[0] ||
        sel.shape[1] != topk ||
        (keep && (block < 1 || block > INT_MAX || keep->rank != 2 || keep->shape[0] != sc.shape[0] ||
                  keep->shape[1] != keep_words(sc.shape[1], block))))
        return R2D_NO(RAD_E_SHAPE);
    if (sc.dtype != RAD_F32 || pos.dtype != RAD_I32 || sel.dtype != RAD_I32 ||
        (keep && keep->dtype != RAD_I32))
        return R2D_NO(RAD_E_DTYPE);
    const long ps = lin_stride(pos);
    if (ps < 0 || sc.shape[0] > INT_MAX || sc.shape[1] < 0 || sc.shape[1] > INT_MAX / 2 ||
        topk > INT_MAX / 2)
        return R2D_NO(RAD_E_SHAPE);
    DsTopkArgs t{};
    t.sc = (const float*)sc.data;
    t.keep = keep ? (const int*)keep->data : nullptr;
    t.pos = (const int*)pos.data;
    t.sel = (int*)sel.data;
    t.sr = (long)sc.stride[0];
    t.scs = (long)sc.stride[1];
    t.kr = keep ? (long)keep->stride[0] : 0;
    t.kcs = keep ? (long)keep->stride[1] : 0;
    t.ps = ps;
    t.selr = (long)sel.stride[0];
    t.selc = (long)sel.stride[1];
    t.M = (int)sc.shape[0];
    t.C = (int)sc.shape[1];
    t.K = (int)topk;
    t.ratio = (int)(ratio < INT_MAX ? ratio : INT_MAX);
    t.block = keep ? (int)block : 1;
    t.bshift = -1;
    for (int sh = 0; sh < 31; ++sh)
        if ((1LL << sh) == (long long)t.block) t.bshift = sh;
    /* Few rows over a long row: chunks in parallel, then one merge a row. The same selection, so
     * the same bits, as the one-block-a-row kernel. */
    const int64_t need = t.M <= kDsSplitRows ? topk_split_bytes(t.M, t.C, t.K) : 0;
    const bool chain = ds_chain(a, t.M);
    if (need > 0 && a->scratch && a->scratch_bytes >= need && aligned(a->scratch, 8)) {
        DsSplitArgs sp{};
        sp.t = t;
        sp.chunk = kDsChunk;
        sp.nch = (t.C + kDsChunk - 1) / kDsChunk;
        sp.cand = (unsigned long long*)a->scratch;
        sp.cnt = (int*)((unsigned char*)a->scratch + (int64_t)t.M * sp.nch * t.K * 8);
        const dim3 g1((unsigned)sp.nch, (unsigned)t.M), g2((unsigned)t.M), bl(kDsSelThreads);
        const int rc = chain ? R2D_EMIT(stream, ds41_index_topk_split1_kernel<r4dchain>, g1, bl, 0, sp)
                             : R2D_EMIT(stream, ds41_index_topk_split1_kernel<R2dUnchained>, g1, bl, 0, sp);
        if (rc != RAD_OK) return rc;
        if (chain) return R2D_EMIT(stream, ds41_index_topk_split2_kernel<r4dchain>, g2, bl, 0, sp);
        return R2D_EMIT(stream, ds41_index_topk_split2_kernel<R2dUnchained>, g2, bl, 0, sp);
    }
    const unsigned g = (unsigned)(t.M < 65535 ? t.M : 65535);
    if (chain) return R2D_EMIT(stream, ds41_index_topk_kernel<r4dchain>, dim3(g), dim3(kDsSelThreads), 0, t);
    return R2D_EMIT(stream, ds41_index_topk_kernel<R2dUnchained>, dim3(g), dim3(kDsSelThreads), 0, t);
}

int64_t index_pos_pairs_bytes(long local) {
    if (local <= kDsPosChunk) return 0;
    return ((local + kDsPosChunk - 1) / kDsPosChunk) * (int64_t)kDsPosK * 8;
}
int index_pos_pairs_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t != 4 || !a->t) return RAD_E_INVAL;
    const RadTensor &sc = a->t[0], &keep = a->t[1], &pos = a->t[2], &out = a->t[3];
    int col0 = 0, global_c = 0;
    const long ratio = r2d_geti_or(a, "ratio", 0);
    if (!sc.data || !pos.data || !out.data || sc.dtype != RAD_F32 || pos.dtype != RAD_I32 ||
        (out.dtype != RAD_I64 && out.dtype != RAD_I32) ||
        sc.rank != 2 || sc.shape[0] != 1 || sc.stride[1] != 1 || sc.stride[0] < sc.shape[1] ||
        !ds_pos_range(a, sc.shape[1], &col0, &global_c) || (ratio != 1 && ratio != 2) ||
        r2d_numel(&pos) != 1 || out.rank != 2 || out.shape[0] != 1 || out.shape[1] != (out.dtype == RAD_I64 ? kDsPosK : 2 * kDsPosK) ||
        !rad_tensor_is_contiguous(&out) || !aligned(out.data, 8) || r2d_geti_or(a, "topk", 0) != kDsPosK)
        return R2D_NO(RAD_E_SHAPE);
    if (keep.data && (r2d_geti_or(a, "block", 0) != 8 || keep.dtype != RAD_I32 || keep.rank != 2 ||
        keep.shape[0] != 1 || keep.shape[1] != keep_words(global_c, 8) || keep.stride[1] != 1))
        return R2D_NO(RAD_E_SHAPE);
    const long local = sc.shape[1];
    const int64_t need = index_pos_pairs_bytes(local);
    if (need && (!a->scratch || a->scratch_bytes < need || !aligned(a->scratch, 8))) return R2D_NO(RAD_E_SHAPE);
    DsPosPairsArgs p{};
    p.score = (const float*)sc.data; p.keep = keep.data ? (const int*)keep.data : nullptr; p.pos = (const int*)pos.data;
    p.out = (unsigned long long*)out.data; p.scratch = (unsigned long long*)a->scratch;
    p.scs = sc.stride[1]; p.kcs = keep.stride[1]; p.local_c = (int)local; p.global_c = global_c; p.col0 = col0;
    p.ratio = (int)ratio; p.nch = (int)((local + kDsPosChunk - 1) / kDsPosChunk);
    const bool chain = ds_chain(a, 1);
    const dim3 grid((unsigned)p.nch), block(kDsSelThreads);
    int rc = chain ? R2D_EMIT(stream, ds41_index_pos_pairs_kernel<r4dchain>, grid, block, 0, p)
                   : R2D_EMIT(stream, ds41_index_pos_pairs_kernel<R2dUnchained>, grid, block, 0, p);
    if (rc != RAD_OK || p.nch == 1) return rc;
    const DsPosMergeArgs m{p.scratch, p.out, nullptr, p.nch * kDsPosK};
    return chain ? R2D_EMIT(stream, (ds41_index_pos_merge_kernel<true, r4dchain>), dim3(1), block, 0, m)
                 : R2D_EMIT(stream, (ds41_index_pos_merge_kernel<true, R2dUnchained>), dim3(1), block, 0, m);
}
int index_pos_merge_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t != 2 || !a->t || a->world_size != 4) return RAD_E_INVAL;
    const RadTensor &p = a->t[0], &sel = a->t[1];
    const bool packed = p.rank == 2 &&
        ((p.dtype == RAD_I64 && p.shape[0] == 4 && p.shape[1] == kDsPosK) ||
         (p.dtype == RAD_I32 && p.shape[0] == 1 && p.shape[1] == 8 * kDsPosK));
    if (!p.data || !sel.data || !packed || sel.dtype != RAD_I32 ||
        !rad_tensor_is_contiguous(&p) || !aligned(p.data, 8) ||
        sel.rank != 2 || sel.shape[0] != 1 || sel.shape[1] != kDsPosK || sel.stride[1] != 1)
        return R2D_NO(RAD_E_SHAPE);
    const DsPosMergeArgs m{(const unsigned long long*)p.data, nullptr, (int*)sel.data, 4 * kDsPosK};
    return ds_chain(a, 1) ? R2D_EMIT(stream, (ds41_index_pos_merge_kernel<false, r4dchain>), dim3(1), dim3(kDsSelThreads), 0, m)
                          : R2D_EMIT(stream, (ds41_index_pos_merge_kernel<false, R2dUnchained>), dim3(1), dim3(kDsSelThreads), 0, m);
}

template <int HG, int DS, bool LF8, class CH>
int attn_emit(RadStream stream, const DsAttnArgs& s, unsigned gz) {
    const uint32_t lds = (uint32_t)ds_attn_lds_bytes(s.nkp, HG, LF8);
    const dim3 grid((unsigned)DS, (unsigned)((s.H + HG - 1) / HG), gz);
    return R2D_EMIT(stream, (ds41_attn_sparse_sink_kernel<HG, DS, LF8, CH>), grid, dim3(256), lds, s);
}

template <int HG, int NT, int DPT, bool PVD, bool LF8, class CH>
int attn_dec_go(RadStream stream, const DsAttnArgs& s) {
    constexpr int P = 4;                                /* key tiles in flight in PV */
    const int nkq = (s.nk + 31) / 32 * 32;
    const long lds = ds_dec_lds(nkq, HG, PVD ? 0 : NT).total;
    if (lds > 65536) return RAD_E_UNSUPPORTED;
    const dim3 grid((unsigned)((s.H + HG - 1) / HG), (unsigned)s.M);
    return R2D_EMIT(stream, (ds41_attn_dec_kernel<HG, NT, DPT, P, PVD, LF8, CH>), grid, dim3(NT), (uint32_t)lds, s);
}

/* The decode band's kernel. The form by how many (row, head) pairs the pass has, any choice giving
 * the same bits: a smaller head group for fewer pairs, a larger one as the pairs grow, each faster
 * at its band than the scalar kernel (by several times at one row). On an LDS refusal (long rows),
 * the next smaller form; the one-head form takes every row this op accepts. */
template <bool LF8, class CH>
int attn_dec_emit(RadStream stream, const DsAttnArgs& s) {
    if (s.M > 65535 || (s.H + 0L) > 65535L * 8) return RAD_E_UNSUPPORTED;
    const long hr = (long)s.M * s.H;
    int c = hr <= 32 ? 0 : (hr <= 64 ? 1 : (hr <= 128 ? 2 : (hr <= 256 ? 3 : 4)));
    static const int next[8] = { -1, 0, 1, 2, 5, 6, 1, -1 };
    /* An E4M3 latent takes the 1024-thread tiled PV forms (cases 8-11), each falling back to its
     * 512-thread twin (cases 4-7) on an LDS refusal. Every score is one lane's dot in d order and
     * PV sums key by key regardless of tile size, so outputs are bit-identical. */
    static const int tiled[5] = { 11, 10, 9, 8, 8 };
    static const int next8[12] = { -1, -1, -1, -1, 5, 6, 7, -1, 4, 5, 6, 7 };
    if (LF8) c = tiled[c];
    while (c >= 0) {
        int rc = RAD_E_UNSUPPORTED;
        if constexpr (LF8) {
            switch (c) {
                case 4: rc = attn_dec_go<8, 512, 2, false, true, CH>(stream, s); break;
                case 5: rc = attn_dec_go<4, 512, 2, false, true, CH>(stream, s); break;
                case 6: rc = attn_dec_go<2, 512, 2, false, true, CH>(stream, s); break;
                case 7: rc = attn_dec_go<1, 512, 2, false, true, CH>(stream, s); break;
                case 8: rc = attn_dec_go<8, 1024, 2, false, true, CH>(stream, s); break;
                case 9: rc = attn_dec_go<4, 1024, 2, false, true, CH>(stream, s); break;
                case 10: rc = attn_dec_go<2, 1024, 2, false, true, CH>(stream, s); break;
                case 11: rc = attn_dec_go<1, 1024, 2, false, true, CH>(stream, s); break;
                default: break;
            }
        } else {
            switch (c) {
                case 0: rc = attn_dec_go<1, 1024, 2, true, false, CH>(stream, s); break;
                case 1: rc = attn_dec_go<2, 1024, 2, true, false, CH>(stream, s); break;
                case 2: rc = attn_dec_go<4, 1024, 2, true, false, CH>(stream, s); break;
                case 3: rc = attn_dec_go<8, 1024, 2, true, false, CH>(stream, s); break;
                case 4: rc = attn_dec_go<8, 512, 2, false, false, CH>(stream, s); break;
                case 5: rc = attn_dec_go<4, 512, 2, false, false, CH>(stream, s); break;
                case 6: rc = attn_dec_go<2, 512, 2, false, false, CH>(stream, s); break;
                default: break;
            }
        }
        if (rc != RAD_E_UNSUPPORTED) return rc;
        c = LF8 ? next8[c] : next[c];
    }
    return RAD_E_UNSUPPORTED;
}

/* The scalar kernel's head group and d split by how many workgroups the rows give. */
template <bool LF8, class CH>
int attn_scalar_emit(RadStream stream, const DsAttnArgs& s) {
    const long rows = s.M;
    int HG = 8, DS = 1;
    if (rows * s.H < 2048) HG = rows * s.H >= 512 ? 4 : 2;
    if (HG == 2) DS = 2;
    while (HG > 1 && ds_attn_lds_bytes(s.nkp, HG, LF8) > 65536) HG /= 2;
    if (ds_attn_lds_bytes(s.nkp, HG, LF8) > 65536) return R2D_NO(RAD_E_UNSUPPORTED);
    if (((long)s.H + HG - 1) / HG > 65535) return R2D_NO(RAD_E_UNSUPPORTED);
    const unsigned gz = (unsigned)(s.M < 65535 ? s.M : 65535);
    if (DS == 2) {
        if (HG == 2) return attn_emit<2, 2, LF8, CH>(stream, s, gz);
        return attn_emit<1, 2, LF8, CH>(stream, s, gz);
    }
    switch (HG) {
        case 8: return attn_emit<8, 1, LF8, CH>(stream, s, gz);
        case 4: return attn_emit<4, 1, LF8, CH>(stream, s, gz);
        case 2: return attn_emit<2, 1, LF8, CH>(stream, s, gz);
        default: return attn_emit<1, 1, LF8, CH>(stream, s, gz);
    }
}

template <class CH>
int attn_go(RadStream stream, const DsAttnArgs& s, bool lf8) {
    if (s.M <= kWmRows) {
        const int rc = lf8 ? attn_dec_emit<true, CH>(stream, s) : attn_dec_emit<false, CH>(stream, s);
        if (rc != RAD_E_UNSUPPORTED) return rc;
    }
    return lf8 ? attn_scalar_emit<true, CH>(stream, s) : attn_scalar_emit<false, CH>(stream, s);
}

int attn_body(const RadArgs* a, RadStream stream) {
    /* Operands 4-6 are optional (null without a compressed source), as in libref. */
    if (!a || a->n_t < 11 || !a->t) return RAD_E_INVAL;
    const RadTensor &q = a->t[0], &wc = a->t[1], &wbt = a->t[2], &wused = a->t[3];
    const RadTensor* cc = a->t[4].data ? &a->t[4] : nullptr;
    const RadTensor* cbt = a->t[5].data ? &a->t[5] : nullptr;
    const RadTensor* sel = a->t[6].data ? &a->t[6] : nullptr;
    const RadTensor &pos = a->t[7], &cu = a->t[8], &sink = a->t[9], &out = a->t[10];
    const long long H = r2d_geti_or(a, "heads", 0), D = r2d_geti_or(a, "dim", 0);
    const long long win = r2d_geti_or(a, "window", 0), ratio = r2d_geti_or(a, "ratio", 0);
    const long long topk = r2d_geti_or(a, "topk", 0);
    const float scale = (float)r2d_getf(a, "scale", 0.0);
    const bool comp = ratio > 0;
    /* latent_format e4m3_e4m3_16: the compressed entries as E4M3 (rad_kv_fp8.h), cslots bytes */
    const int lf = rad_kvf_parse(r2d_gets(a, "latent_format"));
    if (lf != RAD_KVF_BF16 && lf != RAD_KVF_E4M3_E4M3_16) return R2D_NO(RAD_E_UNSUPPORTED);
    const bool lf8 = comp && lf == RAD_KVF_E4M3_E4M3_16;
    const long long cslots = lf8 ? rad_kvf_bytes(lf, D) : D;
    if (H < 1 || D < 2 || D > 4096 || win < 1 || ratio < 0 || topk < 0 || !std::isfinite(scale) ||
        scale <= 0 || (comp && (!cc || !cbt || !sel || topk < 1 || D % ratio || cslots < 1 ||
                                cslots % ratio)))
        return R2D_NO(RAD_E_SHAPE);
    if (!q.data || !wc.data || !wbt.data || !wused.data || !pos.data || !cu.data || !sink.data ||
        !out.data || q.rank != 2 || q.shape[0] < 1 || q.shape[1] != H * D || out.rank != 2 ||
        out.shape[0] != q.shape[0] || out.shape[1] != H * D || wc.rank != 4 || wc.shape[1] != 1 ||
        wc.shape[3] != D || wbt.rank != 2 || r2d_numel(&pos) != q.shape[0] || r2d_numel(&sink) != H ||
        sink.dtype != RAD_F32 || r2d_numel(&cu) < 2 || r2d_numel(&wused) < r2d_numel(&cu) - 1)
        return R2D_NO(RAD_E_SHAPE);
    const long long cbs = comp ? cc->shape[2] : 0;
    if (comp && (cc->rank != 4 || cc->shape[1] != 1 || cc->shape[3] * ratio != cslots || cbs < 1 ||
                 cbs % ratio || cbt->rank != 2 || sel->rank != 2 || sel->shape[0] != q.shape[0] ||
                 sel->shape[1] != topk || cbt->shape[0] != wbt.shape[0]))
        return R2D_NO(RAD_E_SHAPE);
    if (q.dtype != RAD_BF16 || wc.dtype != RAD_BF16 || out.dtype != RAD_BF16 || wbt.dtype != RAD_I32 ||
        wused.dtype != RAD_I32 || pos.dtype != RAD_I32 || cu.dtype != RAD_I32 ||
        (comp && (cc->dtype != (lf8 ? RAD_F8E4M3 : RAD_BF16) || cbt->dtype != RAD_I32 ||
                  sel->dtype != RAD_I32)))
        return R2D_NO(RAD_E_DTYPE);
    if (lf8 && !rad_tensor_is_contiguous(cc)) return R2D_NO(RAD_E_SHAPE);
    /* This row: the 512-wide latent, read 16 bytes at a time; at most 1024 + 2048 keys a row. */
    if (D != kDsAttnD || win > 1024 || topk > 2048 || ratio > 64) return R2D_NO(RAD_E_UNSUPPORTED);
    const long S = (long)(r2d_numel(&cu) - 1);
    const long ps = lin_stride(pos), cs = lin_stride(cu), wus = lin_stride(wused), sks = lin_stride(sink);
    if (ps < 0 || cs < 0 || wus < 0 || sks < 0 || q.stride[1] != 1 || out.stride[1] != 1 ||
        (q.stride[0] & 1) || (out.stride[0] & 1) || !aligned(q.data, 4) || !aligned(out.data, 4) ||
        !aligned(wc.data, 16) || (comp && !aligned(cc->data, 16)) || wbt.shape[0] < S ||
        q.shape[0] > INT_MAX || H > INT_MAX / kDsAttnD || S > INT_MAX || wbt.shape[1] > INT_MAX ||
        (comp && cbt->shape[1] > INT_MAX) || wc.shape[2] < 1 || wc.shape[2] > INT_MAX || cbs > INT_MAX)
        return R2D_NO(RAD_E_SHAPE);
    DsAttnArgs s{};
    s.q = (const uint16_t*)q.data;
    s.wc = (const uint16_t*)wc.data;
    s.wbt = (const int*)wbt.data;
    s.wused = (const int*)wused.data;
    s.cc = comp ? (const uint16_t*)cc->data : nullptr;
    s.cbt = comp ? (const int*)cbt->data : nullptr;
    s.sel = comp ? (const int*)sel->data : nullptr;
    s.pos = (const int*)pos.data;
    s.cu = (const int*)cu.data;
    s.sink = (const float*)sink.data;
    s.out = (uint16_t*)out.data;
    s.qr = (long)q.stride[0];
    s.outr = (long)out.stride[0];
    s.wbtr = (long)wbt.stride[0];
    s.wbtc = (long)wbt.stride[1];
    s.nwblk = (long)wc.shape[0];
    s.cbtr = comp ? (long)cbt->stride[0] : 0;
    s.cbtc = comp ? (long)cbt->stride[1] : 0;
    s.ncblk = comp ? (long)cc->shape[0] : 0;
    s.selr = comp ? (long)sel->stride[0] : 0;
    s.selc = comp ? (long)sel->stride[1] : 0;
    s.wus = wus;
    s.ps = ps;
    s.cs = cs;
    s.sks = sks;
    s.nwbt = (int)wbt.shape[1];
    s.bs = (int)wc.shape[2];
    s.ncbt = comp ? (int)cbt->shape[1] : 0;
    s.cbs = comp ? (int)cbs : 1;
    s.ratio = comp ? (int)ratio : 1;
    s.S = (int)S;
    s.M = (int)q.shape[0];
    s.H = (int)H;
    s.win = (int)win;
    s.nk = (int)(win + (comp ? topk : 0));
    s.nkp = (s.nk + 3) / 4 * 4;
    s.cslot = comp ? (int)(cslots / ratio) : 0;
    s.scale = scale;
    /* Head group and d split by how many workgroups the rows give. Every choice sums each output
     * in the same order, so the bits do not depend on it. */
    return ds_chain(a, s.M) ? attn_go<r4dchain>(stream, s, lf8) : attn_go<R2dUnchained>(stream, s, lf8);
}


/* Selected FP8 latent keys widened once per shared index/KV-source run.
 * One wave owns a complete materialized 512-column entry. Each lane loads 16
 * consecutive codes and the matching E4M3 scale, using exactly the conversion
 * words of the original sparse-attention shader. Invalid original keys emit
 * -1, even if their output row is all zero; valid all-zero keys stay valid. */
struct DsMatArgs {
    const unsigned char* cache;
    const int* table;
    const int* sel;
    uint16_t* wide;
    int* new_table;
    int* new_sel;
    long cache_rows, table_cols, sel_stride;
};
__global__ __launch_bounds__(256) void ds41_attn_materialize_kernel(DsMatArgs a) {
    constexpr int top = 512, dim = 512, slots = 5 * top;
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.x * 8 + threadIdx.x / 32;
    if (slot >= slots) return;
    const int row = slot / top, k = slot % top;
    const long c = a.sel[(long)row * a.sel_stride + k];
    long blk = -1;
    if (c >= 0 && c < a.table_cols) blk = a.table[c];
    const bool valid = blk >= 0 && blk < a.cache_rows;
    uint4 lo = make_uint4(0, 0, 0, 0), hi = lo;
    if (valid) {
        const unsigned char* p = a.cache + blk * 544;
        const uint4 code = ds_gld16(p, lane * 16);
        const float scale = ds_e4m3s(ds_gld8(p, kDsLatScales + lane));
        lo = ds_f8x8(code.x, code.y, scale);
        hi = ds_f8x8(code.z, code.w, scale);
    }
    uint4* dest = (uint4*)(a.wide + (long)slot * dim + lane * 16);
    dest[0] = lo;
    dest[1] = hi;
    if (lane == 0) {
        a.new_table[slot] = slot;
        a.new_sel[slot] = valid ? slot : -1;
    }
}

int attn_materialize_body(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t != 6) return RAD_E_INVAL;
    const RadTensor& cache = a->t[0];
    const RadTensor& bt = a->t[1];
    const RadTensor& sel = a->t[2];
    const RadTensor& wide = a->t[3];
    const RadTensor& new_table = a->t[4];
    const RadTensor& new_sel = a->t[5];
    constexpr int rows = 5, top = 512, dim = 512, slots = rows * top;
    const long ratio = r2d_geti_or(a, "ratio", 0);
    const int lf = rad_kvf_parse(r2d_gets(a, "latent_format"));
    if (r2d_geti_or(a, "M", 0) != rows || r2d_geti_or(a, "topk", 0) != top ||
        r2d_geti_or(a, "dim", 0) != dim || (ratio != 1 && ratio != 2) ||
        lf != RAD_KVF_E4M3_E4M3_16 || ds_chain(a, rows))
        return R2D_NO(RAD_E_UNSUPPORTED);
    for (int i = 0; i < 6; ++i)
        if (!a->t[i].data || !aligned(a->t[i].data, (i == 0 || i == 3) ? 16 : 4))
            return R2D_NO(RAD_E_ALIGN);
    if (cache.dtype != RAD_F8E4M3 || cache.rank != 4 || cache.shape[0] < 1 ||
        cache.shape[1] != 1 || cache.shape[2] != ratio || cache.shape[3] != 544 / ratio ||
        !rad_tensor_is_contiguous(&cache) || bt.dtype != RAD_I32 || bt.rank != 2 ||
        bt.shape[0] != 1 || bt.shape[1] < 1 || bt.shape[1] > INT_MAX || bt.stride[1] != 1 ||
        sel.dtype != RAD_I32 || sel.rank != 2 || sel.shape[0] != rows ||
        sel.shape[1] != top || sel.stride[1] != 1 || sel.stride[0] < top ||
        wide.dtype != RAD_BF16 || wide.rank != 4 || wide.shape[0] != slots ||
        wide.shape[1] != 1 || wide.shape[2] != 1 || wide.shape[3] != dim ||
        !rad_tensor_is_contiguous(&wide) ||
        new_table.dtype != RAD_I32 || new_table.rank != 2 || new_table.shape[0] != 1 ||
        new_table.shape[1] != slots || !rad_tensor_is_contiguous(&new_table) ||
        new_sel.dtype != RAD_I32 || new_sel.rank != 2 || new_sel.shape[0] != rows ||
        new_sel.shape[1] != top || !rad_tensor_is_contiguous(&new_sel))
        return R2D_NO(RAD_E_SHAPE);
    const DsMatArgs m{(const unsigned char*)cache.data, (const int*)bt.data,
        (const int*)sel.data, (uint16_t*)wide.data, (int*)new_table.data,
        (int*)new_sel.data, (long)cache.shape[0], (long)bt.shape[1], (long)sel.stride[0]};
    return R2D_EMIT(stream, ds41_attn_materialize_kernel, dim3(slots / 8), dim3(256), 0, m);
}

}  // namespace

extern "C" int r2d_rad_ds41_index_score(const RadArgs* a, RadStream stream) {
    return index_score_body(a, stream);
}
extern "C" int r2d_rad_ds41_index_candidates(const RadArgs* a, RadStream stream) {
    return index_candidates_body(a, stream);
}
extern "C" int r2d_rad_ds41_index_topk(const RadArgs* a, RadStream stream) {
    return index_topk_body(a, stream);
}
/* Called at declare with the band's bound and no tensors: the split's partials for up to
 * kDsSplitRows rows of `width` positions; 0 (no split) when a row is short. */
extern "C" int64_t r2d_rad_ds41_index_topk_scratch(const RadArgs* a) {
    long long topk, ratio;
    if (index_topk_params(a, &topk, &ratio) != RAD_OK) return 0;
    long long M = r2d_geti_or(a, "M", kDsSplitRows);
    if (M < 1 || M > kDsSplitRows) M = kDsSplitRows;
    return topk_split_bytes((long)M, (long)r2d_geti_or(a, "width", 0), (long)topk);
}
extern "C" int r2d_rad_ds41_attn_sparse_sink(const RadArgs* a, RadStream stream) {
    return attn_body(a, stream);
}

/* Position-sharded index attention launches, also used by the isolated direct fixture. */
extern "C" int r2d_rad_ds41_index_score_pos(const RadArgs* a, RadStream stream) { return index_score_body(a, stream, true); }
extern "C" int r2d_rad_ds41_index_pos_pairs(const RadArgs* a, RadStream stream) { return index_pos_pairs_body(a, stream); }
extern "C" int64_t r2d_rad_ds41_index_pos_pairs_scratch(const RadArgs* a) {
    return index_pos_pairs_bytes(r2d_geti_or(a, "width", 0));
}
extern "C" int r2d_rad_ds41_index_pos_merge(const RadArgs* a, RadStream stream) { return index_pos_merge_body(a, stream); }
/* Isolated exact gather export; no registered serving row in this component. */
extern "C" int r2d_rad_ds41_attn_materialize(const RadArgs* a, RadStream stream) {
    return attn_materialize_body(a, stream);
}
