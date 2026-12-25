/* r2d_moe_i8.hip -- moe_gemm_q at dtype i8a8h / i8a8: the routed experts' int8 GEMM on RDNA2.
 *
 *   y[i, :] = a[row(i), :] @ w[e(i)]^T   for every row i of the expert-sorted order,
 *   e(i) the expert whose offset range holds i, row(i) per `a_order`, both operands int8 codes,
 *
 * y bf16 in sorted order (one row per (token, slot)), a_dropped slot a row of zeros. The activation
 * carries one f32 scale per (row, `a_group` of K) and holds the 128-wide rotation's codes
 * (had_quant_act_i8g); an expert's plane carries one bf16 scale per (row, 128 of K), the rotation's
 * 1/128 inside it. Nothing here rotates or dequantises anything: the scales are the arithmetic.
 *
 * ================================================================== the arithmetic
 *
 * libref's quant_dot, which is the definition:
 *
 *   for each group g of `group` = 128 k, ascending:
 *       sub = sum over the group of a[m,k] * w[n,k]      (int32, exact)
 *       acc = acc + (sub * a_scale[m][g]) * w_scale[n][g] (three f32 roundings, this order)
 *
 * `sub` is exact: |sub| <= 128 * 128 * 128 < 2^23, so the integer the VALU's v_dot4_i32_i8
 * accumulates is the number libref forms too, and the lane tree that closes it is order-free. The
 * only order left is the fold, and it is libref's: one group's sub-sum scaled twice and added,
 * ascending g, one rounding a step, with -ffp-contract=off (rad_hipify sets it on every unit) so
 * the two multiplies and the add cannot become an FMA. (sub * sa) * sb differs from
 * (sub * sb) * sa in the last bit, so the order in moe_i8_fold is the contract.
 *
 * `a_group` may be 128 or 256: an activation quantised as IQ8R's is (one scale per 256 of K)
 * against experts scaled per 128, so two weight groups share one activation scale and the kernel
 * reads it at the group's index. A finer activation scale than the weight's is not a form either
 * half of the tree stores, and quant_dot cannot hoist it either.
 *
 * ================================================================== the classes and the parts
 *
 * The experts are two tables by parity, expert e at entry e / 2 of class e % 2 (`w`/`w_scale` hold
 * the even experts, `w_odd`/`w_odd_scale` the odd ones). A class states its own plane, [N_q, K_q]:
 * `N_odd`/`K_odd` may be narrower and shorter than `N`/`K`, and a class reads only its own K
 * prefix of the activation. `parts` stacks a fused projection's parts in the weight rows and in the
 * output columns: output column pp * (N / parts) + j is weight row pp * (N_q / parts) + j, and a
 * class narrower than the widest one writes zeros after its own fc = N_q / parts columns of each
 * part -- the same zeros libref writes before it computes anything.
 *
 * ================================================================== the arm
 *
 * One block serves one segment of one expert's run -- at most MT rows of it, MT a launch-time
 * constant from 1 to 16 -- against kSlots = 32 output columns, so the weight rows it reads are
 * exactly the columns it writes. Every lane group of eight lanes owns one output column: the
 * group's eight lanes split the group's 128 codes into 16 each, one group closes per step, and the
 * eight partial sums (exact integers) are the group's sub-sum. All MT rows of the segment ride
 * along in LDS, so one weight dword serves every row of it, and the block reads its expert's plane
 * once however many rows the segment has. Nothing about the geometry is even: N is a store bound,
 * a partial group is a zero-extended unit, and N, K and the row counts need not divide anything
 * except `parts` (the schema's own requirement) and K by 16 (the unit the codes are read in).
 *
 * MT follows the mean run length, T / n_expert rounded up to a power of two: a run longer than MT
 * rows takes another block per segment, and that block reads its expert's plane again, so the
 * height is a function of how many rows an expert holds rather than of how many rows the call has.
 * At a decode step (8 rows over 256 experts) MT is 1 and each block is the weight stream and
 * nothing else; at a 512-token prefill a run is sixteen rows and MT is 16. A skewed routing can
 * still put more rows on one expert than the segment holds: at the 2048-token band a run is 64
 * rows and a layer's heaviest experts are read four times, which is the price of not keeping a run
 * map in a scratch buffer (libr4d's moe_gemm_q does).
 *
 * Compared with the bf16 grouped GEMM (r2d_moe_gemm.hip) this unit has one arm rather than two: its
 * wide arm is a 64 x 64 tile whose activation is bf16 and whose lanes own their outputs, and an
 * int8 tile would have to fold a group of 128 in the middle of the loop -- the same arithmetic this
 * arm reaches with a segment of 16 rows and no wasted fragments.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_i8.h"
#include "r2d_moe.h"
#include "r2d_plugin.h"

namespace {

using r2d_i8::i8_xor_sum;
using r2d_i8::ld16_i8;
using r2d_i8::ld16_i8_tail;
using r2d_moe::moe_tile_of;
using r2d_moe::moe_wtab_at;

/* The experts' scale group, and the kernel's fold: a 128-wide sub-sum of int8 products is an exact
 * integer, and 128 is what libr4d's and libhalo's rows call kBlock. */
constexpr int kGRP = 128;
/* Lanes that share a weight row: eight of them cover a group's 128 codes at 16 a lane. */
constexpr int kKL = 8;
/* Eight waves a block, four weight rows a wave: 32 output columns a block. */
constexpr int kSegThreads = 8 * kWave;
constexpr int kSlots = (kSegThreads / kWave) * (kWave / kKL);

/* One class's expert tables, as the kernel reads them: the codes and the plane their scale lives
 * in, the entry pitch when a table is stacked (0 for a pointer array), the class's [n, k] and the
 * row pitches of both streams. Built on the host from the two WTAB operands. */
struct MoeI8Cls {
    const int8_t*   w;
    const uint16_t* s;
    size_t   w_s0;          /* bytes between table entries; 0 = a pointer array */
    size_t   s_s0;
    uint32_t n, k;          /* the class's plane */
    uint32_t w_ld, s_ld;    /* row pitches, in elements */
};

/* libref's fold, one group of one output: the group's exact integer sub-sum scaled by the
 * activation's f32 scale and then by the weight's bf16 one, added to the chain. */
__device__ __forceinline__ float moe_i8_fold(float acc, int32_t sub, float sa, float sb) {
    const float t = (float)sub * sa;
    return acc + t * sb;
}

/* ================================================================== one segment of one run
 *
 * `kSlots` output columns of one expert against MT rows of its run. The store is bounded by the
 * run and by N; a row of the segment past the run belongs to another block, and a slot past N to
 * another block's columns.
 */
template <int MT, bool ALIGN16>
__global__ __launch_bounds__(kSegThreads) void moe_i8_seg_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, int32_t has_as,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ Y, int32_t T, int32_t N, int32_t n_expert, int32_t top_k,
    int32_t a_sorted, int32_t a_lim, int32_t a_ld, int32_t as_ld, int32_t y_ld, uint32_t parts,
    uint32_t fy, int32_t a_shift, MoeI8Cls c0, MoeI8Cls c1) {
    constexpr int kRowWave = kWave / kKL;
    constexpr int kUnits   = kGRP / 16;                 /* 16-code units a group */
    constexpr int kRowW    = kGRP / 4;                  /* dwords of a staged row */

    uint32_t e = 0, r0 = 0, re = 0;
    if (!moe_tile_of((uint32_t)blockIdx.x, off, (uint32_t)n_expert, (uint32_t)T, (uint32_t)MT,
                     &e, &r0, &re))
        return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int kl   = lane & (kKL - 1);
    const int slot = wave * kRowWave + lane / kKL;      /* 0 .. kSlots - 1 */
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

    const MoeI8Cls c = (e & 1u) ? c1 : c0;
    const uint32_t ix = e >> 1;
    const int8_t* __restrict__ Wp = (const int8_t*)moe_wtab_at((const void* const*)c.w, c.w_s0, ix);
    const uint16_t* __restrict__ Sp = (const uint16_t*)moe_wtab_at((const void* const*)c.s, c.s_s0,
                                                                   ix);

    __shared__ __align__(16) uint32_t sA[MT][kRowW];

    /* The segment's activation rows, hoisted: the index is read once per segment rather than per K
     * chunk and per store. -1 is a dropped slot, or a token past the activation -- a row of zeros,
     * which is what libref writes for either. */
    int32_t s_tok[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        int32_t t = -1;
        const int i = (int)r0 + r;
        if (i < (int)re) {
            const int32_t f = sorted[i];
            if (f >= 0) {
                const int tok = a_sorted ? i : (int)(f / top_k);
                if (tok < a_lim) t = tok;
            }
        }
        s_tok[r] = t;
    }

    /* This column: which part of the output it lands in, and which weight row of the expert serves
     * it. A class narrower than the widest one leaves each part's tail columns at zero. */
    const uint32_t nn  = (uint32_t)(n < N ? n : 0);
    const uint32_t pp  = fy ? nn / fy : 0u;
    const uint32_t jj  = nn - pp * fy;
    const uint32_t fc  = c.n / parts;
    const bool col_live = (n < N) && (pp < parts) && (jj < fc);
    const uint32_t wrow = col_live ? pp * fc + jj : 0u;
    const int8_t* __restrict__ b_row = Wp + (size_t)wrow * c.w_ld;
    const uint16_t* __restrict__ s_row = Sp + (size_t)wrow * c.s_ld;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int ngrp = (int)((c.k + (uint32_t)kGRP - 1) / (uint32_t)kGRP);
    const int32_t kk = (int32_t)c.k;

    for (int g = 0; g < ngrp; ++g) {
        const int k0 = g * kGRP;

        /* The segment's codes: MT rows of the group, a dead row staged as zeros so the products are
         * the +0 libref sums. One row needs no staging -- the wave's four columns read the same 16
         * codes, so the load is a broadcast and the group keeps no barrier. */
        if constexpr (MT > 1) {
            for (int idx = tid; idx < MT * kUnits; idx += kSegThreads) {
                const int r = idx / kUnits;
                const int u = idx % kUnits;
                const int k = k0 + u * 16;
                const int32_t t = s_tok[r];
                uint32_t d[4] = { 0u, 0u, 0u, 0u };
                if (t >= 0 && k < kk) {
                    const int8_t* __restrict__ ap = A + (size_t)t * a_ld + k;
                    if (k + 16 <= kk) ld16_i8<ALIGN16>(ap, d);
                    else              ld16_i8_tail(ap, d, kk - k);
                }
                *(r2d_u32x4*)(&sA[r][u * 4]) = r2d_u32x4{ d[0], d[1], d[2], d[3] };
            }
            __syncthreads();
        }

        int32_t gi[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) gi[m] = 0;

        if (col_live) {
            const int k = k0 + kl * 16;
            uint32_t bw[4] = { 0u, 0u, 0u, 0u };
            if (k < kk) {
                const int8_t* __restrict__ bp = b_row + k;
                if (k + 16 <= kk) ld16_i8<ALIGN16>(bp, bw);
                else              ld16_i8_tail(bp, bw, kk - k);
            }
            if constexpr (MT == 1) {
                uint32_t aw[4] = { 0u, 0u, 0u, 0u };
                const int32_t t = s_tok[0];
                if (t >= 0 && k < kk) {
                    const int8_t* __restrict__ ap = A + (size_t)t * a_ld + k;
                    if (k + 16 <= kk) ld16_i8<ALIGN16>(ap, aw);
                    else              ld16_i8_tail(ap, aw, kk - k);
                }
                gi[0] = sdot4_i8x4(aw[0], bw[0], gi[0]);
                gi[0] = sdot4_i8x4(aw[1], bw[1], gi[0]);
                gi[0] = sdot4_i8x4(aw[2], bw[2], gi[0]);
                gi[0] = sdot4_i8x4(aw[3], bw[3], gi[0]);
            } else {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const r2d_u32x4 aw = *(const r2d_u32x4*)(&sA[m][kl * 4]);
                    gi[m] = sdot4_i8x4(aw.x, bw[0], gi[m]);
                    gi[m] = sdot4_i8x4(aw.y, bw[1], gi[m]);
                    gi[m] = sdot4_i8x4(aw.z, bw[2], gi[m]);
                    gi[m] = sdot4_i8x4(aw.w, bw[3], gi[m]);
                }
            }
        }

        /* The group closes: libref's fold in this lane, over the lane tree's exact sub-sum. The
         * activation's scale is read at the group's index of its own grid, which two weight groups
         * share when `a_group` is 256. */
        const float sb = col_live ? bf16_to_f32(s_row[g]) : 0.0f;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int32_t t = s_tok[m];
            const float sa = (has_as && t >= 0) ? AS[(size_t)t * as_ld + (g >> a_shift)] : 1.0f;
            acc[m] = moe_i8_fold(acc[m], i8_xor_sum<kKL>(gi[m]), sa, sb);
        }
        if constexpr (MT > 1) __syncthreads();
    }

    /* The group's first lane stores: the fold already ran in every lane of the group over the
     * tree's sub-sums, so every one of the eight holds the whole output and no exchange is left. A
     * dead row's accumulator is a sum of signed zeros, so the +0 libref writes is written instead
     * of its sign. */
    if (kl == 0 && n < N) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int i = (int)r0 + m;
            if (i >= (int)re) continue;
            Y[(size_t)i * y_ld + n] = f32_to_bf16(col_live && s_tok[m] >= 0 ? acc[m] : 0.0f);
        }
    }
}

/* One expert class's tables: a rank-3 WTAB of int8 planes [n, k] and its bf16 scale planes
 * [n, k / 128], both row-major. `cnt` is how many experts the class holds. */
static int moe_i8_cls_of(const RadTensor* w, const RadTensor* s, long long cnt, long long n,
                         long long k, MoeI8Cls* c) {
    if (!w || !s || w->rank != 3 || s->rank != 3) return R2D_NO(RAD_E_SHAPE);
    const long long ng = (k + kGRP - 1) / kGRP;
    if (w->shape[0] < cnt || w->shape[1] < n || w->shape[2] < k) return R2D_NO(RAD_E_SHAPE);
    if (s->shape[0] < cnt || s->shape[1] < n || s->shape[2] < ng) return R2D_NO(RAD_E_SHAPE);
    if (w->stride[2] != 1 || s->stride[2] != 1) return R2D_NO(RAD_E_STRIDE);
    if (w->stride[1] < k || s->stride[1] < ng) return R2D_NO(RAD_E_STRIDE);
    if (w->stride[0] < 0 || s->stride[0] < 0) return R2D_NO(RAD_E_STRIDE);
    if (!r2d_p(w) || !r2d_p(s)) return R2D_NO(RAD_E_INVAL);
    c->w    = (const int8_t*)r2d_p(w);
    c->s    = (const uint16_t*)r2d_p(s);
    c->w_s0 = (size_t)w->stride[0];             /* int8: an element is a byte */
    c->s_s0 = (size_t)(s->stride[0] * 2);
    c->n    = (uint32_t)n;
    c->k    = (uint32_t)k;
    c->w_ld = (uint32_t)w->stride[1];
    c->s_ld = (uint32_t)s->stride[1];
    return RAD_OK;
}

}  /* namespace */

/* moe_gemm_q's ten-operand schema: [a, a_scale, w, w_scale, sorted_tok, expert_offset, w_odd,
 * w_odd_scale, y, split]. */
extern "C" int r2d_rad_moe_gemm_q_i8(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || (std::strcmp(dt, "i8a8h") != 0 && std::strcmp(dt, "i8a8") != 0))
        return R2D_NO(RAD_E_DTYPE);
    if (r2d_geti_or(a, "group", 0) != kGRP) return R2D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* A  = r2d_opt(a, 0);
    const RadTensor* As = r2d_opt(a, 1);
    const RadTensor* W0 = r2d_opt(a, 2);
    const RadTensor* S0 = r2d_opt(a, 3);
    const RadTensor* ST = r2d_opt(a, 4);
    const RadTensor* OF = r2d_opt(a, 5);
    const RadTensor* W1 = r2d_opt(a, 6);
    const RadTensor* S1 = r2d_opt(a, 7);
    const RadTensor* Y  = r2d_opt(a, 8);
    if (!A || !W0 || !S0 || !ST || !OF || !W1 || !S1 || !Y) return R2D_NO(RAD_E_INVAL);
    /* `split` is a second kernel's partial sums, not this arm's form: the whole K is this block's. */
    if (r2d_opt(a, 9)) return R2D_NO(RAD_E_UNSUPPORTED);

    if (A->dtype != RAD_I8 || W0->dtype != RAD_I8 || W1->dtype != RAD_I8 || !r2d_is_bf16(Y) ||
        !r2d_is_bf16(S0) || !r2d_is_bf16(S1))
        return R2D_NO(RAD_E_DTYPE);
    if (ST->dtype != RAD_I32 || OF->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);
    /* The rotation's 1/128 lives in this stream, so a rotated activation without one is not a call
     * this row can answer; libref would read it as 1.0f, and nothing quantises such a pair. */
    if (As && As->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    const long long N0 = r2d_geti_or(a, "N", 0);
    const long long K0 = r2d_geti_or(a, "K", 0);
    const long long N1 = r2d_geti_or(a, "N_odd", N0);
    const long long K1 = r2d_geti_or(a, "K_odd", K0);
    const long long parts = r2d_geti_or(a, "parts", 1);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 1);
    /* The activation's scale group, the weight's when absent; 128 or 256, a power of two so the
     * grid's index is a shift of the weight group's. */
    const long long ag = r2d_geti_or(a, "a_group", kGRP);
    if (N0 < 1 || K0 < 1 || N1 < 1 || K1 < 1 || parts < 1 || n_expert < 1 || top_k < 1)
        return R2D_NO(RAD_E_SHAPE);
    if (ag != kGRP && ag != 2 * kGRP) return R2D_NO(RAD_E_UNSUPPORTED);
    if (N0 % parts || N1 % parts) return R2D_NO(RAD_E_SHAPE);

    const long long N = N0 > N1 ? N0 : N1;
    const long long K = K0 > K1 ? K0 : K1;
    if (N > 0x7fffffffLL || K > 0x7fffffffLL || n_expert > 65536LL) return R2D_NO(RAD_E_SHAPE);

    /* The output declares the rows: one per (token, slot), in the scatter's order. */
    long long yrows = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &yrows);
    if (y_ld < N || yrows < 1) return R2D_NO(RAD_E_STRIDE);
    const long long T = yrows;
    if (T > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(ST) < T || r2d_numel(OF) < n_expert + 1) return R2D_NO(RAD_E_SHAPE);

    /* `a_order` is explicit rather than inferred from the row count: an activation with one row per
     * token is the one a row count of T never tells apart from one per (token, slot). */
    int a_sorted = 0;
    const char* ord = r2d_gets(a, "a_order");
    if (ord && *ord) {
        if (!std::strcmp(ord, "sorted"))    a_sorted = 1;
        else if (std::strcmp(ord, "token")) return R2D_NO(RAD_E_UNSUPPORTED);
    }
    if (T % top_k) return R2D_NO(RAD_E_SHAPE);
    const long long AR = a_sorted ? T : T / top_k;
    long long arows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    if (a_ld < K || arows < AR) return R2D_NO(RAD_E_STRIDE);

    const long long nga = (K + ag - 1) / ag;
    const long long as_ld = As ? r2d_scale_pitch(As, nga) : 0;
    if (as_ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (As) {
        long long srows = 0;
        const long long p = r2d_rows_pitch(As, nga, &srows);
        if (p < nga || srows < AR) return R2D_NO(RAD_E_STRIDE);
    }

    /* Class q holds experts e with e % 2 == q at entry e / 2, ceil((n_expert - q) / 2) of them. */
    MoeI8Cls cls[2] = { MoeI8Cls{}, MoeI8Cls{} };
    const long long cnt[2] = { (n_expert + 1) / 2, n_expert / 2 };
    const long long Nq[2] = { N0, N1 }, Kq[2] = { K0, K1 };
    const RadTensor* Wt[2] = { W0, W1 };
    const RadTensor* St[2] = { S0, S1 };
    for (int q = 0; q < 2; ++q) {
        if (cnt[q] <= 0) continue;
        const int rc = moe_i8_cls_of(Wt[q], St[q], cnt[q], Nq[q], Kq[q], &cls[q]);
        if (rc < 0) return rc;
    }

    /* Every load of a full unit is sixteen bytes, so a row base has to be aligned: the planes of a
     * stacked or pointer table are the allocator's movement units and are, and a pitch that is not
     * a multiple of sixteen elements or a misaligned activation falls back to the byte path. */
    const bool w0_ok = (cls[0].w_ld % 16) == 0 &&
                       (cls[0].w_s0 == 0 || (r2d_aligned(cls[0].w, 16) && (cls[0].w_s0 % 16) == 0));
    const bool w1_ok = cnt[1] <= 0 || ((cls[1].w_ld % 16) == 0 &&
                       (cls[1].w_s0 == 0 || (r2d_aligned(cls[1].w, 16) && (cls[1].w_s0 % 16) == 0)));
    const bool aligned16 = r2d_aligned(r2d_p(A), 16) && ((a_ld % 16) == 0) && w0_ok && w1_ok;
    const hipStream_t st = (hipStream_t)stream;

    /* The segment height: the mean run, rounded up to a power of two. */
    long long avg = (T + n_expert - 1) / n_expert;
    if (avg < 1) avg = 1;
    int mt = 1;
    while (mt < avg && mt < 16) mt <<= 1;

    const uint32_t fy = (uint32_t)(N / parts);
    const int32_t  a_shift = (ag == 2 * kGRP) ? 1 : 0;
    const uint32_t parts_u = (uint32_t)parts;
    const long long ny = (N + kSlots - 1) / kSlots;
    const long long nx = (T + (long long)mt - 1) / mt + n_expert + 1;
    if (ny > 65535LL || nx > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)nx, (unsigned)ny);
    const dim3 block((unsigned)kSegThreads);

#define R2D_MOEI8_ARGS                                                                          \
    (const int8_t*)r2d_p(A), (const float*)(As ? r2d_p(As) : nullptr), (int32_t)(As != nullptr), \
        (const int32_t*)r2d_p(ST), (const int32_t*)r2d_p(OF), (uint16_t*)r2d_wp(Y), (int32_t)T,  \
        (int32_t)N, (int32_t)n_expert, (int32_t)top_k, a_sorted, (int32_t)AR, (int32_t)a_ld,     \
        (int32_t)as_ld, (int32_t)y_ld, parts_u, fy, a_shift, cls[0], cls[1]

#define R2D_MOEI8_LAUNCH(MTV, ALIGNED)                                                          \
    moe_i8_seg_kernel<MTV, ALIGNED><<<grid, block, 0, st>>>(R2D_MOEI8_ARGS)

#define R2D_MOEI8_MT(MTV)                                                                       \
    do {                                                                                        \
        if (aligned16) R2D_MOEI8_LAUNCH(MTV, true);                                             \
        else           R2D_MOEI8_LAUNCH(MTV, false);                                            \
    } while (0)

    if (mt <= 1)       R2D_MOEI8_MT(1);
    else if (mt == 2)  R2D_MOEI8_MT(2);
    else if (mt <= 4)  R2D_MOEI8_MT(4);
    else if (mt <= 8)  R2D_MOEI8_MT(8);
    else               R2D_MOEI8_MT(16);

#undef R2D_MOEI8_MT
#undef R2D_MOEI8_LAUNCH
#undef R2D_MOEI8_ARGS

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
