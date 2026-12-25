/* r2d_gemm_i8a8h.hip -- gemm_nt_q at dtype i8a8h, group 256 (IQ8R): the w8a8 trunk GEMM on RDNA2.
 *
 *   y[M, N] = a[M, K] @ b[N, K]^T,  a int8 codes, b int8 codes, y bf16
 *
 * a is the rotation's activation (had_quant_act_i8g: codes of the fwht128 rotation of a row, one f32
 * scale per (row, 256 of K)); b is IQ8R's weight, int8 codes of the same 128-wide rotation with one
 * u8 and one bf16 scale per (row, 256 of K), their product the single bf16 the layout hands over
 * (r2d_layout.cpp). Both operands are the same grid, so the GEMM is one int8 dot per output, and the
 * rotation's 1/128 sits in the stored scales: nothing here rotates or dequantises anything.
 *
 * ================================================================== the arithmetic
 *
 * libref's quant_dot, which is the definition:
 *
 *   for each group g of 256 k, ascending:
 *       sub = sum over the group of a[m,k] * b[n,k]      (int32, exact)
 *       acc = acc + (sub * a_scale[m][g]) * b_scale[n][g] (three f32 roundings, this order)
 *
 * `sub` is exact: |sub| <= 256 * 128 * 128 < 2^23, so every partial sum libref forms in f32 is an
 * integer it holds exactly, and the integer the VALU's v_dot4_i32_i8 accumulates is the same number.
 * Only the fold's order is left, and it is libref's: one group's sub-sum scaled twice and added,
 * ascending g, one rounding a step. `-ffp-contract=off` (rad_hipify sets it on every unit) keeps the
 * two multiplies and the add from becoming an FMA, and (sub*sb)*sa differs from (sub*sa)*sb in the
 * last bit, so the order in iq8r_fold is the contract.
 *
 * Every output is therefore libref's bit for bit in BOTH arms: one lane carries an output's whole K,
 * the int32 group sums are order-free, and the fold is a serial chain in ascending g. That is the
 * bf16 GEMM's tile claim without the decode arm's lane-split qualification -- int8 has no rounding
 * to reorder inside a group, so the decode arm splits K over eight lanes and still lands on
 * libref's bytes (the split sums are exact integers).
 *
 * ================================================================== the arms
 *
 *   decode (M <= 16): the weight rows stream through the lanes and the group's activation codes are
 *     staged in LDS once, so the 2 to 32 MiB a decode step reads are read once each, 128 B a weight
 *     row a step (KL = 8 lanes x 16 codes). At M = 1 there is no row to amortise a stage over: one
 *     block per output column holds one activation row in registers, reads it from global with the
 *     weight and takes no barrier -- the kernel then moves b's bytes and nothing else, and the
 *     staged path would only add a stage, a sync and a hundred LDS dwords an output.
 *
 *   tiled (M > 16): r2d_tile64.h's 64 x 64 tile -- four waves, a 32 x 32 quarter a wave, 4 rows by
 *     8 columns a lane, the same store functor r2d::tile64_kernel calls -- over int8 codes staged
 *     128 K at a time. One 8-code unit of a stage costs a lane 4 activation dwords and 8 weight
 *     dwords of LDS and gives 64 v_dot4_i32_i8, 256 MACs: a quarter of an LDS dword a product.
 *
 * A group is a compile-time 256: the band's scale group, and what bounds `sub` below 2^23. `K` is a
 * multiple of it (the row states so and the entry point enforces it), so no K tail exists and no
 * zero is staged. `N` and `M` are free: both arms bound their stores and read the scale streams only
 * for the rows and columns they own.
 *
 * dtypes and groups this row does not serve are refused at selection by its constraints and again by
 * its entry point: the rotated int8 grid at group 128 (i8a8h with one bf16 scale level), the i4/i5/
 * i6/tcq families that share the dtype, the plain i8a8 grid (no rotation), a non-int8 activation,
 * fp8, mxfp4, and any K that is not whole 256-groups. libgeneric serves all of them.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_i8.h"
#include "r2d_plugin.h"
#include "r2d_tile64.h"

namespace {

/* The int8 code paths this unit shares with the routed experts' GEMM (r2d_moe_i8.hip) are the
 * header's: the lane tree that closes a group, the 16-code unit, and the scale streams' pitch. */
using r2d_i8::i8_xor_sum;
using r2d_i8::ld16_i8;

/* IQ8R's scale group along K: one fold a 256 of K, and the bound that makes a group's int32 sum an
 * f32 libref can hold exactly. The narrow form is the same arithmetic a 128 of K at a time, which is
 * what the retrieval FFNs store (`codes=i8 group=128 scale=bf16 transform=fwht128`, one bf16 level
 * instead of the joined u8/bf16 pair): a group's 128 int8 products still sum inside an i32, so the
 * fold is libref's either way and only the number of groups changes. */
constexpr int kIQ8RGroup = 256;
constexpr int kIQ8RGroupNarrow = 128;

/* libref's fold, one group of one output. `sub` is the group's int32 dot sum. */
__device__ __forceinline__ float iq8r_fold(float acc, int32_t sub, float sa, float sb) {
    const float t = (float)sub * sa;
    return acc + t * sb;
}

/* ================================================================== decode arm (M <= 16)
 *
 * KL lanes walk one weight row: lane kl holds the 16 codes at k = g*256 + s*KL*16 + kl*16, so a
 * group closes after two steps and the KL partial sums (exact integers) are one sub-sum. All MT
 * activation rows come from LDS, so the weight dword is reused MT times, and a block covers
 * (NTHR/32) * (32/KL) weight rows.
 */
template <int GRP, int MT, int KL, int NTHR, bool ALIGN16>
__global__ __launch_bounds__(NTHR) void gemm_i8_decode_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, const int8_t* __restrict__ B,
    const uint16_t* __restrict__ BS, uint16_t* __restrict__ Y, int M, int N, int K, int a_ld,
    int b_ld, int y_ld, int as_ld, int bs_ld) {
    constexpr int kWaves    = NTHR / kWave;
    constexpr int kRowsWave = kWave / KL;
    constexpr int kRowsBlk  = kWaves * kRowsWave;
    constexpr int kSteps    = GRP / (KL * 16);             /* a group's 16-code steps a lane */
    constexpr int kRowW     = GRP / 4;                     /* dwords of a staged activation row */
    constexpr int kUnits    = GRP / 16;                    /* 16-code units a row */

    __shared__ __align__(16) uint32_t sA[MT][kRowW];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int wr   = lane / KL;
    const int kl   = lane & (KL - 1);

    const int n = (int)blockIdx.x * kRowsBlk + wave * kRowsWave + wr;
    const bool live = n < N;
    const int8_t* __restrict__ b_row = live ? (B + (size_t)n * b_ld) : B;

    float   acc[MT];
    int32_t gi[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int ngrp = K / GRP;

    /* At one token the arm is the weight stream and nothing else, so it keeps the next group's lane
     * slice in flight while the current one's dots retire: the stream is 128 B a group a row, too
     * short for the memory pipe to cover on its own, and a wave that waits for each 128 B before
     * issuing the next leaves the pipe idle for the length of eight dots and a fold. */
#define R2D_IQ8R_SLICE(gg, bw_, aw_)                                                       \
    _Pragma("unroll") for (int s_ = 0; s_ < kSteps; ++s_) {                                 \
        const int k_ = s_ * (KL * 16) + kl * 16;                                            \
        ld16_i8<ALIGN16>(b_row + (size_t)(gg) * GRP + k_, bw_[s_]);                         \
        ld16_i8<ALIGN16>(A + (size_t)(gg) * GRP + k_, aw_[s_]);                             \
    }
    uint32_t bw[kSteps][4], aw[kSteps][4];
    if constexpr (MT == 1) {
        if (live) R2D_IQ8R_SLICE(0, bw, aw);
    }

    for (int g = 0; g < ngrp; ++g) {
        /* One activation row needs no LDS: the wave's four rows read the same 16 codes, so the load
         * is a broadcast and the group loop keeps no barrier -- at one token this kernel is the
         * weight stream, and a barrier an eighth of a KiB apart only keeps the loads apart. */
        if constexpr (MT == 1) {
            uint32_t nw[kSteps][4], na[kSteps][4];
            const bool more = live && (g + 1 < ngrp);
            if (more) R2D_IQ8R_SLICE(g + 1, nw, na);
            int32_t v = 0;
            if (live) {
#pragma unroll
                for (int s = 0; s < kSteps; ++s) {
                    v = sdot4_i8x4(aw[s][0], bw[s][0], v);
                    v = sdot4_i8x4(aw[s][1], bw[s][1], v);
                    v = sdot4_i8x4(aw[s][2], bw[s][2], v);
                    v = sdot4_i8x4(aw[s][3], bw[s][3], v);
                }
            }
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    bw[s][i] = more ? nw[s][i] : bw[s][i];
                    aw[s][i] = more ? na[s][i] : aw[s][i];
                }
            }
            const float sb = live ? bf16_to_f32(BS[(size_t)n * bs_ld + g]) : 0.0f;
            acc[0] = iq8r_fold(acc[0], i8_xor_sum<KL>(v), AS[g], sb);
            continue;
        }
        for (int idx = tid; idx < MT * kUnits; idx += NTHR) {
            const int r  = idx / kUnits;
            const int c  = idx % kUnits;
            const int rr = (r < M) ? r : (M - 1);
            uint32_t d[4];
            ld16_i8<ALIGN16>(A + (size_t)rr * a_ld + g * GRP + c * 16, d);
            *(r2d_u32x4*)(&sA[r][c * 4]) = r2d_u32x4{ d[0], d[1], d[2], d[3] };
        }
        __syncthreads();

#pragma unroll
        for (int m = 0; m < MT; ++m) gi[m] = 0;
        if (live) {
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const int k = s * (KL * 16) + kl * 16;
                uint32_t bw[4];
                ld16_i8<ALIGN16>(b_row + g * GRP + k, bw);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const r2d_u32x4 aw = *(const r2d_u32x4*)(&sA[m][k / 4]);
                    int32_t v = gi[m];
                    v = sdot4_i8x4(aw.x, bw[0], v);
                    v = sdot4_i8x4(aw.y, bw[1], v);
                    v = sdot4_i8x4(aw.z, bw[2], v);
                    v = sdot4_i8x4(aw.w, bw[3], v);
                    gi[m] = v;
                }
            }
        }

        /* One group of the fold chain, in the lane that will store, after the KL partials have been
         * gathered: the sum is an exact integer, so the tree is libref's group sub-sum. */
        const float sb = live ? bf16_to_f32(BS[(size_t)n * bs_ld + g]) : 0.0f;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float sa = (m < M) ? AS[(size_t)m * as_ld + g] : 0.0f;
            acc[m] = iq8r_fold(acc[m], i8_xor_sum<KL>(gi[m]), sa, sb);
        }
        __syncthreads();
    }

    if (live && kl == 0) {
#pragma unroll
        for (int m = 0; m < MT; ++m)
            if (m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[m]);
    }
}
#undef R2D_IQ8R_SLICE

/* ================================================================== tiled arm (M > 16)
 *
 * r2d_tile64.h's tile: block tile, wave quarters, the lane's 4 x 8 outputs, and its store functor
 * `Ep`, called in the lane that owns the element. What changes is the operand (int8 codes, so the
 * panel is codes and the product is v_dot4_i32_i8) and the group: a stage is 128 codes, so a group
 * is two stages and the fold runs once between them.
 *
 * The panel stride is 36 dwords: 32 of codes plus 4 of padding, so the 8 rows a lane group reads
 * land on banks 4r+d -- eight disjoint four-dword blocks, which is the 128 B an LDS phase wants.
 */
constexpr int kTileStageK = 128;                              /* codes a stage */
constexpr int kTileStageW = kTileStageK / 4 + 4;              /* dwords a row, padded */
constexpr int kTileUnits  = kTileStageK / 16;                 /* 16-code units a row */

template <int GRP, bool ALIGN16, class Ep>
__global__ __launch_bounds__(r2d::kTileThreads) R2D_WAVES(2) void gemm_i8_tile_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS, const int8_t* __restrict__ B,
    const uint16_t* __restrict__ BS, uint16_t* __restrict__ Y, int M, int N, int K, int a_ld,
    int b_ld, int y_ld, int as_ld, int bs_ld, Ep ep) {
    __shared__ __align__(16) uint32_t sA[r2d::kTileTM][kTileStageW];
    __shared__ __align__(16) uint32_t sB[r2d::kTileTN][kTileStageW];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int lr   = lane & 7;                  /* 0..7  -- 4 rows each */
    const int lc   = lane >> 3;                 /* 0..3  -- 8 columns each */

    const int mblk = (int)blockIdx.y * r2d::kTileTM;
    const int nblk = (int)blockIdx.x * r2d::kTileTN;
    const int qm   = (wave >> 1) * 32;
    const int qn   = (wave & 1) * 32;
    const int m0   = mblk + qm;
    const int n0   = nblk + qn;

    float   acc[4][8];
    int32_t iacc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int ngrp = K / GRP;
    for (int g = 0; g < ngrp; ++g) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) iacc[i][j] = 0;

        for (int s = 0; s < GRP / kTileStageK; ++s) {
            const int k0 = g * GRP + s * kTileStageK;
            for (int idx = tid; idx < r2d::kTileTM * kTileUnits; idx += r2d::kTileThreads) {
                const int r = idx / kTileUnits;
                const int c = idx % kTileUnits;
                const int m = mblk + r;
                uint32_t d[4];
                if (m < M) ld16_i8<ALIGN16>(A + (size_t)m * a_ld + k0 + c * 16, d);
                else       d[0] = d[1] = d[2] = d[3] = 0u;
                *(r2d_u32x4*)(&sA[r][c * 4]) = r2d_u32x4{ d[0], d[1], d[2], d[3] };
            }
            for (int idx = tid; idx < r2d::kTileTN * kTileUnits; idx += r2d::kTileThreads) {
                const int r = idx / kTileUnits;
                const int c = idx % kTileUnits;
                const int n = nblk + r;
                uint32_t d[4];
                if (n < N) ld16_i8<ALIGN16>(B + (size_t)n * b_ld + k0 + c * 16, d);
                else       d[0] = d[1] = d[2] = d[3] = 0u;
                *(r2d_u32x4*)(&sB[r][c * 4]) = r2d_u32x4{ d[0], d[1], d[2], d[3] };
            }
            __syncthreads();

#pragma unroll
            for (int u = 0; u < kTileStageK / 8; ++u) {      /* 8-code units: 2 dwords */
                const int c = u * 2;
                uint32_t aw[4][2], bw[8][2];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const r2d_u32x2 v = *(const r2d_u32x2*)(&sA[qm + lr + 8 * i][c]);
                    aw[i][0] = v.x; aw[i][1] = v.y;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const r2d_u32x2 v = *(const r2d_u32x2*)(&sB[qn + lc + 4 * j][c]);
                    bw[j][0] = v.x; bw[j][1] = v.y;
                }
#pragma unroll
                for (int d = 0; d < 2; ++d)
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 8; ++j)
                            iacc[i][j] = sdot4_i8x4(aw[i][d], bw[j][d], iacc[i][j]);
            }
            __syncthreads();
        }

        /* The group closes: libref's fold, in this lane's four rows and eight columns. */
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + lr + 8 * i;
            const float sa = (m < M) ? AS[(size_t)m * as_ld + g] : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = n0 + lc + 4 * j;
                const float sb = (n < N) ? bf16_to_f32(BS[(size_t)n * bs_ld + g]) : 0.0f;
                acc[i][j] = iq8r_fold(acc[i][j], iacc[i][j], sa, sb);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + lr + 8 * i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + lc + 4 * j;
            if (n < N) Y[(size_t)m * y_ld + n] = ep(m, n, acc[i][j]);
        }
    }
}

}  /* namespace */

/* gemm_nt_q's schema: [a, a_scale, b, b_scale, y] (a_sum and b_ref absent). One body, two rows: the
 * wide group (256, IQ8R's trunk form) and the narrow one (128, the retrieval FFNs' single bf16
 * level). Both arms are the same arithmetic a group at a time, so GRP is a template parameter and
 * nothing else differs. */
template <int GRP>
static int gemm_i8a8h_apply(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "i8a8h") != 0) return R2D_NO(RAD_E_DTYPE);
    /* The group is part of the arithmetic (one fold a group, and the bound that keeps a group's sum
     * an f32), so it is not a parameter a row can vary: each row answers its own and refuses the
     * other. */
    if (r2d_geti_or(a, "group", 0) != GRP) return R2D_NO(RAD_E_UNSUPPORTED);
    /* The unclaimed bands: a stored form of several parts, a scale grid over rows, a trellis. */
    if (r2d_geti_or(a, "pb1", 0) || r2d_geti_or(a, "pb2", 0) || r2d_geti_or(a, "w_rb", 0) ||
        r2d_geti_or(a, "split_n", 0))
        return R2D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* A  = r2d_opt(a, 0);
    const RadTensor* As = r2d_opt(a, 1);
    const RadTensor* B  = r2d_opt(a, 2);
    const RadTensor* Bs = r2d_opt(a, 3);
    const RadTensor* Y  = r2d_opt(a, 4);
    if (!A || !As || !B || !Bs || !Y) return R2D_NO(RAD_E_INVAL);
    /* `a_sum` is the asymmetric grids' zero-point correction and `b_ref` an mxfp4 weight's reference
     * exponent; this grid has neither, so a call passing one is refused rather than answered. */
    if (r2d_opt(a, 5) || r2d_opt(a, 6)) return R2D_NO(RAD_E_UNSUPPORTED);
    if (A->dtype != RAD_I8 || B->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    if (!r2d_is_bf16(Bs) || !r2d_is_bf16(Y)) return R2D_NO(RAD_E_DTYPE);
    /* The rotation's 1/128 lives in this stream, so a rotated activation without one is not a call
     * this row can answer (libref would read it as 1.0f; nothing quantises such a pair). */
    if (As->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    const long long N = r2d_geti_or(a, "N", B->rank >= 2 ? r2d_dim(B, (int)B->rank - 2) : 0);
    const long long K = r2d_geti_or(a, "K", B->rank >= 2 ? r2d_dim(B, (int)B->rank - 1) : 0);
    if (N < 1 || K < 1 || N > 0x7fffffffLL || K > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if ((K % GRP) != 0) return R2D_NO(RAD_E_SHAPE);
    const long long ng = K / GRP;

    const long long ynel = r2d_numel(Y);
    if (ynel < N || (ynel % N) != 0) return R2D_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(A) < M * K || r2d_numel(B) < N * K) return R2D_NO(RAD_E_SHAPE);

    long long arows = 0, brows = 0, yrows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    const long long b_ld = r2d_rows_pitch(B, K, &brows);
    const long long y_ld = r2d_rows_pitch(Y, N, &yrows);
    if (a_ld < K || b_ld < K || y_ld < N) return R2D_NO(RAD_E_STRIDE);
    if (arows < M || brows < N || yrows < M) return R2D_NO(RAD_E_SHAPE);

    /* One scale a (row, group): [rows, ng] at its own row pitch. `b_scale` is the weight's stored
     * plane (r2d_layout.cpp writes one bf16 a (row, group)) and may arrive declared over its codes'
     * width -- a joined declaration the loader resolves to this plane -- so a dense row-major plane
     * of either spelling is accepted and nothing else is. */
    const long long as_ld = r2d_scale_pitch(As, ng);
    const long long bs_ld = r2d_scale_pitch(Bs, ng);
    if (as_ld < 0 || bs_ld < 0) return R2D_NO(RAD_E_STRIDE);

    /* 16-byte codes both sides; a row pitch that keeps them aligned, or the byte paths. */
    const bool aligned16 = r2d_aligned(r2d_p(A), 16) && r2d_aligned(r2d_p(B), 16) &&
                           ((a_ld % 16) == 0) && ((b_ld % 16) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const int8_t*   Ap = (const int8_t*)r2d_p(A);
    const float*    Sp = (const float*)r2d_p(As);
    const int8_t*   Bp = (const int8_t*)r2d_p(B);
    const uint16_t* Bq = (const uint16_t*)r2d_p(Bs);
    uint16_t*       Yp = (uint16_t*)r2d_wp(Y);
    const int       iM = (int)M, iN = (int)N, iK = (int)K;

    if (M <= 16) {
        /* 8 lanes a weight row, 4 rows a wave, 8 waves a block: 32 weight rows a block. Every
         * activation row of the call rides along in LDS, so one weight byte serves all MT of them. */
        constexpr int kDecKL = 8;
#define R2D_IQ8R_DEC(MTV, NTHR)                                                                  \
        do {                                                                                     \
            constexpr int kRows = ((NTHR) / kWave) * (kWave / kDecKL);                           \
            const dim3 grid((unsigned)((iN + kRows - 1) / kRows));                               \
            const dim3 block((unsigned)(NTHR));                                                  \
            if (aligned16) {                                                                     \
                gemm_i8_decode_kernel<GRP, MTV, kDecKL, NTHR, true><<<grid, block, 0, st>>>(      \
                    Ap, Sp, Bp, Bq, Yp, iM, iN, iK, (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld,  \
                    (int)bs_ld);                                                                 \
            } else {                                                                             \
                gemm_i8_decode_kernel<GRP, MTV, kDecKL, NTHR, false><<<grid, block, 0, st>>>(     \
                    Ap, Sp, Bp, Bq, Yp, iM, iN, iK, (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld,  \
                    (int)bs_ld);                                                                 \
            }                                                                                    \
        } while (0)
        /* A block is whole waves, so its 8-wave shape is the one that has to fit the VALU's
         * registers: 16 rows of accumulators (f32 and int32 each) fit two waves a SIMD only to
         * MT = 8, so the widest one runs four waves a block instead. */
        if (M <= 1)       R2D_IQ8R_DEC(1, 256);
        else if (M <= 2)  R2D_IQ8R_DEC(2, 256);
        else if (M <= 4)  R2D_IQ8R_DEC(4, 256);
        else if (M <= 8)  R2D_IQ8R_DEC(8, 256);
        else              R2D_IQ8R_DEC(16, 128);
#undef R2D_IQ8R_DEC
    } else {
        const dim3 grid((unsigned)((N + r2d::kTileTN - 1) / r2d::kTileTN),
                        (unsigned)((M + r2d::kTileTM - 1) / r2d::kTileTM));
        const dim3 block((unsigned)r2d::kTileThreads);
        if (aligned16) {
            gemm_i8_tile_kernel<GRP, true, r2d::StorePlain><<<grid, block, 0, st>>>(
                Ap, Sp, Bp, Bq, Yp, iM, iN, iK, (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld,
                (int)bs_ld, r2d::StorePlain{});
        } else {
            gemm_i8_tile_kernel<GRP, false, r2d::StorePlain><<<grid, block, 0, st>>>(
                Ap, Sp, Bp, Bq, Yp, iM, iN, iK, (int)a_ld, (int)b_ld, (int)y_ld, (int)as_ld,
                (int)bs_ld, r2d::StorePlain{});
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

/* IQ8R's trunk form: one u8 and one bf16 scale a 256 of K, joined by r2d_layout.cpp. */
extern "C" int r2d_rad_gemm_i8a8h(const RadArgs* a, RadStream stream) {
    return gemm_i8a8h_apply<kIQ8RGroup>(a, stream);
}

/* The retrieval FFNs' form: one bf16 scale a 128 of K and a 128-wide rotation. */
extern "C" int r2d_rad_gemm_i8a8h_g128(const RadArgs* a, RadStream stream) {
    return gemm_i8a8h_apply<kIQ8RGroupNarrow>(a, stream);
}
