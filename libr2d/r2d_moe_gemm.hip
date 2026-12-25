/* r2d_moe_gemm.hip -- moe_gemm on RDNA2 (dtype="bf16"): the grouped twin of the bf16 GEMM.
 *
 *   y[i, :] = a[row(i), :] @ w[e(i)]^T   for every row i of the expert-sorted order,
 *   e(i) the expert whose offset range holds i, row(i) per `a_order`.
 *
 * A MoE layer's two projections are the same op: gate_up reads one activation row per token
 * (`a_order` "token", row sorted_tok[i] / top_k) and down reads the scatter's output, one row per
 * (token, slot) ("sorted", row i). `w` is a weight table of n_expert [N, K] planes, and a dropped
 * slot (sorted_tok < 0) is a row of zeros.
 *
 * The rows are grouped by expert, so one block serves one expert's run of rows and stages that
 * expert's weight tile once. Which expert owns row i is libref's binary search: the largest e with
 * off[e] <= i, floored at expert 0 and capped at the last. The runs are therefore
 * [off[e], off[e+1]) for 1 <= e < n_expert, [0, off[1]) for the first expert -- a row below off[0]
 * is the first expert's row, as it is for libref and libavx -- and [off[n_expert-1], T) for the
 * last. They tile [0, T) exactly, so every output row has one block that writes it and nothing has
 * to be zeroed twice: a dropped slot's row is staged as zeros and stored as +0.
 *
 * Two arms, split where both of the plain GEMM's bands would end -- sixteen tokens' worth of slots
 * and no expert run longer than one segment of sixteen rows:
 *
 *   decode (T <= 16 * top_k and T <= 16 * n_expert): the weight rows stream through the lanes and
 *     the run's activation rows sit in LDS, so an expert's plane is read once however few rows it
 *     has -- a decode step is 6 rows over 64 experts, where a 64-row tile would spend 64 rows of
 *     products on each of them. K is split over KL = 8 lanes per weight row and the eight partials
 *     summed in a lane tree, which is a different order of the same arithmetic than libref's chain:
 *     4e-5 rel_l2, up to one bf16 step on an element that lands on a rounding boundary.
 *
 *   tiled (everything above): r2d_tile64.h's 64 x 64 tile, whose lanes own their outputs through
 *     the whole K and are therefore libref's bytes. The activation rows are gathered one per tile
 *     row, the weight rows are one expert's plane, and the tile base is the run's first row, so a
 *     grouped row of the output is the plain GEMM's row for that expert bit for bit. The grid is an
 *     upper bound -- one run of 64 rows plus one tile for each expert, since the true count needs
 *     the offsets on the host -- and a block past the last tile reads the offsets and exits.
 *
 * Both arms stage a K tail as zeros, so neither N nor K has to be a multiple of anything. Every
 * product is an f32 MAC added one rounding at a time, with no FMA contraction and no
 * reassociation across k (rad_hipify compiles this unit -ffp-contract=off).
 *
 * The band costs what it is worth at its edge: above sixteen tokens a 64-row tile serves a run of a
 * row or two, so on the 6700 XT a 17-token gate_up at [896, 1280] takes 1.6 ms where the narrow arm
 * took 0.6 ms at 16. Widening the narrow arm to `T <= 16 * n_expert` (a run of at most sixteen rows
 * a segment, whatever the token count) would take that back, and would put the split-K order under
 * every prefill up to a thousand rows; the height stays the plain GEMM's because a grouped GEMM's
 * answer should not depend on a batch size. */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_moe.h"
#include "r2d_plugin.h"
#include "r2d_tile64.h"

namespace {

/* The weight table's entries and the expert runs are the header's: the int8 grouped GEMM
 * (r2d_moe_i8.hip) reads the same two, and the two ops have to agree on which expert owns a row. */
using r2d_moe::moe_tile_of;
using r2d_moe::moe_wtab_at;

/* ================================================================== the tiled arm (T > 16)
 *
 * The tile base is a run's first row, so the tile's rows are the sorted rows [r0, r0 + 64) clipped
 * to the run; a row of the tail past the run is neither computed nor written. The activation row of
 * a tile row is gathered, the weight rows are the run's expert, and a dead row (a dropped slot, or
 * a token past the activation) stages zeros.
 */
template <bool ALIGNED16>
__global__ __launch_bounds__(r2d::kTileThreads) R2D_WAVES(2) void moe_tile64_kernel(
    const uint16_t* __restrict__ A, const void* const* __restrict__ tab, size_t w_s0,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ Y, uint32_t T, int N, int K, uint32_t n_expert, uint32_t top_k,
    int a_sorted, int tok_lim, int a_ld, int w_ld, int y_ld) {
    using namespace r2d;

    uint32_t e = 0, r0 = 0, re = 0;
    if (!moe_tile_of((uint32_t)blockIdx.x, off, n_expert, T, (uint32_t)kTileTM, &e, &r0, &re))
        return;
    if (e == UINT32_MAX) {
        const int tid  = (int)threadIdx.x;
        const int lane = tid & (kWave - 1);
        const int wave = tid / kWave;
        const int lr   = lane & 7;
        const int lc   = lane >> 3;
        const int n0   = (int)blockIdx.y * kTileTN + (wave & 1) * 32;
        const int qm   = (wave >> 1) * 32;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = (int)r0 + qm + lr + 8 * i;
            if (m >= (int)re) continue;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int n = n0 + lc + 4 * j;
                if (n < N) Y[(size_t)m * y_ld + n] = 0u;
            }
        }
        return;
    }
    const uint16_t* __restrict__ Wp = (const uint16_t*)moe_wtab_at(tab, w_s0, e);

    __shared__ __align__(16) uint32_t sA[kTileTM][kTilePad];
    __shared__ __align__(16) uint32_t sB[kTileTN][kTilePad];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int lr   = lane & 7;
    const int lc   = lane >> 3;

    const int mblk = (int)r0;
    const int nblk = (int)blockIdx.y * kTileTN;
    const int qm   = (wave >> 1) * 32;
    const int qn   = (wave & 1) * 32;
    const int n0   = nblk + qn;

    /* A tile row's activation row: dropped slots, rows past the run and tokens past the activation
     * read no memory at all. */
    auto row_a = [&](int r) -> const uint16_t* {
        const int i = mblk + r;
        if (i >= (int)re) return nullptr;
        const int32_t f = sorted[i];
        if (f < 0) return nullptr;
        const int t = a_sorted ? i : (int)(f / (int32_t)top_k);
        return t < tok_lim ? A + (size_t)t * a_ld : nullptr;
    };
    auto row_b = [&](int r) -> const uint16_t* {
        const int n = nblk + r;
        return n < N ? Wp + (size_t)n * w_ld : nullptr;
    };

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kTileKC) {
        stage64<ALIGNED16, kTileTM>(sA, row_a, k0, K, tid);
        stage64<ALIGNED16, kTileTN>(sB, row_b, k0, K, tid);
        __syncthreads();
        tile64_mac(sA, sB, qm, qn, lr, lc, acc);
        __syncthreads();
    }

    /* A dead row's accumulator is a sum of signed zeros, whose sign is not libref's: write the +0
     * the reference writes. Rows past the run belong to another block. */
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int rt = qm + lr + 8 * i;                 /* this lane's row inside the tile */
        const int m  = mblk + rt;
        if (m >= (int)re) continue;
        const bool live = row_a(rt) != nullptr;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + lc + 4 * j;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(live ? acc[i][j] : 0.0f);
        }
    }
}

/* ================================================================== the decode arm (T <= 16)
 *
 * KL lanes walk one weight row: lane kl holds the 8 bf16 at k = s*KL*8 + kl*8, so a wave covers
 * kWave/KL weight rows and a block (NTHR/32) * (32/KL) of them. All MT rows of the run are read
 * from LDS, so one weight dword serves every one of them, and each block reads the run's activation
 * once per K chunk instead of once per weight row.
 */
template <int MT, int KL, int NTHR, bool ALIGNED16>
__global__ __launch_bounds__(NTHR) void moe_decode_kernel(
    const uint16_t* __restrict__ A, const void* const* __restrict__ tab, size_t w_s0,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ off,
    uint16_t* __restrict__ Y, uint32_t T, int N, int K, uint32_t n_expert, uint32_t top_k,
    int a_sorted, int tok_lim, int a_ld, int w_ld, int y_ld) {
    constexpr int kWaves    = NTHR / kWave;
    constexpr int kRowsWave = kWave / KL;
    constexpr int kRowsBlk  = kWaves * kRowsWave;
    constexpr int kSteps    = 2;
    constexpr int kChunkK   = kSteps * KL * 8;      /* wide enough to hide the barriers */
    constexpr int kUnitsRow = kChunkK / 8;
    constexpr int kChunkW   = kChunkK / 2;          /* dwords of one staged activation row */

    uint32_t e = 0, r0 = 0, re = 0;
    if (!moe_tile_of((uint32_t)blockIdx.x, off, n_expert, T, (uint32_t)MT, &e, &r0, &re)) return;
    if (e == UINT32_MAX) {
        const int tid  = (int)threadIdx.x;
        const int lane = tid & (kWave - 1);
        const int wave = tid / kWave;
        const int wr   = lane / KL;
        const int kl   = lane & (KL - 1);
        const int n    = (int)blockIdx.y * kRowsBlk + wave * kRowsWave + wr;
        if (n < N && kl == 0) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int i = (int)r0 + m;
                if (i < (int)re) Y[(size_t)i * y_ld + n] = 0u;
            }
        }
        return;
    }
    const uint16_t* __restrict__ Wp = (const uint16_t*)moe_wtab_at(tab, w_s0, e);

    __shared__ __align__(16) uint32_t sA[MT][kChunkW];
    __shared__ int32_t s_tok[MT];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int wr   = lane / KL;                     /* weight row inside the wave */
    const int kl   = lane & (KL - 1);

    /* The run's rows, hoisted: the row source is read per K chunk and per store. */
    for (int r = tid; r < MT; r += NTHR) {
        const int i = (int)r0 + r;
        int32_t t = -1;
        if (i < (int)re) {
            const int32_t f = sorted[i];
            if (f >= 0) {
                const int tok = a_sorted ? i : (int)(f / (int32_t)top_k);
                if (tok < tok_lim) t = tok;
            }
        }
        s_tok[r] = t;
    }
    __syncthreads();

    const int n = (int)blockIdx.y * kRowsBlk + wave * kRowsWave + wr;
    const bool live = n < N;
    const uint16_t* __restrict__ b_row = live ? (Wp + (size_t)n * w_ld) : Wp;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kChunkK) {
        constexpr int kTotal = MT * kUnitsRow;
        for (int idx = tid; idx < kTotal; idx += NTHR) {
            const int r  = idx / kUnitsRow;
            const int c8 = idx % kUnitsRow;
            const int k  = k0 + c8 * 8;
            const int32_t t = s_tok[r];
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            if (t >= 0 && k < K) {
                const uint16_t* __restrict__ ap = A + (size_t)t * a_ld + k;
                if (k + 8 <= K && ALIGNED16) {
                    const r2d_u32x4 v =
                        *(const __attribute__((address_space(1))) r2d_u32x4*)ap;
                    d0 = v.x; d1 = v.y; d2 = v.z; d3 = v.w;
                } else {
                    const uint32_t e0 = (k + 0 < K) ? ldg_u16(ap + 0) : 0u;
                    const uint32_t o0 = (k + 1 < K) ? ldg_u16(ap + 1) : 0u;
                    const uint32_t e1 = (k + 2 < K) ? ldg_u16(ap + 2) : 0u;
                    const uint32_t o1 = (k + 3 < K) ? ldg_u16(ap + 3) : 0u;
                    const uint32_t e2 = (k + 4 < K) ? ldg_u16(ap + 4) : 0u;
                    const uint32_t o2 = (k + 5 < K) ? ldg_u16(ap + 5) : 0u;
                    const uint32_t e3 = (k + 6 < K) ? ldg_u16(ap + 6) : 0u;
                    const uint32_t o3 = (k + 7 < K) ? ldg_u16(ap + 7) : 0u;
                    d0 = e0 | (o0 << 16);
                    d1 = e1 | (o1 << 16);
                    d2 = e2 | (o2 << 16);
                    d3 = e3 | (o3 << 16);
                }
            }
            *(r2d_u32x4*)(&sA[r][c8 * 4]) = r2d_u32x4{ d0, d1, d2, d3 };
        }
        __syncthreads();

        if (live) {
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const int k = k0 + s * (KL * 8) + kl * 8;
                uint32_t bw[4] = { 0u, 0u, 0u, 0u };
                if (k < K) {
                    const uint16_t* __restrict__ bp = b_row + k;
                    if (k + 8 <= K && ALIGNED16) {
                        const r2d_u32x4 v =
                            *(const __attribute__((address_space(1))) r2d_u32x4*)bp;
                        bw[0] = v.x; bw[1] = v.y; bw[2] = v.z; bw[3] = v.w;
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t lo = (k + 2 * i < K) ? ldg_u16(bp + 2 * i) : 0u;
                            const uint32_t hi = (k + 2 * i + 1 < K) ? ldg_u16(bp + 2 * i + 1) : 0u;
                            bw[i] = lo | (hi << 16);
                        }
                    }
                }
                const int a_off = s * (KL * 4) + kl * 4;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const r2d_u32x4 aw = *(const r2d_u32x4*)(&sA[m][a_off]);
                    float v = acc[m];
                    v = v + bf16w_lo(aw.x) * bf16w_lo(bw[0]);
                    v = v + bf16w_hi(aw.x) * bf16w_hi(bw[0]);
                    v = v + bf16w_lo(aw.y) * bf16w_lo(bw[1]);
                    v = v + bf16w_hi(aw.y) * bf16w_hi(bw[1]);
                    v = v + bf16w_lo(aw.z) * bf16w_lo(bw[2]);
                    v = v + bf16w_hi(aw.z) * bf16w_hi(bw[2]);
                    v = v + bf16w_lo(aw.w) * bf16w_lo(bw[3]);
                    v = v + bf16w_hi(aw.w) * bf16w_hi(bw[3]);
                    acc[m] = v;
                }
            }
        }
        __syncthreads();
    }

    /* The eight partials of one output are summed in a lane tree (the split the header names), by
     * every lane of the group: `live` is a property of the weight row, which the eight lanes of a
     * group share, so the exchange never reads a lane that left. A dead row's accumulator is a sum
     * of signed zeros, so the +0 libref writes is written instead of its sign. */
    if (live) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int i = (int)r0 + m;
            const float tot = r2d_xor_sum<KL>(acc[m]);
            if (kl == 0 && i < (int)re)
                Y[(size_t)i * y_ld + n] = f32_to_bf16(s_tok[m] >= 0 ? tot : 0.0f);
        }
    }
}

}  /* namespace */

/* 5-operand moe_gemm schema: [a, w (WTAB), sorted_tok, expert_offset, y]. */
extern "C" int r2d_rad_moe_gemm_bf16(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "bf16") != 0) return R2D_NO(RAD_E_DTYPE);

    const RadTensor* A = r2d_opt(a, 0);
    const RadTensor* W = r2d_opt(a, 1);
    const RadTensor* S = r2d_opt(a, 2);
    const RadTensor* O = r2d_opt(a, 3);
    const RadTensor* Y = r2d_opt(a, 4);
    if (!A || !W || !S || !O || !Y) return R2D_NO(RAD_E_INVAL);
    if (!r2d_p(A) || !r2d_p(W) || !r2d_p(S) || !r2d_p(O) || !r2d_wp(Y)) return R2D_NO(RAD_E_INVAL);
    if (!r2d_is_bf16(A) || !r2d_is_bf16(Y)) return R2D_NO(RAD_E_DTYPE);
    if (S->dtype != RAD_I32 || O->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);

    const long long N = r2d_geti_or(a, "N", 0);
    const long long K = r2d_geti_or(a, "K", 0);
    const long long n_expert = r2d_geti_or(a, "n_expert", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 1);
    if (N < 1 || K < 1 || n_expert < 1 || top_k < 1) return R2D_NO(RAD_E_SHAPE);
    if (N > 0x7fffffffLL || K > 0x7fffffffLL || n_expert > 0x7fffffffLL)
        return R2D_NO(RAD_E_SHAPE);

    /* The output declares the row count: one row per (token, slot), in the scatter's order. */
    long long yrows = 0;
    const long long y_ld = r2d_rows_pitch(Y, N, &yrows);
    if (y_ld < N || yrows < 1) return R2D_NO(RAD_E_STRIDE);
    const long long T = yrows;
    if (T > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(S) < T || r2d_numel(O) < n_expert + 1) return R2D_NO(RAD_E_SHAPE);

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

    /* One table, one geometry: an unquantised plane needs no parity class, no `parts` and no
     * layout hook, so an expert is the checkpoint's own [N, K] row-major as it is stored. */
    if (W->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (W->rank != 3) return R2D_NO(RAD_E_SHAPE);
    if (W->shape[0] < n_expert || W->shape[1] < N || W->shape[2] < K) return R2D_NO(RAD_E_SHAPE);
    if (W->stride[2] != 1 || W->stride[1] < K) return R2D_NO(RAD_E_STRIDE);
    const void* const* tab = (const void* const*)r2d_p(W);
    const size_t w_s0 = (size_t)(W->stride[0] * 2);     /* bf16 entries; zero is a pointer array */
    const long long w_ld = W->stride[1];

    /* Every load of a full unit is sixteen bytes, so a row base has to be aligned: the planes of a
     * stacked or pointer table are the allocator's movement units and are, and a pitch that is not
     * a multiple of eight elements or a misaligned activation falls back to the scalar path. */
    const bool aligned16 = r2d_aligned(r2d_p(A), 16) && ((a_ld % 8) == 0) && ((w_ld % 8) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t*  Ap = (const uint16_t*)r2d_p(A);
    const int32_t*   Sp = (const int32_t*)r2d_p(S);
    const int32_t*   Op = (const int32_t*)r2d_p(O);
    uint16_t*        Yp = (uint16_t*)r2d_wp(Y);
    const uint32_t   Tt = (uint32_t)T, ne = (uint32_t)n_expert;
    const int        tl = (int)AR;
    const int        asrt = a_sorted;

#define R2D_MOE_ARGS                                                                             \
    Ap, tab, w_s0, Sp, Op, Yp, Tt, (int)N, (int)K, ne, (uint32_t)top_k, asrt, tl, (int)a_ld,      \
        (int)w_ld, (int)y_ld

    /* The narrow arm is a decode step's: at most sixteen tokens' worth of slots, and no expert's
     * run longer than one segment of sixteen rows, so each plane it reads is read once. Above
     * either, the 64-row tile takes the call -- and with it the bit-exact accumulation, since the
     * wide arm has no split to sum. The 16 is the plain GEMM's decode height (r2d_gemm_bf16.hip),
     * so a caller sees the same bands in both GEMMs. */
    const bool use_decode = (T <= 16 * top_k) && (T <= 16 * n_expert);

    if (use_decode) {
        /* 8 lanes a weight row, 4 rows a wave, 8 waves a block: 32 weight rows a block, and every
         * row of the run rides along in LDS. */
        constexpr int kDecThreads = 256;
        constexpr int kDecKL      = 8;
        constexpr int kDecRowsBlk = (kDecThreads / kWave) * (kWave / kDecKL);
        const unsigned ny = (unsigned)((N + kDecRowsBlk - 1) / kDecRowsBlk);
        if (ny > 65535u) return R2D_NO(RAD_E_SHAPE);
#define R2D_MOE_DEC(MTV)                                                                         \
        do {                                                                                     \
            const dim3 grid((unsigned)((T + (MTV) - 1) / (MTV) + n_expert + 1), ny);             \
            const dim3 block((unsigned)kDecThreads);                                             \
            if (aligned16)                                                                       \
                moe_decode_kernel<MTV, kDecKL, kDecThreads, true>                                \
                    <<<grid, block, 0, st>>>(R2D_MOE_ARGS);                                      \
            else                                                                                 \
                moe_decode_kernel<MTV, kDecKL, kDecThreads, false>                               \
                    <<<grid, block, 0, st>>>(R2D_MOE_ARGS);                                      \
        } while (0)
        if (T <= 1)       R2D_MOE_DEC(1);
        else if (T <= 2)  R2D_MOE_DEC(2);
        else if (T <= 4)  R2D_MOE_DEC(4);
        else if (T <= 8)  R2D_MOE_DEC(8);
        else              R2D_MOE_DEC(16);
#undef R2D_MOE_DEC
    } else {
        const unsigned ny = (unsigned)((N + r2d::kTileTN - 1) / r2d::kTileTN);
        if (ny > 65535u) return R2D_NO(RAD_E_SHAPE);
        const dim3 grid((unsigned)((T + r2d::kTileTM - 1) / r2d::kTileTM + n_expert + 1), ny);
        const dim3 block((unsigned)r2d::kTileThreads);
        if (aligned16) moe_tile64_kernel<true><<<grid, block, 0, st>>>(R2D_MOE_ARGS);
        else           moe_tile64_kernel<false><<<grid, block, 0, st>>>(R2D_MOE_ARGS);
    }
#undef R2D_MOE_ARGS

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
