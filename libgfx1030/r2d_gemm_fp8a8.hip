/* r2d_gemm_fp8a8.hip - the block-scaled FP8 GEMMs (gemm_fp8a8_nt_m16, gemm_fp8a8_tiled and
 * the bias narrow row), gfx1151.
 *
 * C[M,N] = A[M,K] @ W[N,K]^T with both operands E4M3: A carries an f32 scale per (row, 128 K),
 * W a bf16 scale per 128x128 tile, read as the checkpoint ships them. gfx1151 has no fp8 matrix
 * instruction, so both operands are dequantised to bf16 in registers (r2d_wmma.h's deq16_e4m3,
 * exact: every e4m3 value is a bf16) and multiplied on the bf16 WMMA, one 128-wide scale group
 * at a time, each group's product folded into the f32 accumulator with the product of the two
 * scales. The kernel design -- a wave a column, the weight fragment issued ahead of the
 * activation fragments, split-K folded through LDS in split order -- is the strix-halo-vllm
 * libr2d's production FP8 kernel, reworked for this family's two-sided scales: on that kernel
 * the activation is bf16 and only the weight carries a scale, here both do, and the activation
 * scale changes per row tile, so the fold is per tile rather than per column.
 *
 * Split-K is in-block (SK waves a column tile fold through LDS), so the caller's scratch the
 * narrow row declares is not used and its size query answers 0. libr4d splits over the caller's
 * scratch instead; the summation order is fixed either way, and a run repeats exactly.
 */
#include "r2d_chain.h"
#include "r2d.h"
#include "r2d_common.h"
#include "r2d_launch.h"   // R2D_DYN_LDS: tests/r2d_emu runs this unit on the host
#include "r2d_fp8_args.h"
#include "r2d_fp8_wmma.h"   // r2d_fp8::e4m3_pk: the exact e4m3 decoder
#include "r2d_wmma.h"
#include "r2d_gdn_wmma.h"   // fragP / accRow for the LDS-tiled prefill kernel
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdlib>

typedef int int4v __attribute__((ext_vector_type(4)));
using r2d::deq16_e4m3;

/* 2^120: what r2d_wmma.h's deq16_e4m3 leaves out of every value it produces (its exponent is
 * unbiassed), folded into the weight scale below. Exact as a float. Only the weight takes that
 * path: with both operands on it the products would be 2^-240 down and underflow the f32
 * accumulator, so the activation is dequantised exactly instead. */
#define R2D_FP8_FIX 1.329227995784916e36f

/* Sixteen e4m3 bytes to the exact bf16 fragment, through r2d_fp8_wmma.h's decoder (the same
 * values the reference reads). Slower than the exponent trick above; the activation fragment
 * is the one that cannot take it. */
__device__ __forceinline__ v16bf deq16_exact(const uint32_t* __restrict__ w4) {
    union { uint32_t u[8]; v16bf f; } q;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const v2f p0 = r2d_fp8::e4m3_pk<false>(w4[d]);
        const v2f p1 = r2d_fp8::e4m3_pk<true>(w4[d]);
        q.u[d * 2]     = r2d::pk_bf16(p0.x, p0.y);
        q.u[d * 2 + 1] = r2d::pk_bf16(p1.x, p1.y);
    }
    return q.f;
}

#define WAVE 32
#define R2D_GEMM_FP8_MAX_M 64

/* One wave owns NT output columns and up to MT 16-row tiles; a lane's eight accumulator
 * slots are eight rows of that column (r2d_wmma.h's D mapping). A block is BW waves, SK of
 * them splitting K for each column group (see fp8_launch for BW). NT > 1 amortises the
 * activation dequant (deq16_exact, ~180 ops against the
 * weight fragment's ~10) and its loads over NT weight fragments; per-output accumulation
 * order is unchanged, so the bytes are the NT == 1 kernel's. */
template <int MT, int TEMPORAL, int NT = 1, int BW = 16>
__global__ __launch_bounds__(BW * 32) void r2d_gemm_fp8a8_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        const uint16_t* __restrict__ Bias, __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld, int c_ld, int SK,
        const uint16_t* __restrict__ Adq) {
    R2D_DYN_LDS(float, red);                     // [BW waves][32 lanes][8], one tile folded at a time
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int wpb = BW / SK;                           // wave column groups a block
    const int ctile = wave / SK, ks = wave % SK;
    const int slot = lane & 15;
    const int tile0 = (blockIdx.x * wpb + ctile) * NT;
    int n_j[NT], ns_j[NT];
    bool nlive_j[NT];
    const uint16_t* Sp_j[NT];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        n_j[j] = (tile0 + j) * 16 + slot;
        nlive_j[j] = n_j[j] < N;
        ns_j[j] = nlive_j[j] ? n_j[j] : 0;
        Sp_j[j] = Ws + (size_t)(ns_j[j] / 128) * sw_ld;
    }
    const int Kb = K / SK, kbase = ks * Kb;
    const int ngroups = Kb / 128;
    /* The weight is in r2d_fp8_frag.h's fragment order, not row-major: (16 row, 64 k) tiles of
     * 32 lanes x 32 bytes, so this column's bytes for a k step are two 8-byte chunks, this
     * lane's and its cross-half partner's, inside one tile. w_ld is unused: the stored plane is
     * exactly N*K bytes and its geometry is K itself. */
    (void)w_ld;
#pragma unroll
    for (int j = 0; j < NT; ++j) Sp_j[j] += kbase / 128;
    const uint8_t* Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld + kbase;
    }

    v8f acc[MT][NT];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[t][j] = (v8f)0.f;

    for (int g = 0; g < ngroups; ++g) {
        const int k0 = g * 128;
        /* The weight scale is one scalar a column (all eight accumulator slots share it); a dead
         * column folds by zero instead of branching the wave. */
        float wsc_j[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j)
            wsc_j[j] = nlive_j[j] ? __uint_as_float((uint32_t)Sp_j[j][g] << 16) : 0.f;
        v8f tmp[MT][NT];
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int j = 0; j < NT; ++j) tmp[t][j] = (v8f)0.f;
        /* Fully unrolled, the eight steps' activation loads are hoisted ahead of the first WMMA:
         * eight MT-tile fragment sets, which spills from MT 2 on (MT 4: 203 VGPRs to scratch). */
        constexpr int KU = MT == 1 ? 8 : 2;
#pragma unroll KU
        for (int u = 0; u < 8; ++u) {
            const int kabs = kbase + k0 + u * 16;
            v16bf af[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (Adq) {
                    /* The launch's activation plane: deq16_exact's outputs, read back in
                     * fragment order (two uint4 = the fragment's eight dwords). */
                    const uint16_t* src = Adq + (size_t)mrow[t] * K + kbase + k0 + u * 16;
                    uint32_t* dst = (uint32_t*)&af[t];
                    *(uint4*)dst = *(const uint4*)src;
                    *(uint4*)(dst + 4) = *(const uint4*)(src + 8);
                } else {
                    const int4v av = *(const int4v*)(Ap[t] + k0 + u * 16);
                    af[t] = deq16_exact((const uint32_t*)&av);
                }
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                const uint8_t* ch = W + ((size_t)(ns_j[j] >> 4) * (K >> 6) + (kabs >> 6)) * 1024
                                        + slot * 32 + ((kabs >> 4) & 3) * 8;
                uint32_t wd[4];
                *(uint2*)&wd[0] = *(const uint2*)ch;
                *(uint2*)&wd[2] = *(const uint2*)(ch + 16 * 32);
                const v16bf bf = deq16_e4m3(wd);
#pragma unroll
                for (int t = 0; t < MT; ++t) tmp[t][j] = r2d::mma(af[t], bf, tmp[t][j]);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                /* Accumulator slot e is output row 2e + (lane >> 4) of the tile, not this lane's
                 * fragment row: each slot folds with its own row's activation scale. (libr4d's
                 * transposed formulation makes the slots share one; this one pays eight loads.) */
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int mr = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                    mr = mr < M ? mr : M - 1;
                    const float sc = Ascale[(size_t)mr * sa_ld + kbase / 128 + g] * wsc_j[j] * R2D_FP8_FIX;
                    acc[t][j][e] = fmaf(tmp[t][j][e], sc, acc[t][j][e]);
                }
            }
    }

    if (SK > 1) {
        /* Fold the splits in split order, one (row tile, column) at a time to keep the
         * buffer at 16 waves x 32 lanes x 8 floats. */
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                float* mine = red + ((size_t)wave * WAVE + lane) * 8;
#pragma unroll
                for (int e = 0; e < 8; ++e) mine[e] = acc[t][j][e];
                __syncthreads();
                if (ks == 0) {
                    for (int s2 = 1; s2 < SK; ++s2) {
                        const float* o = red + ((size_t)(wave + s2) * WAVE + lane) * 8;
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[t][j][e] += o[e];
                    }
                }
                __syncthreads();
            }
    }

    if (ks != 0) return;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        if (!nlive_j[j]) continue;
        const int n = n_j[j];
        const float bv = Bias ? (float)*(const __hip_bfloat16*)(Bias + n) : 0.f;
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)(acc[t][j][e] + bv);
            }
    }
}

/* SK law: libr4d's narrow_ksplit (r4d_gemm_fp8a8.hip), because two byte-level contracts read
 * it -- a row slice issued with split_n must accumulate as the whole GEMM does, and the gated
 * row must refuse exactly the grids this law would split. Split only when K >= 512 and the
 * unsplit grid (gx blocks of mw waves over the weight rows) is under 128 waves; the count
 * follows libr4d's slice-width rounding, then caps to this kernel's legal splits (SK | 16 and
 * SK | ngroups, whole 128-groups a split). */
static int fp8_sk(int M, int K, int N) {
    if (K < 512) return 1;
    int mw = 4;
    if (M > 16 && (N % 128) == 0) mw = 8;
    if (M > 32 && N >= 2048 && (N % 256) == 0) mw = 16;
    const int waves0 = ((N + mw * 16 - 1) / (mw * 16)) * mw;
    if (waves0 >= 128) return 1;
    const int want = (128 + waves0 - 1) / waves0;
    int ckw = ((K / want) + 127) / 128 * 128;
    if (ckw < 128) ckw = 128;
    int k2 = (K + ckw - 1) / ckw;
    if (k2 > 64 && (long long)N * M < 8192) k2 = 64;
    if (k2 < 2) return 1;
    const int fk = (K % 256 == 0) ? 256 : 128;
    const int ck = ((K + k2 - 1) / k2 + fk - 1) / fk * fk;
    k2 = (K + ck - 1) / ck;
    if (k2 < 2) return 1;
    const int ngroups = K / 128;
    for (int s : { 16, 8, 4, 2 })
        if (s <= k2 && (ngroups % s) == 0) return s;
    return 1;
}

/* The activation plane: deq16_exact over the whole [M, K) activation, once per launch.
 * In the GEMM kernel every wave re-dequantises the same codes for its column (over a
 * thousand wave-columns at wide N); the plane pays it once. Values are deq16_exact's
 * own, so products through the plane are bit-identical. */
__global__ __launch_bounds__(256) void fp8a8_adq_kernel(const uint8_t* __restrict__ A,
                                                        uint16_t* __restrict__ Adq,
                                                        int M, int K, int a_ld) {
    const int idx = blockIdx.x * (int)blockDim.x + threadIdx.x;
    if (idx >= M * (K / 16)) return;
    const int r = idx / (K / 16), c = (idx % (K / 16)) * 16;
    const int4v av = *(const int4v*)(A + (size_t)r * a_ld + c);
    const v16bf f = deq16_exact((const uint32_t*)&av);
    uint4* dst = (uint4*)(Adq + (size_t)r * K + c);
    const uint4* src = (const uint4*)&f;
    dst[0] = src[0];
    dst[1] = src[1];
}

/* ---- the prefill tile (gemm_fp8a8_tiled past one 64-row band) ------------------------------
 *
 * The narrow kernel above at M = 2048 re-reads the activation once per 16-column tile and keeps
 * no operand on chip; this is r2d_gemm_bf16_nt_tiled's block shape over the same arithmetic.
 * Eight waves stage a BM x 64 activation tile and a BN x 64 weight tile through LDS as bf16 --
 * every operand decoded once per block, not once per wave-column -- and each wave computes a
 * (BM/2) x (BN/4) patch, the next K tile loading into registers while the current one is
 * multiplied.
 *
 * Contract: byte-identical to the narrow kernel. Every product sees the same bf16 values
 * (deq16_exact's for the activation, from the plane or decoded while staging; deq16_e4m3's for
 * the weight, decoded per dword exactly as there), each 128-group runs its eight 16-K WMMA
 * steps from zero in K order into `tmp`, and folds into `acc` with fmaf(tmp, (as * ws) * FIX)
 * in group order; the store adds the same +0.f. Only where operands sit changes.
 *
 * The weight is staged from r2d_fp8_frag.h's order: a (16 row, 64 k) tile is 1 KiB with byte
 * h*512 + row*32 + t*8 + j holding k = t*16 + h*8 + j, so a 16-byte chunk is two 8-wide k runs
 * of one row. The tiled row constrains N % 128 == 0, so a block's columns share one weight
 * scale per group (n0 is a multiple of BN, which divides 128). */
#define FT_BK 64
#define FT_PITCH (FT_BK + 8)    // r2d_gemm_bf16_nt_tiled's pitch: conflict-free fragment reads

/* The kernel's body. OWN: it declares its LDS itself (the plain kernel); otherwise it takes the
 * caller's (the two-body kernel, one set for both bodies), as r2d_gemm_mxfp4a8_tiled.hip splits
 * it, where a body taking its LDS by pointer measured slower on full blocks. PART: a block the M
 * edge cuts, which skips the WMMAs (and folds) of its padding fragments past M; their rows are
 * dropped at the store anyway. */
template <int TM, int TN, bool APLANE, bool PART, bool OWN>
__device__ __forceinline__ void fp8_tiled_block(
        const uint8_t* __restrict__ A, const uint16_t* __restrict__ Adq,
        const float* __restrict__ Ascale, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ Ws, __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int sw_ld, int c_ld, int m0, int n0,
        unsigned short* __restrict__ sA_in, unsigned short* __restrict__ sW_in,
        float* __restrict__ sS_in) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    __shared__ __attribute__((aligned(16))) unsigned short sA_own[OWN ? BM * FT_PITCH : 8];
    __shared__ __attribute__((aligned(16))) unsigned short sW_own[OWN ? BN * FT_PITCH : 8];
    __shared__ float sS_own[OWN ? BM : 1];              // the current group's activation scales
    unsigned short* __restrict__ sA = OWN ? sA_own : sA_in;
    unsigned short* __restrict__ sW = OWN ? sW_own : sW_in;
    float* __restrict__ sS = OWN ? sS_own : sS_in;
    /* Activation chunks a thread stages per K tile: 16 bytes of the bf16 plane (8 values), or 16
     * e4m3 codes (16 values, two LDS stores) when there is no plane. */
    constexpr int ACH = APLANE ? 8 : 16;
    constexpr int AL = BM * (FT_BK / ACH) / 256;
    constexpr int WL = BN * FT_BK / 16 / 256;           // 16-byte weight chunks a thread
    static_assert(AL >= 1 && WL >= 1, "a tile is whole chunks for every thread");

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / 4, wn = wave % 4;
    /* PART: this wave's M fragments holding a row below M, 0..TM and wave-uniform. */
    const int live = PART ? __builtin_amdgcn_readfirstlane(
                                min(TM, max(0, (M + 15) / 16 - (m0 / 16 + wm * TM))))
                          : TM;

    const uint8_t* asrc[AL];
    const uint16_t* psrc[AL];
    unsigned short* adst[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        constexpr int CPR = FT_BK / ACH;
        const int c = tid + 256 * i, r = c / CPR, e = (c % CPR) * ACH;
        const int gr = m0 + r < M ? m0 + r : M - 1;
        asrc[i] = A + (size_t)gr * a_ld + e;
        psrc[i] = Adq + (size_t)gr * K + e;
        adst[i] = sA + r * FT_PITCH + e;
    }
    const uint8_t* wsrc[WL];
    unsigned short* wdst[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c = tid + 256 * i, t = c >> 6, o = (c & 63) * 16;
        const int h = o >> 9, row = (o >> 5) & 15, f = (o & 31) >> 3;
        wsrc[i] = W + (size_t)((n0 >> 4) + t) * (size_t)(K >> 6) * 1024 + o;
        wdst[i] = sW + (t * 16 + row) * FT_PITCH + f * 16 + h * 8;
    }
    const int srow = tid < BM ? (m0 + tid < M ? m0 + tid : M - 1) : 0;
    const float* sp = Ascale + (size_t)srow * sa_ld;
    const uint16_t* wsp = Ws + (size_t)(n0 >> 7) * sw_ld;

    const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * FT_PITCH;
    const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * FT_PITCH;

    v8f acc[TM][TN], tmp[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) { acc[i][j] = (v8f)0.f; tmp[i][j] = (v8f)0.f; }

    r2d_u32x4 ra[AL], rw[WL];
    float rs = 0.f;
    auto fetch = [&](int kt) {
        const int k = kt * FT_BK;
#pragma unroll
        for (int i = 0; i < AL; ++i)
            ra[i] = APLANE ? *(const r2d_u32x4*)(psrc[i] + k) : *(const r2d_u32x4*)(asrc[i] + k);
#pragma unroll
        for (int i = 0; i < WL; ++i) rw[i] = *(const r2d_u32x4*)(wsrc[i] + (size_t)(kt) * 1024);
        if (!(kt & 1) && tid < BM) rs = sp[kt >> 1];
    };
    fetch(0);

    const int nk = K / FT_BK;
    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();                                // the previous tile's fragments are read
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            if constexpr (APLANE) {
                *(r2d_u32x4*)adst[i] = ra[i];
            } else {
                const v16bf f = deq16_exact((const uint32_t*)&ra[i]);
                const r2d_u32x4* q = (const r2d_u32x4*)&f;
                *(r2d_u32x4*)adst[i] = q[0];
                *(r2d_u32x4*)(adst[i] + 8) = q[1];
            }
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            const v16bf f = r2d::deq16_e4m3((const uint32_t*)&rw[i]);
            const r2d_u32x4* q = (const r2d_u32x4*)&f;
            *(r2d_u32x4*)wdst[i] = q[0];                // k run t*16 + h*8 .. +8
            *(r2d_u32x4*)(wdst[i] + 16) = q[1];         // the same half of fragment t + 1
        }
        if (!(kt & 1) && tid < BM) sS[tid] = rs;
        __syncthreads();
        if (kt + 1 < nk) fetch(kt + 1);
#pragma unroll
        for (int s = 0; s < FT_BK / 16; ++s) {
            v16bf af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * FT_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j) bf[j] = fragP(fw + j * 16 * FT_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live) break;           // wave-uniform: padding fragments past M
#pragma unroll
                /* At 4 x 2, one placement of af[i] shared across j stays live and the tile spills
                 * (2 VGPRs, 17 with the A plane); a fresh placement per call spills none, at
                 * about 11% of the GEMM's time. The 2 x 1 tile is far from the limit: shared. */
                for (int j = 0; j < TN; ++j)
                    tmp[i][j] = r2d_wmma_bf16<(TM * TN >= 8)>(af[i], bf[j], tmp[i][j]);
            }
        }
        if (kt & 1) {
            /* The 128-group closed: fold it with the narrow kernel's scale product. */
            const float wsc = __uint_as_float((uint32_t)wsp[kt >> 1] << 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live) break;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float sc = sS[(wm * TM + i) * 16 + accRow(lane, e)] * wsc * R2D_FP8_FIX;
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc[i][j][e] = fmaf(tmp[i][j][e], sc, acc[i][j][e]);
                        tmp[i][j][e] = 0.f;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + accRow(lane, e);
                if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)(acc[i][j][e] + 0.f);
            }
        }
}

/* r2d_gemm_bf16_nt_tiled's block order: groups of 8 activation bands, M fastest, so the bands
 * of one column group run together and share its weight tile through the cache. */
__device__ __forceinline__ void fp8_tiled_origin(int BM, int BN, int* m0, int* n0) {
    constexpr unsigned kGroupM = 16;
    const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned first = lin / per * kGroupM, rr = lin % per;
    const unsigned gm = min(gridDim.y - first, kGroupM);
    *m0 = (int)(first + rr % gm) * BM;
    *n0 = (int)(rr / gm) * BN;
}

/* The plain kernel: every block the unguarded body, over the body's own LDS. */
template <int TM, int TN, bool APLANE>
__global__ __launch_bounds__(256) void r2d_gemm_fp8a8_tiled_kernel(
        const uint8_t* __restrict__ A, const uint16_t* __restrict__ Adq,
        const float* __restrict__ Ascale, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ Ws, __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int sw_ld, int c_ld) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    int m0, n0;
    fp8_tiled_origin(BM, BN, &m0, &n0);
    fp8_tiled_block<TM, TN, APLANE, false, true>(A, Adq, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld,
                                                 sw_ld, c_ld, m0, n0, nullptr, nullptr, nullptr);
}

/* The two-body kernel, for a thin last row of blocks: a block of that row takes the guarded body,
 * every other block the unguarded one, uniform over the block, over one set of LDS arrays. A
 * guard in the plain kernel would slow every full block. */
template <int TM, int TN, bool APLANE>
__global__ __launch_bounds__(256) void r2d_gemm_fp8a8_tiled_part_kernel(
        const uint8_t* __restrict__ A, const uint16_t* __restrict__ Adq,
        const float* __restrict__ Ascale, const uint8_t* __restrict__ W,
        const uint16_t* __restrict__ Ws, __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int sw_ld, int c_ld) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    __shared__ __attribute__((aligned(16))) unsigned short sA[BM * FT_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[BN * FT_PITCH];
    __shared__ float sS[BM];
    int m0, n0;
    fp8_tiled_origin(BM, BN, &m0, &n0);
    if (m0 + BM > M)
        fp8_tiled_block<TM, TN, APLANE, true, false>(A, Adq, Ascale, W, Ws, C, M, K, N, a_ld,
                                                     sa_ld, sw_ld, c_ld, m0, n0, sA, sW, sS);
    else
        fp8_tiled_block<TM, TN, APLANE, false, false>(A, Adq, Ascale, W, Ws, C, M, K, N, a_ld,
                                                      sa_ld, sw_ld, c_ld, m0, n0, sA, sW, sS);
}

/* Tile choice, r2d_gemm_bf16_nt_tiled's rule: the 128 x 128 tile once its grid reaches 32
 * blocks, the 64 x 64 tile below. A partial last band of rows (M % BM) would otherwise run every
 * WMMA of its padding fragments: at M 129 the second band is 127 rows of padding, and the GEMM
 * is matrix-bound there, so it cost as much as a full band. */
static int fp8_tiled_launch(const uint8_t* A, const uint16_t* Adq, const float* As,
                            const uint8_t* W, const uint16_t* Ws, __hip_bfloat16* C, int M,
                            int K, int N, int a_ld, int sa_ld, int sw_ld, int c_ld,
                            hipStream_t stream) {
    const long long g128 = (long long)(N / 128) * ((M + 127) / 128);
    const bool big = g128 >= 32;
    const int bm = big ? 128 : 64, bn = big ? 128 : 64;
    const dim3 grid((unsigned)(N / bn), (unsigned)((M + bm - 1) / bm));
    /* A row of blocks the M edge cuts takes the two-body kernel. Measured on gfx1151 at 34816 x
     * 5120: M 129 2219 -> 1527 us, 258 3263 -> 2519, 65 1189 -> 1007; whole bands unchanged. */
    const bool part = M % bm != 0;
#define FT_LAUNCH(TM, TN, P) do { if (part) \
        hipLaunchKernelGGL((r2d_gemm_fp8a8_tiled_part_kernel<TM, TN, P>), grid, \
        dim3(256), 0, stream, A, Adq, As, W, Ws, C, M, K, N, a_ld, sa_ld, sw_ld, c_ld); else \
        hipLaunchKernelGGL((r2d_gemm_fp8a8_tiled_kernel<TM, TN, P>), grid, \
        dim3(256), 0, stream, A, Adq, As, W, Ws, C, M, K, N, a_ld, sa_ld, sw_ld, c_ld); } while (0)
    if (big) { if (Adq) FT_LAUNCH(4, 2, true); else FT_LAUNCH(4, 2, false); }
    else     { if (Adq) FT_LAUNCH(2, 1, true); else FT_LAUNCH(2, 1, false); }
#undef FT_LAUNCH
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

template <int MT, int TEMPORAL, int NT = 1, int BW = 16>
static int fp8_launch_bw(const uint8_t* A, const float* As, const uint8_t* W, const uint16_t* Ws,
                      const uint16_t* Bias, __hip_bfloat16* C, int M, int K, int N,
                      int a_ld, int sa_ld, int w_ld, int sw_ld, int c_ld, int SK,
                      hipStream_t stream, const uint16_t* Adq = nullptr) {
    if (SK < 1 || (16 % SK) != 0) SK = 1;
    const int wpb = BW / SK;
    const int mtiles = (M + MT * 16 - 1) / (MT * 16);
    const int nblocks = (N / 16 + wpb * NT - 1) / (wpb * NT);
    const size_t smem = SK > 1 ? (size_t)BW * WAVE * 8 * sizeof(float) : 0;
    hipLaunchKernelGGL((r2d_gemm_fp8a8_kernel<MT, TEMPORAL, NT, BW>), dim3(nblocks, mtiles), dim3(BW * 32),
                       smem, stream, A, As, W, Ws, Bias, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld,
                       c_ld, SK, Adq);
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

/* The block's wave count. Sixteen waves a block leave a small weight a handful of blocks (four at
 * N 2048, K 4096, SK 1: 64 waves on 40 CUs), so at one row tile (MT 1) the block narrows until
 * the grid has kFp8MinBlocks of them; the split, hence every output's accumulation order, does not
 * change. Measured on gfx1151 at M 1: 2048 x 4096 60.3 -> 55.3 us, 1024 x 5120 41.7 -> 38.3,
 * 1024 x 2048 22.0 -> 20.0, 2048 x 512 14.7 -> 12.9; shapes already at 16 blocks keep 16 waves
 * (8192 x 2048 is 99 us at 16 waves, 113 at 8). Taller tiles keep 16: the narrower block spilled
 * more there and lost up to 25% (1024 x 5120 at M 64). */
enum { kFp8MinBlocks = 16 };
static int g_fp8_pin_mw = 0;
template <int MT, int TEMPORAL, int NT = 1>
static int fp8_launch(const uint8_t* A, const float* As, const uint8_t* W, const uint16_t* Ws,
                      const uint16_t* Bias, __hip_bfloat16* C, int M, int K, int N,
                      int a_ld, int sa_ld, int w_ld, int sw_ld, int c_ld, int SK,
                      hipStream_t stream, const uint16_t* Adq = nullptr) {
    if (SK < 1 || (16 % SK) != 0) SK = 1;
    const long long mtiles = (M + MT * 16 - 1) / (MT * 16);
    int bw = 16;
    while (MT == 1 && bw > 4 && bw / 2 >= SK &&
           ((N / 16 + (bw / SK) * NT - 1) / ((bw / SK) * NT)) * mtiles < kFp8MinBlocks)
        bw /= 2;
    if ((g_fp8_pin_mw == 4 || g_fp8_pin_mw == 8 || g_fp8_pin_mw == 16) && g_fp8_pin_mw >= SK)
        bw = g_fp8_pin_mw;
#define FBW(V) return fp8_launch_bw<MT, TEMPORAL, NT, V>(A, As, W, Ws, Bias, C, M, K, N, a_ld, \
                                                          sa_ld, w_ld, sw_ld, c_ld, SK, stream, Adq)
    switch (bw) { case 4: FBW(4); case 8: FBW(8); default: FBW(16); }
#undef FBW
}

static int fp8_gemm(long a, long ascale, long wq, long ws, long bias, long c, int M, int K, int N,
                    int a_ld, int sa_ld, int w_ld, int sw_ld, int c_ld, int sk_want,
                    hipStream_t stream, long adq = 0) {
    if (M < 1 || K < 128 || (K % 128) || N < 16 || (N % 16)) return -1;
    auto A = (const uint8_t*)a; auto As = (const float*)ascale;
    auto W = (const uint8_t*)wq; auto Ws = (const uint16_t*)ws;
    auto B = (const uint16_t*)bias; auto C = (__hip_bfloat16*)c;
    if (c_ld <= 0) c_ld = N;
    if (a_ld <= 0) a_ld = K;
    if (sa_ld <= 0) sa_ld = K / 128;
    if (w_ld <= 0) w_ld = K;
    if (sw_ld <= 0) sw_ld = K / 128;
    const uint16_t* Adq = nullptr;
    if (adq) {
        Adq = (const uint16_t*)(uintptr_t)adq;
        const int total = M * (K / 16);
        hipLaunchKernelGGL((fp8a8_adq_kernel), dim3((total + 255) / 256), 256, 0, stream, 
            A, (uint16_t*)Adq, M, K, a_ld);
        if (hipGetLastError() != hipSuccess) return -1;
    }
    const int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    const int sk = sk_want > 0 ? sk_want
                               : fp8_sk(M, K, N);
    /* Two columns a wave where the accumulator count allows it (MT <= 2): the activation
     * dequant and its loads are paid once for two weight fragments. Past MT 2 the
     * MT*NT accumulators spill, so the tall bands keep one column. */
    switch (MT) {
      case 1: return fp8_launch<1, 1, 2>(A, As, W, Ws, B, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, sk, stream, Adq);
      case 2: return fp8_launch<2, 1, 2>(A, As, W, Ws, B, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, sk, stream, Adq);
      case 3: return fp8_launch<3, 1>(A, As, W, Ws, B, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, sk, stream, Adq);
      default: return fp8_launch<4, 1>(A, As, W, Ws, B, C, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, sk, stream, Adq);
    }
}

/* The LDS-tiled kernel over [M, N) with an optional activation plane `adq` (decoded here), the
 * output at pitch c_ld. Byte-identical to the narrow kernel at SK 1 (the tiled kernel's contract),
 * so a caller may take it wherever the narrow kernel would run unsplit. */
static int fp8_tiled_body(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                          int a_ld, int sa_ld, int sw_ld, int c_ld, hipStream_t stream, long adq) {
    if (K < 128 || (K % 128) || (N % 128)) return -1;
    if (a_ld <= 0) a_ld = K;
    if (sa_ld <= 0) sa_ld = K / 128;
    if (sw_ld <= 0) sw_ld = K / 128;
    const uint16_t* Adq = nullptr;
    if (adq) {
        Adq = (const uint16_t*)(uintptr_t)adq;
        const long long total = (long long)M * (K / 16);
        hipLaunchKernelGGL((fp8a8_adq_kernel), dim3((unsigned)((total + 255) / 256)), 256, 0, stream,
            (const uint8_t*)a, (uint16_t*)Adq, M, K, a_ld);
        if (hipGetLastError() != hipSuccess) return -1;
    }
    return fp8_tiled_launch((const uint8_t*)a, Adq, (const float*)ascale, (const uint8_t*)wq,
                            (const uint16_t*)ws, (__hip_bfloat16*)c, M, K, N, a_ld, sa_ld, sw_ld,
                            c_ld, stream);
}

/* Past R2D_FP8_TILED_MIN_M rows the narrow rows run the tiled kernel: the narrow kernel gives a
 * wave one column and re-reads and re-decodes the weight for every MT*16 rows, so its time grows
 * with M (4.9 ms at M 64, N 34816, K 5120, against 0.9 ms at M 1), while the tile decodes each
 * weight fragment once for its 64 or 128 rows. Only where the split law gives SK 1 (the bytes
 * agree there) and the weight is the plain frag64 plane. Measured crossover: below 17 rows the
 * narrow kernel is faster (0.91 against 1.12 ms at N 34816), from 17 the tile (1.12 against 1.72). */
#define R2D_FP8_TILED_MIN_M 16
static int fp8_tiled_min_m(void) { return R2D_FP8_TILED_MIN_M; }
static bool fp8_takes_tiled(int M, int K, int N, int w_ld, int sk_want) {
    if (g_fp8_pin_mw != 0) return false;
    if (M <= fp8_tiled_min_m() || (N % 128) || (K % 128) || (w_ld > 0 && w_ld != K)) return false;
    return (sk_want > 0 ? sk_want : fp8_sk(M, K, N)) == 1;
}

/* The narrow row's launch with the split it must take (law_sk: a `split_n` slice folds as the
 * whole GEMM does); r2d_gemm_fp8a8_nt_m16 below is libr4d's raw signature over it. */
static int fp8_nt_m16(long a, long ascale, long wq, long ws, long c,
                      int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                      long scratch, long scratch_bytes, long stream, int sk_want) {
    if (M > R2D_GEMM_FP8_MAX_M) return -2;
    /* The scratch carries the activation plane when the caller sized it (the row's
     * scratch hook asks for exactly that); split-K itself is in-block. */
    const long adq = (scratch && scratch_bytes >= (long)M * K * 2) ? scratch : 0;
    if (fp8_takes_tiled(M, K, N, w_ld, sk_want))
        return fp8_tiled_body(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, sw_ld, N,
                              (hipStream_t)stream, adq);
    return fp8_gemm(a, ascale, wq, ws, 0, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, N, sk_want,
                    (hipStream_t)stream, adq);
}

int r2d_gemm_fp8a8_nt_m16(long a, long ascale, long wq, long ws, long c,
                           int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                           long scratch, long scratch_bytes, long stream) {
    return fp8_nt_m16(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, scratch,
                      scratch_bytes, stream, 0);
}

/* The split a call with `split_n` must take: the law run on the whole width, so a row slice
 * of a linear accumulates its rows in the whole GEMM's order and the bytes agree. */
static int law_sk(const RadArgs* a, long long M, long long K, long long N) {
    const long long law_n = r2d_geti_or(a, "split_n", N);
    if (law_n <= N) return 0;
    return fp8_sk((int)M, (int)K, (int)law_n);
}

long r2d_gemm_fp8a8_nt_m16_scratch(int M, int K, int N) {
    (void)M; (void)K; (void)N;
    return 0;
}

int r2d_gemm_fp8a8_nt_m16_max_m(void) { return R2D_GEMM_FP8_MAX_M; }

void r2d_gemm_fp8a8_pin_mw(int mw) { g_fp8_pin_mw = mw; }

/* The token-tile pin (halo.h): only instantiated counts are accepted, anything else
 * clears the override. The gated kernel's MT is its token-tile count, so the pin
 * selects it where it covers M; the ungated narrow kernel has no such parameter and
 * its bytes cannot depend on it. */
static int g_fp8_pin_nt = 0;
extern "C" void r2d_gemm_fp8a8_pin_nt(int nt) {
    g_fp8_pin_nt = (nt == 1 || nt == 2 || nt == 3 || nt == 4) ? nt : 0;
}

int r2d_gemm_fp8a8_bias_nt_m16(long a, long ascale, long wq, long ws, long bias, long c,
                                int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                                int c_ld, long stream) {
    if (M > R2D_GEMM_FP8_MAX_M) return -2;
    return fp8_gemm(a, ascale, wq, ws, bias, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, c_ld, 1,
                    (hipStream_t)stream);
}

/* The tiled row's launch with the op's scratch (the activation plane when it fits);
 * r2d_gemm_fp8a8_tiled below is libr4d's raw signature over it, with none. */
static int fp8_tiled(long a, long ascale, long wq, long ws, long c,
                     int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                     long stream, long scratch, long scratch_bytes) {
    /* The prefill band: the same wave-per-column kernel with four row tiles a wave and the
     * M-tile grid covering any M. Its tile differs from libr4d's (a 128x128 LDS tile); what the
     * row promises -- the math and the store -- is the narrow kernel's. */
    const long adq = (scratch && scratch_bytes >= (long)M * K * 2) ? scratch : 0;
    if ((M <= R2D_GEMM_FP8_MAX_M && !fp8_takes_tiled(M, K, N, w_ld, 1)) || (N % 128))
        return fp8_gemm(a, ascale, wq, ws, 0, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, N, 1,
                        (hipStream_t)stream, adq);
    /* Past one 64-row band, the LDS-tiled kernel: the same bytes (see its contract). */
    (void)w_ld;
    return fp8_tiled_body(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, sw_ld, N,
                          (hipStream_t)stream, adq);
}

int r2d_gemm_fp8a8_tiled(long a, long ascale, long wq, long ws, long c,
                          int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                          long stream) {
    return fp8_tiled(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, w_ld, sw_ld, stream, 0, 0);
}

int r2d_gemm_fp8a8_block(void) { return 128; }

/* ---- the int8 twins (gemm_i8a8_nt_m16, gemm_i8a8_tiled) --------------------------------------
 *
 * The same wave-per-column kernel at i8 codes: the activation plain row-major (quant_act_i8g's
 * output), the weight in the fp8 family's fragment order, the iu8 WMMA accumulating in int32
 * per 128-wide group. The
 * weight scale is tile-major ([N/16][K/128][16], r2d_fp8_layout.cpp's i8 hooks), so a lane's
 * scale is one bf16 at its column; the activation scale is per (row, group) and folds per
 * accumulator slot, exactly as in the fp8 kernel above.
 *
 * SB is the scale group along K: 128, or 256 for IQ8R (gemm_iq8r_nt_m16), where both scales are
 * per 256 of K ([N/16][K/256][16] and [M][K/256]) and the int32 sums run over two 128-K units
 * before their one fold, as libr4d's SB 256 tile folds once a 256-byte staged tile. */
typedef int v4i_ __attribute__((ext_vector_type(4)));
typedef int v8i_ __attribute__((ext_vector_type(8)));

/* The body of r2d_gemm_i8a8_kernel; its lanes return early, so the chained form (CH r4dchain:
 * gemm_i8a8_nt_m16 and gemm_iq8r_nt_m16 at `chain`) brackets the call instead (r2d_chain.h). */
template <int MT, int BW, int SB>
__device__ __forceinline__ void r2d_gemm_i8a8_body(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK) {
    R2D_DYN_LDS(float, red);
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int wpb = BW / SK;
    const int ctile = wave / SK, ks = wave % SK;
    const int slot = lane & 15;
    const int n = (blockIdx.x * wpb + ctile) * 16 + slot;
    const bool nlive = n < N;
    const int ns = nlive ? n : 0;

    constexpr int UG = SB / 128;                       // 128-K units a scale group
    const int Kb = K / SK, kbase = ks * Kb;
    const int ngroups = Kb / 128, nkb = K / SB;
    const float wsc0 = nlive ? 1.0f : 0.0f;

    const uint8_t* Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld + kbase;
    }

    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = (v8f)0.f;

    if constexpr (MT == 1) {
    /* At one row tile (decode) a group's loads -- its weight chunk, the activation's 128 codes and
     * the scales its fold reads -- are issued a group ahead, into the registers the group after it
     * frees. A wave walks K one group at a time, and at narrow N (1280-2560 columns, a few hundred
     * waves on the card) each group's DRAM round trip would otherwise sit between two groups'
     * WMMAs. Same products, same order. Wider tiles keep the in-place loads below: the ring's
     * registers would cost them occupancy. */
    struct Grp { uint4 lo2[4], hi2[4], av[8]; float wsc, asc[8]; };
    auto load = [&](Grp& q, int g) {
        const int k0 = g * 128, gabs = (kbase / 128 + g) / UG;
        q.wsc = wsc0 * __uint_as_float(
            (uint32_t)Ws[((size_t)(ns >> 4) * nkb + gabs) * 16 + slot] << 16);
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
            const int kabs = kbase + k0 + c2 * 64;
            const uint8_t* ch = W + ((size_t)(ns >> 4) * (K >> 6) + (kabs >> 6)) * 1024 + slot * 32;
            q.lo2[2 * c2] = *(const uint4*)ch;
            q.lo2[2 * c2 + 1] = *(const uint4*)(ch + 16);
            q.hi2[2 * c2] = *(const uint4*)(ch + 16 * 32);
            q.hi2[2 * c2 + 1] = *(const uint4*)(ch + 16 * 32 + 16);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) q.av[u] = *(const uint4*)(Ap[0] + k0 + u * 16);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int mr = blockIdx.y * 16 + 2 * e + (lane >> 4);
            mr = mr < M ? mr : M - 1;
            q.asc[e] = Ascale[(size_t)mr * sa_ld + gabs];
        }
    };
    Grp cur, nxt;
    load(cur, 0);
    v8i_ tmp = (v8i_)0;
    for (int g = 0; g < ngroups; ++g) {
        /* Unconditional (the last group reloads itself), so the waitcnt pass can count them. */
        load(nxt, g + 1 < ngroups ? g + 1 : g);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint4 l = cur.lo2[u >> 1], h = cur.hi2[u >> 1];
            v4i_ bf, af;
            bf[0] = (int)((u & 1) ? l.z : l.x); bf[1] = (int)((u & 1) ? l.w : l.y);
            bf[2] = (int)((u & 1) ? h.z : h.x); bf[3] = (int)((u & 1) ? h.w : h.y);
            af[0] = (int)cur.av[u].x; af[1] = (int)cur.av[u].y;
            af[2] = (int)cur.av[u].z; af[3] = (int)cur.av[u].w;
            tmp = r2d_wmma_iu8<true, true>(af, bf, tmp);
        }
        if (UG == 1 || (g % UG) == UG - 1) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sc = cur.asc[e] * cur.wsc;
                acc[0][e] = fmaf((float)tmp[e], sc, acc[0][e]);
            }
            tmp = (v8i_)0;
        }
        cur = nxt;
    }
    } else {
    v8i_ tmp[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) tmp[t] = (v8i_)0;
    for (int g = 0; g < ngroups; ++g) {
        const int k0 = g * 128;
        const int gabs = (kbase / 128 + g) / UG;
        /* A lane's fragments of one 64-wide chunk are two contiguous 32-byte runs (low and high
         * halves, 512 bytes apart): four 16-byte loads serve the chunk's four k steps. */
        uint4 lo2[4], hi2[4];
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
            const int kabs = kbase + k0 + c2 * 64;
            const uint8_t* ch = W + ((size_t)(ns >> 4) * (K >> 6) + (kabs >> 6)) * 1024 + slot * 32;
            lo2[2 * c2] = *(const uint4*)ch;
            lo2[2 * c2 + 1] = *(const uint4*)(ch + 16);
            hi2[2 * c2] = *(const uint4*)(ch + 16 * 32);
            hi2[2 * c2 + 1] = *(const uint4*)(ch + 16 * 32 + 16);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            v4i_ bf;
            {
                const uint4 l = lo2[u >> 1], h = hi2[u >> 1];
                bf[0] = (int)((u & 1) ? l.z : l.x); bf[1] = (int)((u & 1) ? l.w : l.y);
                bf[2] = (int)((u & 1) ? h.z : h.x); bf[3] = (int)((u & 1) ? h.w : h.y);
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                /* The activation is quant_act_i8g's: plain row-major codes, so the fragment
                 * is the row's sixteen consecutive bytes. (The shuffled plane belongs to
                 * quant_act_i8 and the skinny int8 GEMMs, not to this family.) */
                const uint4 av4 = *(const uint4*)(Ap[t] + k0 + u * 16);
                v4i_ af;
                af[0] = (int)av4.x; af[1] = (int)av4.y; af[2] = (int)av4.z; af[3] = (int)av4.w;
                tmp[t] = r2d_wmma_iu8<true, true>(af, bf, tmp[t]);
            }
        }
        if (UG > 1 && (g % UG) != UG - 1) continue;
        const float wsc = wsc0 * __uint_as_float(
            (uint32_t)Ws[((size_t)(ns >> 4) * nkb + gabs) * 16 + slot] << 16);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                int mr = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                mr = mr < M ? mr : M - 1;
                const float sc = Ascale[(size_t)mr * sa_ld + gabs] * wsc;
                acc[t][e] = fmaf((float)tmp[t][e], sc, acc[t][e]);
            }
            tmp[t] = (v8i_)0;
        }
    }

    }

    if (SK > 1) {
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            float* mine = red + ((size_t)wave * WAVE + lane) * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) mine[e] = acc[t][e];
            __syncthreads();
            if (ks == 0) {
                for (int s2 = 1; s2 < SK; ++s2) {
                    const float* o = red + ((size_t)(wave + s2) * WAVE + lane) * 8;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[t][e] += o[e];
                }
            }
            __syncthreads();
        }
    }

    if (!nlive || ks != 0) return;
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
            if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[t][e];
        }
}

template <int MT, int BW = 16, int SB = 128, class CH = R2dUnchained>
__global__ __launch_bounds__(BW * 32) void r2d_gemm_i8a8_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK) {
    if constexpr (CH::on) r2d_chain_wait();
    r2d_gemm_i8a8_body<MT, BW, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, SK);
    if constexpr (CH::on) r2d_chain_done();
}

/* ---- the int8 GEMV (gemm_i8a8_nt_m16 / gemm_iq8r_nt_m16 at M <= I8V_MAX_M) -------------------
 *
 * At a few rows the WMMA tile above wastes half of what a wave holds: the B fragment's two halves
 * of the wave carry the same sixteen bytes, and the activation fragment is fifteen copies of one
 * row. Here every lane loads its own bytes. A wave owns one 16-column tile over a K range (its
 * split): lane (c = lane & 15, p = lane >> 4) reads, from each 64-K chunk of the fragment-order
 * weight, the 16 bytes of column c's low run at 16 p and the 16 of its high run at 16 p -- k
 * 32 p .. 32 p + 31 of the chunk, so one load instruction covers 512 contiguous bytes -- and dots
 * them with sudot4 against the activation's same 32 bytes, which the block stages in LDS once.
 * The two halves' int32 partials meet at the end of each scale group (one xor-16 shuffle), so a
 * group's sum is the exact int32 the WMMA kernel's iu8 product gives, and it folds with the same
 * fmaf((float)sum, as * ws, acc), the splits summed in split order through LDS. A wave walks its
 * split's groups starting at group (tile mod groups) and wrapping (ROT): tiles sit K x 16 bytes
 * apart, a multiple of the DRAM channel interleave at Flash-Next's K, so waves walking in lockstep
 * from the same offset load a few channels at a time (M 1, 2560 x 2560: 38.5 -> 31.0 us with the
 * rotation). The fold order is therefore a rotation of the WMMA kernel's: the product within f32
 * rounding (unrotated, ROT 0, the bytes were checked equal to r2d_gemm_i8a8_body's at one split
 * count). The weight is issued I8V_D groups ahead of the dot, a ring of 16 VGPRs a group (the
 * tile's prefetch ring is 73).
 *
 * Measured on gfx1151 (r2d_selftest --perfi8, weights streamed from DRAM, back to back), M 4,
 * the WMMA tile -> this: 2560 x 6144 95.9 -> 75.4 us, 1280 x 2560 20.1 -> 17.1, 2560 x 640 12.8
 * -> 9.9, 512 x 2560 12.1 -> 8.9, 10240 x 2560 135 -> 124, 2560 x 2560 38.5 -> 31.0; M 1 and 8
 * ahead at every shape too, M 16 level (the tile keeps it). A deeper ring (3, 4 groups) and more
 * waves (finer splits) both measured slower. */
#define I8V_MAX_M 16
#define I8V_MAX_K 16384
#define I8V_D 2               /* groups the weight is issued ahead */
#define I8V_WAVES 576         /* the split law's target: tiles x splits (72-CU / 288-SIMD V620) */
#define I8V_BLOCK_WAVES 4     /* a block's waves */

__device__ __forceinline__ int i8v_dot4(int a, int b, int c) {
#if defined(__HIP__)
    return r2d_sudot4<true, true>(a, b, c);
#else
    for (int i = 0; i < 4; ++i) c += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
    return c;
#endif
}

template <int MR, int D, int SB>
__device__ __forceinline__ void r2d_gemm_i8v_body(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK, int TPB, int ROT) {
    (void)M;
    R2D_DYN_LDS(float, red);                                        // [waves][16][MR] split partials
    const int lane = threadIdx.x & (WAVE - 1), wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, p = lane >> 4;
    const int p32 = p << 5;
    const int tile = __builtin_amdgcn_readfirstlane(blockIdx.x * TPB + wave / SK);
    const int ks = __builtin_amdgcn_readfirstlane(wave % SK);
    const bool live = tile < N / 16;
    const int ts = live ? tile : 0;
    constexpr int UG = SB / 128;
    const int Kb = K / SK, kbase = ks * Kb, ng = Kb / 128, nkb = K / SB;

    struct Slot { uint4 w[4]; float wsc; };
    const uint8_t* wt = W + (size_t)ts * (K >> 6) * 1024 + c * 32 + p * 16;
    const uint16_t* wst = Ws + (size_t)ts * nkb * 16 + c;
    const int rot = (ROT && SK > 1 && (ng / UG) > 1) ? (((ts * 5 + ks * 3) % (ng / UG)) * UG) : 0;
    auto gmap = [&](int g) { return g + rot < ng ? g + rot : g + rot - ng; };
    auto load = [&](Slot& s, int g) {
        const int k0 = __builtin_amdgcn_readfirstlane(kbase + gmap(g) * 128);
        const int gabs = __builtin_amdgcn_readfirstlane(k0 / SB);
        const uint8_t* ch = wt + (size_t)(k0 >> 6) * 1024;
        s.w[0] = *(const uint4*)ch;
        s.w[1] = *(const uint4*)(ch + 512);
        s.w[2] = *(const uint4*)(ch + 1024);
        s.w[3] = *(const uint4*)(ch + 1536);
        s.wsc = __uint_as_float((uint32_t)wst[(size_t)gabs * 16] << 16);
    };
    Slot r[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        if constexpr (MR <= 4) load(r[d], d < ng ? d : ng - 1);
        else if (d < ng) load(r[d], d);
    }

    float acc[MR];
    [[maybe_unused]] int part[UG == 1 ? 1 : MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) acc[m] = 0.f;
    if constexpr (UG > 1) {
#pragma unroll
        for (int m = 0; m < MR; ++m) part[m] = 0;
    }
    using i8v_cf32 = __attribute__((address_space(4))) const float*;
    for (int g0 = 0; g0 < ng; g0 += D) {
#pragma unroll
        for (int d = 0; d < D; ++d) {
            const int g = g0 + d;
            if (g < ng) {
                const int k0 = __builtin_amdgcn_readfirstlane(kbase + gmap(g) * 128);
                if constexpr (UG == 1) {
                    const int gabs = __builtin_amdgcn_readfirstlane(k0 / SB);
#pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const uint8_t* a_row = A + (size_t)m * a_ld + k0;
                        int t = 0;
#pragma unroll
                        for (int c2 = 0; c2 < 2; ++c2) {
                            const uint4 a0 = *(const uint4*)(a_row + c2 * 64 + p32);
                            const uint4 a1 = *(const uint4*)(a_row + c2 * 64 + p32 + 16);
                            const uint4 lo = r[d].w[2 * c2], hi = r[d].w[2 * c2 + 1];
                            t = i8v_dot4((int)lo.x, (int)a0.x, t);
                            t = i8v_dot4((int)lo.y, (int)a0.y, t);
                            t = i8v_dot4((int)hi.x, (int)a0.z, t);
                            t = i8v_dot4((int)hi.y, (int)a0.w, t);
                            t = i8v_dot4((int)lo.z, (int)a1.x, t);
                            t = i8v_dot4((int)lo.w, (int)a1.y, t);
                            t = i8v_dot4((int)hi.z, (int)a1.z, t);
                            t = i8v_dot4((int)hi.w, (int)a1.w, t);
                        }
                        const int sum = t + (int)r2d_xor_lane_u32<16>((uint32_t)t);
                        const float as = ((i8v_cf32)(uintptr_t)(
                            Ascale + (size_t)m * sa_ld + gabs))[0];
                        acc[m] = fmaf((float)sum, as * r[d].wsc, acc[m]);
                    }
                } else {
#pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const uint8_t* a_row = A + (size_t)m * a_ld + k0;
#pragma unroll
                        for (int c2 = 0; c2 < 2; ++c2) {
                            const uint4 a0 = *(const uint4*)(a_row + c2 * 64 + p32);
                            const uint4 a1 = *(const uint4*)(a_row + c2 * 64 + p32 + 16);
                            const uint4 lo = r[d].w[2 * c2], hi = r[d].w[2 * c2 + 1];
                            int t = part[m];
                            t = i8v_dot4((int)lo.x, (int)a0.x, t);
                            t = i8v_dot4((int)lo.y, (int)a0.y, t);
                            t = i8v_dot4((int)hi.x, (int)a0.z, t);
                            t = i8v_dot4((int)hi.y, (int)a0.w, t);
                            t = i8v_dot4((int)lo.z, (int)a1.x, t);
                            t = i8v_dot4((int)lo.w, (int)a1.y, t);
                            t = i8v_dot4((int)hi.z, (int)a1.z, t);
                            t = i8v_dot4((int)hi.w, (int)a1.w, t);
                            part[m] = t;
                        }
                    }
                    if (((kbase / 128 + gmap(g)) % UG) == UG - 1) {
                        const int gabs = __builtin_amdgcn_readfirstlane(k0 / SB);
#pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            const int sum = part[m] + (int)r2d_xor_lane_u32<16>((uint32_t)part[m]);
                            const float as = ((i8v_cf32)(uintptr_t)(
                                Ascale + (size_t)m * sa_ld + gabs))[0];
                            acc[m] = fmaf((float)sum, as * r[d].wsc, acc[m]);
                            part[m] = 0;
                        }
                    }
                }
            }
            if constexpr (MR <= 4) load(r[d], g + D < ng ? g + D : ng - 1);
            else if (g + D < ng) load(r[d], g + D);
        }
    }

    if (SK > 1) {
        if (p == 0) {
#pragma unroll
            for (int m = 0; m < MR; ++m) red[((size_t)wave * 16 + c) * MR + m] = acc[m];
        }
        __syncthreads();
        if (ks == 0) {
            for (int s2 = 1; s2 < SK; ++s2) {
#pragma unroll
                for (int m = 0; m < MR; ++m) acc[m] += red[((size_t)(wave + s2) * 16 + c) * MR + m];
            }
        }
    }
    if (!live || ks != 0 || p != 0) return;
    const int n = tile * 16 + c;
#pragma unroll
    for (int m = 0; m < MR; ++m)
        C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[m];
}

template <int MR, int D, int SB, class CH>
__global__ __launch_bounds__(512) void r2d_gemm_i8v_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C,
        int M, int K, int N, int a_ld, int sa_ld, int c_ld, int SK, int TPB, int ROT) {
    if constexpr (CH::on) r2d_chain_wait();
    r2d_gemm_i8v_body<MR, D, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, SK, TPB, ROT);
    if constexpr (CH::on) r2d_chain_done();
}

/* Whether the GEMV serves a launch: a few rows, the activation small enough to stage (eight waves
 * of STG loads cover it), 16-byte rows. */
static bool i8v_takes(int M, int K, int a_ld, const void* A) {
    return M <= I8V_MAX_M && K <= I8V_MAX_K && (a_ld % 16) == 0 && ((uintptr_t)A % 16) == 0;
}

template <int SB>
static int i8v_launch(const uint8_t* A, const float* As, const uint8_t* W, const uint16_t* Ws,
                      __hip_bfloat16* C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
                      int SK, hipStream_t stream, bool chain) {
    if (SK < 1 || SK > 16 || (K / SB) % SK) return -1;
    const int MR = M;
    const int want = I8V_BLOCK_WAVES;
    const int tpb = (want + SK - 1) / SK, waves = tpb * SK;
    if (waves > 16) return -1;
    const int nblocks = (N / 16 + tpb - 1) / tpb;
    const int yblocks = 1;
    const size_t smem = SK > 1 ? (size_t)waves * 16 * MR * 4 : 0;
    const int rotf = 1;
#define I8VG(MR_, D_, CH_) hipLaunchKernelGGL((r2d_gemm_i8v_kernel<MR_, D_, SB, CH_>), dim3(nblocks, yblocks), \
                                          dim3(waves * 32), smem, stream, A, As, W, Ws, C, M, K, N,   \
                                          a_ld, sa_ld, c_ld, SK, tpb, rotf)
#define I8VM(CH_) do { switch (MR) { case 1:  I8VG(1,  I8V_D, CH_); break; case 2:  I8VG(2,  I8V_D, CH_); break;  \
                                     case 3:  I8VG(3,  I8V_D, CH_); break; case 4:  I8VG(4,  I8V_D, CH_); break;  \
                                     case 5:  I8VG(5,  I8V_D, CH_); break; case 6:  I8VG(6,  I8V_D, CH_); break;  \
                                     case 7:  I8VG(7,  I8V_D, CH_); break; case 8:  I8VG(8,  I8V_D, CH_); break;  \
                                     case 9:  I8VG(9,  I8V_D, CH_); break; case 10: I8VG(10, I8V_D, CH_); break;  \
                                     case 11: I8VG(11, I8V_D, CH_); break; case 12: I8VG(12, I8V_D, CH_); break;  \
                                     case 13: I8VG(13, I8V_D, CH_); break; case 14: I8VG(14, I8V_D, CH_); break;  \
                                     case 15: I8VG(15, I8V_D, CH_); break;                                        \
                                     default: I8VG(16, I8V_D, CH_); break; } } while (0)
    if (chain) I8VM(r4dchain); else I8VM(R2dUnchained);
#undef I8VM
#undef I8VG
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

/* The GEMV's split when the caller does not pin one: the fewest splits (whole scale groups each)
 * that give the card I8V_WAVES waves, at most 16 a tile. */
static int i8v_sk(int K, int N, int sb) {
    const int tiles = N / 16, nu = K / sb;
    const int want = I8V_WAVES;
    int best = 1;
    if (tiles >= 576) return 1;
    for (int s = 1; s <= 16 && s <= nu; ++s) {
        if (nu % s) continue;
        best = s;
        if ((long)tiles * s >= want) break;
    }
    return best;
}

template <int MT, int SB = 128>
static int i8_launch(const uint8_t* A, const float* As, const uint8_t* W, const uint16_t* Ws,
                     __hip_bfloat16* C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
                     int SK, hipStream_t stream, bool chain = false) {
    if (SK < 1 || (16 % SK) != 0) SK = 1;
    const int mtiles = (M + MT * 16 - 1) / (MT * 16);
    /* The fp8 kernel's block rule (fp8_launch): narrow the block on a small grid. */
    int bw = 16;
    while (MT == 1 && bw > 4 && bw / 2 >= SK &&
           ((N / 16 + bw / SK - 1) / (bw / SK)) * mtiles < kFp8MinBlocks)
        bw /= 2;
    const int wpb = bw / SK;
    const int nblocks = (N / 16 + wpb - 1) / wpb;
    const size_t smem = SK > 1 ? (size_t)bw * WAVE * 8 * sizeof(float) : 0;
#define I8BWC(V, CH_) hipLaunchKernelGGL((r2d_gemm_i8a8_kernel<MT, V, SB, CH_>), dim3(nblocks, mtiles), \
                                   dim3(V * 32), smem, stream, A, As, W, Ws, C, M, K, N, a_ld, sa_ld, \
                                   c_ld, SK)
#define I8BW(V) do { if (chain) I8BWC(V, r4dchain); else I8BWC(V, R2dUnchained); } while (0)
    switch (bw) { case 4: I8BW(4); break; case 8: I8BW(8); break; default: I8BW(16); break; }
#undef I8BW
#undef I8BWC
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

static int i8_gemm(long a, long ascale, long wq, long ws, long c, int M, int K, int N,
                   int a_ld, int sa_ld, int c_ld, int sk_want, hipStream_t stream, int sb = 128,
                   bool chain = false) {
    if (sb != 128 && sb != 256) return -1;
    if (M < 1 || K < sb || (K % sb) || N < 16 || (N % 16)) return -1;
    auto A = (const uint8_t*)a; auto As = (const float*)ascale;
    auto W = (const uint8_t*)wq; auto Ws = (const uint16_t*)ws;
    auto C = (__hip_bfloat16*)c;
    if (c_ld <= 0) c_ld = N;
    if (a_ld <= 0) a_ld = K;
    if (sa_ld <= 0) sa_ld = K / sb;
    const int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    /* At a few rows the GEMV (its own split law unless the caller pins one; a pinned split
     * capped as the tile's below, so a split_n slice still sums as the whole GEMM does). */
    if (MT == 1 && i8v_takes(M, K, a_ld, A)) {
        int sv = sk_want > 0 ? sk_want : i8v_sk(K, N, sb);
        if (sk_want > 0) {
            if (16 % sv) sv = 1;
            while (sv > 1 && (K / sb) % sv) sv /= 2;
        }
        const int rc = sb == 256
            ? i8v_launch<256>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sv, stream, chain)
            : i8v_launch<128>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sv, stream, chain);
        if (rc != -1) return rc;
    }
    int sk = sk_want > 0 ? sk_want
                         : fp8_sk(M, K, N);
    /* One row tile at K up to 4096 takes four waves a column tile, each a quarter of K, whenever
     * the groups divide: with the kernel's one-group prefetch a wave's K walk is latency-bound,
     * and shorter walks over more waves stream faster. Measured on gfx1151 with the weight
     * streamed from DRAM (K 2560, four rows): N 16384 291 -> 214 us, 12288 191 -> 160, 1280
     * 27.6 -> 21.4 (the occupancy rule's two), 512 at its rule's four. Two ways measured slower
     * at wide N; K 6144 (48 groups, N 2560) is fastest unsplit. */
    if (sk_want <= 0 && MT == 1 && sk < 4 && K <= 4096 && (K / sb) % 4 == 0) sk = 4;
    /* Whole scale groups a split: at SB 256 a split the 128-unit law allows may halve a group.
     * The same cap on the law's count for a split_n slice, so the slice still agrees. */
    while (sk > 1 && (K / sb) % sk) sk /= 2;
#define I8MT(SB_)                                                                              \
    switch (MT) {                                                                              \
      case 1: return i8_launch<1, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream,  \
                                       chain);                                                 \
      case 2: return i8_launch<2, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream,  \
                                       chain);                                                 \
      case 3: return i8_launch<3, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream,  \
                                       chain);                                                 \
      default: return i8_launch<4, SB_>(A, As, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld, sk, stream, \
                                        chain);                                                \
    }
    if (sb == 256) I8MT(256)
    I8MT(128)
#undef I8MT
}

/* The narrow int8 launch with the split it must take; r2d_gemm_i8a8_nt_m16 below is libr4d's
 * raw signature over it (its weight pitches and scratch are not read: the plane's geometry is K,
 * the split in-block). */
template <int SB>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_i8a8_pf_dot4_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld);

template <int BM, int BN, int SB, class CH = R2dUnchained>
__global__ __launch_bounds__((BM / 16) * (BN / 16) * 32)
void r2d_gemm_i8a8_sm_dot4_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld);

static int i8_nt_m16(long a, long ascale, long wq, long ws, long c,
                     int M, int K, int N, int a_ld, int sa_ld, long stream, int sk_want,
                     int sb = 128, bool chain = false) {
    if (M > R2D_GEMM_FP8_MAX_M) return -2;
    const int use_a_ld = a_ld > 0 ? a_ld : K;
    const int use_sa_ld = sa_ld > 0 ? sa_ld : K / sb;
    if ((M > 16) &&
        sk_want == 0 && (sb == 128 || sb == 256) && K >= sb && (K % sb) == 0 &&
        (N % 16) == 0 && (use_a_ld % 16) == 0 && ((uintptr_t)a % 16) == 0) {
        auto A = (const uint8_t*)a; auto As = (const float*)ascale;
        auto W = (const uint8_t*)wq; auto Ws = (const uint16_t*)ws;
        auto C = (__hip_bfloat16*)c;
        hipStream_t st = (hipStream_t)stream;
        if (!chain && M > 16 && (N % 128) == 0 &&
            ((M > 32 && N >= 8192) || (M > 64 && K >= 4096 && N >= 2560))) {
            const dim3 grid((unsigned)(N / 128), (unsigned)((M + 63) / 64));
            if (sb == 256)
                hipLaunchKernelGGL((r2d_gemm_i8a8_pf_dot4_kernel<256>), grid, dim3(256), 0, st,
                                   A, As, W, Ws, C, M, K, N, use_a_ld, use_sa_ld, N);
            else
                hipLaunchKernelGGL((r2d_gemm_i8a8_pf_dot4_kernel<128>), grid, dim3(256), 0, st,
                                   A, As, W, Ws, C, M, K, N, use_a_ld, use_sa_ld, N);
            return hipGetLastError() == hipSuccess ? 0 : -5;
        }
        const int bm = (M <= 16 || N <= 1024) ? 16 : (M <= 32 ? 32 : (M <= 48 ? 48 : 64));
        const int bn = ((N % 32) == 0 && N >= 2048) ? 32 : 16;
        const dim3 grid((unsigned)(N / bn), (unsigned)((M + bm - 1) / bm));
#define I8SM_GO(BM_, BN_, SB_, CH_)                                                           \
        hipLaunchKernelGGL((r2d_gemm_i8a8_sm_dot4_kernel<BM_, BN_, SB_, CH_>), grid,           \
                           dim3((BM_ / 16) * (BN_ / 16) * 32), 0, st,                          \
                           A, As, W, Ws, C, M, K, N, use_a_ld, use_sa_ld, N)
#define I8SM_SB(BM_, BN_, CH_)                                                                 \
        do { if (sb == 256) I8SM_GO(BM_, BN_, 256, CH_); else I8SM_GO(BM_, BN_, 128, CH_); } while (0)
#define I8SM_BN(BM_, CH_)                                                                      \
        do { if (bn == 32) I8SM_SB(BM_, 32, CH_); else I8SM_SB(BM_, 16, CH_); } while (0)
#define I8SM_BM(CH_)                                                                           \
        do {                                                                                   \
            if (bm == 16) I8SM_BN(16, CH_);                                                    \
            else if (bm == 32) I8SM_BN(32, CH_);                                               \
            else if (bm == 48) I8SM_BN(48, CH_);                                               \
            else I8SM_BN(64, CH_);                                                             \
        } while (0)
        if (chain) I8SM_BM(r4dchain); else I8SM_BM(R2dUnchained);
#undef I8SM_BM
#undef I8SM_BN
#undef I8SM_SB
#undef I8SM_GO
        return hipGetLastError() == hipSuccess ? 0 : -5;
    }
    return i8_gemm(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, N, sk_want, (hipStream_t)stream,
                   sb, chain);
}

int r2d_gemm_i8a8_nt_m16(long a, long ascale, long wq, long ws, long c,
                          int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                          long scratch, long scratch_bytes, long stream) {
    (void)w_ld; (void)sw_ld; (void)scratch; (void)scratch_bytes;
    return i8_nt_m16(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, stream, 0);
}

/* ---- the int8 prefill tile (gemm_i8a8_tiled past one 64-row band) ---------------------------
 *
 * The fp8 prefill tile's block shape at i8 codes: both operands stage through LDS as bytes (no
 * decode), each wave a (BM/2) x (BN/4) patch of iu8 WMMAs. A 128-group's product is an exact
 * int32 sum whatever the order of its steps, and the groups fold in ascending order with the
 * narrow kernel's fmaf((float)tmp, as * ws), so the bytes are the narrow kernel's. The weight
 * scale is per column ([N/16][K/128][16], one bf16 a lane), the activation scale per row from
 * LDS. */
#define IT_PITCH 80             // bytes a staged row: 64 + 16, so every row starts 16-aligned

/* The body; OWN and PART as in fp8_tiled_block (padding fragments' WMMAs and folds skipped). SB
 * the scale group along K, 128 or IQ8R's 256 (gemm_iq8r_tiled): a fold every SB / 64 staged
 * tiles, both scales at K / SB columns. */
template <int TM, int TN, bool PART, bool OWN, int SB = 128>
__device__ __forceinline__ void i8_tiled_block(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld,
        int m0, int n0, uint8_t* __restrict__ sA_in, uint8_t* __restrict__ sW_in,
        float* __restrict__ sS_in) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    __shared__ __attribute__((aligned(16))) uint8_t sA_own[OWN ? BM * IT_PITCH : 16];
    __shared__ __attribute__((aligned(16))) uint8_t sW_own[OWN ? BN * IT_PITCH : 16];
    __shared__ float sS_own[OWN ? BM : 1];
    uint8_t* __restrict__ sA = OWN ? sA_own : sA_in;
    uint8_t* __restrict__ sW = OWN ? sW_own : sW_in;
    float* __restrict__ sS = OWN ? sS_own : sS_in;
    constexpr int AL = BM * (FT_BK / 16) / 256, WL = BN * FT_BK / 16 / 256;
    static_assert(AL >= 1 && WL >= 1, "a tile is whole chunks for every thread");

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / 4, wn = wave % 4;
    const int live = PART ? __builtin_amdgcn_readfirstlane(
                                min(TM, max(0, (M + 15) / 16 - (m0 / 16 + wm * TM))))
                          : TM;

    const uint8_t* asrc[AL];
    uint8_t* adst[AL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c = tid + 256 * i, r = c >> 2, e = (c & 3) * 16;
        const int gr = m0 + r < M ? m0 + r : M - 1;
        asrc[i] = A + (size_t)gr * a_ld + e;
        adst[i] = sA + r * IT_PITCH + e;
    }
    const uint8_t* wsrc[WL];
    uint8_t* wdst[WL];
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c = tid + 256 * i, t = c >> 6, o = (c & 63) * 16;
        const int h = o >> 9, row = (o >> 5) & 15, f = (o & 31) >> 3;
        wsrc[i] = W + (size_t)((n0 >> 4) + t) * (size_t)(K >> 6) * 1024 + o;
        wdst[i] = sW + (t * 16 + row) * IT_PITCH + f * 16 + h * 8;
    }
    const int srow = tid < BM ? (m0 + tid < M ? m0 + tid : M - 1) : 0;
    const float* sp = Ascale + (size_t)srow * sa_ld;
    constexpr int TPG = SB / FT_BK;                     // staged tiles a scale group
    const int nkb = K / SB;
    const uint16_t* wsp[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
        wsp[j] = Ws + (size_t)(n >> 4) * nkb * 16 + (n & 15);
    }

    const uint8_t* fa = sA + (wm * TM * 16 + (lane & 15)) * IT_PITCH;
    const uint8_t* fw = sW + (wn * TN * 16 + (lane & 15)) * IT_PITCH;

    v8f acc[TM][TN];
    v8i_ tmp[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) { acc[i][j] = (v8f)0.f; tmp[i][j] = (v8i_)0; }

    r2d_u32x4 ra[AL], rw[WL];
    float rs = 0.f;
    auto fetch = [&](int kt) {
#pragma unroll
        for (int i = 0; i < AL; ++i) ra[i] = *(const r2d_u32x4*)(asrc[i] + kt * FT_BK);
#pragma unroll
        for (int i = 0; i < WL; ++i) rw[i] = *(const r2d_u32x4*)(wsrc[i] + (size_t)kt * 1024);
        if ((kt % TPG) == 0 && tid < BM) rs = sp[kt / TPG];
    };
    fetch(0);

    const int nk = K / FT_BK;
    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < AL; ++i) *(r2d_u32x4*)adst[i] = ra[i];
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            *(uint2*)wdst[i] = make_uint2(rw[i][0], rw[i][1]);          // k run t*16 + h*8
            *(uint2*)(wdst[i] + 16) = make_uint2(rw[i][2], rw[i][3]);   // fragment t + 1's
        }
        if ((kt % TPG) == 0 && tid < BM) sS[tid] = rs;
        __syncthreads();
        if (kt + 1 < nk) fetch(kt + 1);
#pragma unroll
        for (int s = 0; s < FT_BK / 16; ++s) {
            v4i_ af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = *(const v4i_*)(fa + i * 16 * IT_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j) bf[j] = *(const v4i_*)(fw + j * 16 * IT_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live) break;           // wave-uniform: padding fragments past M
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    tmp[i][j] = r2d_wmma_iu8<true, true>(af[i], bf[j], tmp[i][j]);
            }
        }
        if ((kt % TPG) == TPG - 1) {
            const int g = kt / TPG;
            float wsc[TN];
#pragma unroll
            for (int j = 0; j < TN; ++j) wsc[j] = __uint_as_float((uint32_t)wsp[j][g * 16] << 16);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (PART && i >= live) break;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float as = sS[(wm * TM + i) * 16 + accRow(lane, e)];
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        acc[i][j][e] = fmaf((float)tmp[i][j][e], as * wsc[j], acc[i][j][e]);
                        tmp[i][j][e] = 0;
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + (wn * TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + accRow(lane, e);
                if (m < M) C[(size_t)m * c_ld + n] = (__hip_bfloat16)acc[i][j][e];
            }
        }
}

/* PART: the two-body form for a partial last band of rows, as r2d_gemm_fp8a8_tiled_part_kernel;
 * otherwise the plain kernel over the body's own LDS. */
template <int TM, int TN, bool PART, int SB = 128>
__global__ __launch_bounds__(256) void r2d_gemm_i8a8_tiled_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld) {
    constexpr int BM = 2 * TM * 16, BN = 4 * TN * 16;
    int m0, n0;
    fp8_tiled_origin(BM, BN, &m0, &n0);
    if constexpr (!PART) {
        i8_tiled_block<TM, TN, false, true, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld, c_ld,
                                                m0, n0, nullptr, nullptr, nullptr);
    } else {
        __shared__ __attribute__((aligned(16))) uint8_t sA[BM * IT_PITCH];
        __shared__ __attribute__((aligned(16))) uint8_t sW[BN * IT_PITCH];
        __shared__ float sS[BM];
        if (m0 + BM > M)
            i8_tiled_block<TM, TN, true, false, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld,
                                                    c_ld, m0, n0, sA, sW, sS);
        else
            i8_tiled_block<TM, TN, false, false, SB>(A, Ascale, W, Ws, C, M, K, N, a_ld, sa_ld,
                                                     c_ld, m0, n0, sA, sW, sS);
    }
}

/* Full-rate non-DPP v_dot4c_i32_i8 prefill kernel for gemm_i8a8_tiled / gemm_iq8r_tiled
 * (64x128x64 tile, 256 threads, 2x4 waves, 4x8 thread tile, 8 waves/SIMD, 12.5 KB LDS). */
typedef unsigned int i8pf_v2u __attribute__((ext_vector_type(2)));
typedef __attribute__((address_space(1))) const r2d_u32x4* i8pf_g4u;
typedef __attribute__((address_space(1))) const i8pf_v2u*  i8pf_g2u;
typedef __attribute__((address_space(1))) i8pf_v2u*        i8pf_g2uw;

template <int SB>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_i8a8_pf_dot4_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld) {
    constexpr int TPG = SB / 64;
    __shared__ __attribute__((aligned(16))) uint32_t sA[16][64];
    __shared__ __attribute__((aligned(16))) uint32_t sW[16][128];
    __shared__ float sS[64];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int lm = lane >> 2, ln = lane & 3;

    int m0, n0;
    fp8_tiled_origin(64, 128, &m0, &n0);

    const int ar = tid >> 2, ag = tid & 3;
    const int agr = m0 + ar < M ? m0 + ar : M - 1;
    const uint8_t* ap = A + (size_t)agr * a_ld + ag * 16;

    const int wc0 = tid, wt0 = wc0 >> 6, wo0 = (wc0 & 63) * 16;
    const int wc1 = tid + 256, wt1 = wc1 >> 6, wo1 = (wc1 & 63) * 16;
    const uint8_t* wp0 = W + (size_t)((n0 >> 4) + wt0) * (size_t)(K >> 6) * 1024 + wo0;
    const uint8_t* wp1 = W + (size_t)((n0 >> 4) + wt1) * (size_t)(K >> 6) * 1024 + wo1;

    const int wh0 = wo0 >> 9, wrow0 = (wo0 >> 5) & 15, wf0 = (wo0 & 31) >> 3;
    const int wh1 = wo1 >> 9, wrow1 = (wo1 >> 5) & 15, wf1 = (wo1 & 31) >> 3;
    const int wn0 = (wt0 * 16 + wrow0) ^ ((wf0 >> 1) << 4), wk0 = wf0 * 4 + wh0 * 2;
    const int wn1 = (wt1 * 16 + wrow1) ^ ((wf1 >> 1) << 4), wk1 = wf1 * 4 + wh1 * 2;
    const int asw_col = ar ^ (ag << 3);

    const float* sp = Ascale + (size_t)(tid < 64 ? (m0 + tid < M ? m0 + tid : M - 1) : 0) * sa_ld;
    const int nkb = K / SB;
    const uint16_t* wsp0 = Ws + (size_t)((n0 >> 4) + wn * 2) * (size_t)nkb * 16 + ln * 4;
    const uint16_t* wsp1 = wsp0 + (size_t)nkb * 16;

    float acc[4][8];
    int tmp[4][8];
#pragma unroll
    for (int im = 0; im < 4; ++im) {
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in] = 0.0f;
            tmp[im][in] = 0;
        }
    }

    r2d_u32x4 ra = *(i8pf_g4u)ap;
    r2d_u32x4 rw0 = *(i8pf_g4u)wp0;
    r2d_u32x4 rw1 = *(i8pf_g4u)wp1;
    float rs = (tid < 64) ? sp[0] : 0.0f;
    i8pf_v2u rws0 = *(i8pf_g2u)wsp0;
    i8pf_v2u rws1 = *(i8pf_g2u)wsp1;

    const int a_col0 = wm * 32 + lm * 4;
    const int w_col0 = wn * 32 + ln * 4;
    const int w_col1 = w_col0 + 16;

    const int nk = K / 64;
    for (int kt = 0; kt < nk; ++kt) {
        if (kt) lds_barrier();
#pragma unroll
        for (int t = 0; t < 4; ++t) sA[ag * 4 + t][asw_col] = ra[t];
        sW[wk0 + 0][wn0] = rw0[0]; sW[wk0 + 1][wn0] = rw0[1];
        sW[wk0 + 4][wn0] = rw0[2]; sW[wk0 + 5][wn0] = rw0[3];
        sW[wk1 + 0][wn1] = rw1[0]; sW[wk1 + 1][wn1] = rw1[1];
        sW[wk1 + 4][wn1] = rw1[2]; sW[wk1 + 5][wn1] = rw1[3];
        if ((kt % TPG) == 0 && tid < 64) sS[tid] = rs;
        lds_barrier();

        if (kt + 1 < nk) {
            ap  += 64;
            wp0 += 1024;
            wp1 += 1024;
            ra  = *(i8pf_g4u)ap;
            rw0 = *(i8pf_g4u)wp0;
            rw1 = *(i8pf_g4u)wp1;
            if (((kt + 1) % TPG) == 0 && tid < 64) rs = sp[(kt + 1) / TPG];
        }

#pragma unroll 1
        for (int kg = 0; kg < 4; ++kg) {
            const uint32_t* pa  = &sA[kg * 4][a_col0 ^ (kg << 3)];
            const uint32_t* pw0 = &sW[kg * 4][w_col0 ^ ((kg >> 1) << 4)];
            const uint32_t* pw1 = &sW[kg * 4][w_col1 ^ ((kg >> 1) << 4)];
#pragma unroll 2
            for (int t = 0; t < 4; ++t) {
                const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa  + t * 64);
                const r2d_u32x4 w0 = *(const r2d_u32x4*)(pw0 + t * 128);
                const r2d_u32x4 w1 = *(const r2d_u32x4*)(pw1 + t * 128);
#pragma unroll
                for (int im = 0; im < 4; ++im) {
#pragma unroll
                    for (int in = 0; in < 4; ++in) {
                        tmp[im][in]     = r2d_sdot4((int)a4[im], (int)w0[in], tmp[im][in]);
                        tmp[im][in + 4] = r2d_sdot4((int)a4[im], (int)w1[in], tmp[im][in + 4]);
                    }
                }
            }
        }

        if ((kt % TPG) == TPG - 1) {
            float ws[8];
            ws[0] = __uint_as_float(rws0[0] << 16);
            ws[1] = __uint_as_float(rws0[0] & 0xFFFF0000u);
            ws[2] = __uint_as_float(rws0[1] << 16);
            ws[3] = __uint_as_float(rws0[1] & 0xFFFF0000u);
            ws[4] = __uint_as_float(rws1[0] << 16);
            ws[5] = __uint_as_float(rws1[0] & 0xFFFF0000u);
            ws[6] = __uint_as_float(rws1[1] << 16);
            ws[7] = __uint_as_float(rws1[1] & 0xFFFF0000u);
            if (kt + 1 < nk) {
                const int gnext = (kt + 1) / TPG;
                rws0 = *(i8pf_g2u)(wsp0 + (size_t)gnext * 16);
                rws1 = *(i8pf_g2u)(wsp1 + (size_t)gnext * 16);
            }
#pragma unroll
            for (int im = 0; im < 4; ++im) {
                const float as = sS[a_col0 + im];
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    acc[im][in] = fmaf((float)tmp[im][in], as * ws[in], acc[im][in]);
                    tmp[im][in] = 0;
                }
            }
        }
    }

    const int mbase = m0 + wm * 32 + lm * 4;
    const int ncol0 = n0 + wn * 32 + ln * 4;
    const int ncol1 = ncol0 + 16;
    if (m0 + wm * 32 + 32 <= M) {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            __hip_bfloat16* rp = C + (size_t)(mbase + im) * c_ld;
            *(i8pf_g2uw)(rp + ncol0) = i8pf_v2u{ bf16x2_rne_nan(acc[im][0], acc[im][1]),
                                                 bf16x2_rne_nan(acc[im][2], acc[im][3]) };
            *(i8pf_g2uw)(rp + ncol1) = i8pf_v2u{ bf16x2_rne_nan(acc[im][4], acc[im][5]),
                                                 bf16x2_rne_nan(acc[im][6], acc[im][7]) };
        }
    } else {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            const int m = mbase + im;
            if (m < M) {
                __hip_bfloat16* rp = C + (size_t)m * c_ld;
                *(i8pf_g2uw)(rp + ncol0) = i8pf_v2u{ bf16x2_rne_nan(acc[im][0], acc[im][1]),
                                                     bf16x2_rne_nan(acc[im][2], acc[im][3]) };
                *(i8pf_g2uw)(rp + ncol1) = i8pf_v2u{ bf16x2_rne_nan(acc[im][4], acc[im][5]),
                                                     bf16x2_rne_nan(acc[im][6], acc[im][7]) };
            }
        }
    }
}

/* 128x128x64 double-buffered tile (256 threads, 2x4 waves, 8x8 thread tile, 4w/SIMD, 33.75 KB LDS)
 * with 3-op v_dot4_i32_i8(..., 0) zero-init on each scale group's first dot. */
template <int SB>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 6)))
void r2d_gemm_i8a8_pf_dot4_128_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld) {
    constexpr int TPG = SB / 64;
    __shared__ __attribute__((aligned(16))) uint32_t sA[2][16][128];
    __shared__ __attribute__((aligned(16))) uint32_t sW[2][16][128];
    __shared__ float sS[2][128];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int lm = lane >> 2, ln = lane & 3;

    constexpr unsigned kGroupM = 4u;
    const unsigned per = kGroupM * gridDim.x, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned first = (lin / per) * kGroupM, rr = lin % per;
    const unsigned gm = min((unsigned)gridDim.y - first, kGroupM);
    const int m0 = (int)(first + (rr % gm)) * 128;
    const int n0 = (int)(rr / gm) * 128;

    const int ar0 = tid >> 2, ar1 = ar0 + 64, ag = tid & 3;
    const int agr0 = m0 + ar0 < M ? m0 + ar0 : M - 1;
    const int agr1 = m0 + ar1 < M ? m0 + ar1 : M - 1;
    const uint8_t* ap0 = A + (size_t)agr0 * a_ld + ag * 16;
    const uint8_t* ap1 = A + (size_t)agr1 * a_ld + ag * 16;
    const int asw_col0 = ar0 ^ (ag << 3), asw_col1 = ar1 ^ (ag << 3), asw_row = ag * 4;

    const int wc0 = tid, wt0 = wc0 >> 6, wo0 = (wc0 & 63) * 16;
    const int wc1 = tid + 256, wt1 = wc1 >> 6, wo1 = (wc1 & 63) * 16;
    const uint8_t* wp0 = W + (size_t)((n0 >> 4) + wt0) * (size_t)(K >> 6) * 1024 + wo0;
    const uint8_t* wp1 = W + (size_t)((n0 >> 4) + wt1) * (size_t)(K >> 6) * 1024 + wo1;

    const int wh0 = wo0 >> 9, wrow0 = (wo0 >> 5) & 15, wf0 = (wo0 & 31) >> 3;
    const int wh1 = wo1 >> 9, wrow1 = (wo1 >> 5) & 15, wf1 = (wo1 & 31) >> 3;
    const int wn0 = (wt0 * 16 + wrow0) ^ ((wf0 >> 1) << 4), wk0 = wf0 * 4 + wh0 * 2;
    const int wn1 = (wt1 * 16 + wrow1) ^ ((wf1 >> 1) << 4), wk1 = wf1 * 4 + wh1 * 2;

    const float* sp = Ascale + (size_t)(tid < 128 ? (m0 + tid < M ? m0 + tid : M - 1) : 0) * sa_ld;
    const int nkb = K / SB;
    const uint16_t* wsp0 = Ws + (size_t)((n0 >> 4) + wn * 2) * (size_t)nkb * 16 + ln * 4;
    const uint16_t* wsp1 = wsp0 + (size_t)nkb * 16;

    float acc[8][8];
    int tmp[8][8];
#pragma unroll
    for (int im = 0; im < 8; ++im) {
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in] = 0.0f;
        }
    }

    const int nk = K / 64;
    if (nk > 0) {
        const r2d_u32x4 ra0 = *(i8pf_g4u)ap0;
        const r2d_u32x4 ra1 = *(i8pf_g4u)ap1;
        const r2d_u32x4 rw0 = *(i8pf_g4u)wp0;
        const r2d_u32x4 rw1 = *(i8pf_g4u)wp1;
        const float rs = (tid < 128) ? sp[0] : 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sA[0][asw_row + t][asw_col0] = ra0[t];
            sA[0][asw_row + t][asw_col1] = ra1[t];
        }
        sW[0][wk0 + 0][wn0] = rw0[0]; sW[0][wk0 + 1][wn0] = rw0[1];
        sW[0][wk0 + 4][wn0] = rw0[2]; sW[0][wk0 + 5][wn0] = rw0[3];
        sW[0][wk1 + 0][wn1] = rw1[0]; sW[0][wk1 + 1][wn1] = rw1[1];
        sW[0][wk1 + 4][wn1] = rw1[2]; sW[0][wk1 + 5][wn1] = rw1[3];
        if (tid < 128) sS[0][tid] = rs;
        lds_barrier();
    }

    const int a_col0 = wm * 64 + lm * 4, a_col1 = a_col0 + 32;
    const int w_col0 = wn * 32 + ln * 4, w_col1 = w_col0 + 16;

    for (int kt = 0; kt < nk; ++kt) {
        const int buf = kt & 1, nxt = buf ^ 1;
        const bool has_next = (kt + 1 < nk);
        r2d_u32x4 ra0{}, ra1{}, rw0{}, rw1{};
        float rs = 0.0f;
        if (has_next) {
            ap0 += 64; ap1 += 64; wp0 += 1024; wp1 += 1024;
            ra0 = *(i8pf_g4u)ap0;
            ra1 = *(i8pf_g4u)ap1;
            rw0 = *(i8pf_g4u)wp0;
            rw1 = *(i8pf_g4u)wp1;
            if (((kt + 1) % TPG) == 0 && tid < 128) rs = sp[(kt + 1) / TPG];
        }
        const bool is_last = ((kt % TPG) == TPG - 1);
        i8pf_v2u rws0{}, rws1{};
        if (is_last) {
            const int g = kt / TPG;
            rws0 = *(i8pf_g2u)(wsp0 + (size_t)g * 16);
            rws1 = *(i8pf_g2u)(wsp1 + (size_t)g * 16);
        }

        auto dot_4x4_init = [&](const r2d_u32x4& a, const r2d_u32x4& w, int moff, int noff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[moff + im][noff + in] = r2d_sdot4_3op_zero((int)a[im], (int)w[in]);
        };
        auto dot_4x4 = [&](const r2d_u32x4& a, const r2d_u32x4& w, int moff, int noff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[moff + im][noff + in] = r2d_sdot4((int)a[im], (int)w[in], tmp[moff + im][noff + in]);
        };

        const bool is_first = ((kt % TPG) == 0);
        if (is_first) {
            const uint32_t* pa0 = &sA[buf][0][a_col0];
            const uint32_t* pa1 = &sA[buf][0][a_col1];
            const uint32_t* pw0 = &sW[buf][0][w_col0];
            const uint32_t* pw1 = &sW[buf][0][w_col1];
            const r2d_u32x4 w0_0 = *(const r2d_u32x4*)(pw0);
            const r2d_u32x4 w1_0 = *(const r2d_u32x4*)(pw1);
            const r2d_u32x4 w0_1 = *(const r2d_u32x4*)(pw0 + 128);
            const r2d_u32x4 w1_1 = *(const r2d_u32x4*)(pw1 + 128);
            {
                const r2d_u32x4 a0 = *(const r2d_u32x4*)(pa0);
                dot_4x4_init(a0, w0_0, 0, 0);
                dot_4x4_init(a0, w1_0, 0, 4);
            }
            {
                const r2d_u32x4 a1 = *(const r2d_u32x4*)(pa1);
                dot_4x4_init(a1, w0_0, 4, 0);
                dot_4x4_init(a1, w1_0, 4, 4);
            }
            {
                const r2d_u32x4 a0 = *(const r2d_u32x4*)(pa0 + 128);
                dot_4x4(a0, w0_1, 0, 0);
                dot_4x4(a0, w1_1, 0, 4);
            }
            {
                const r2d_u32x4 a1 = *(const r2d_u32x4*)(pa1 + 128);
                dot_4x4(a1, w0_1, 4, 0);
                dot_4x4(a1, w1_1, 4, 4);
            }
        }
#pragma unroll 1
        for (int kg = 0; kg < 4; ++kg) {
            const uint32_t* pa0 = &sA[buf][kg * 4][a_col0 ^ (kg << 3)];
            const uint32_t* pa1 = &sA[buf][kg * 4][a_col1 ^ (kg << 3)];
            const uint32_t* pw0 = &sW[buf][kg * 4][w_col0 ^ ((kg >> 1) << 4)];
            const uint32_t* pw1 = &sW[buf][kg * 4][w_col1 ^ ((kg >> 1) << 4)];
            const int t0 = (kg == 0 && is_first) ? 2 : 0;
#pragma unroll 1
            for (int t = t0; t < 4; t += 2) {
                const r2d_u32x4 w0_0 = *(const r2d_u32x4*)(pw0 + t * 128);
                const r2d_u32x4 w1_0 = *(const r2d_u32x4*)(pw1 + t * 128);
                const r2d_u32x4 w0_1 = *(const r2d_u32x4*)(pw0 + (t + 1) * 128);
                const r2d_u32x4 w1_1 = *(const r2d_u32x4*)(pw1 + (t + 1) * 128);
                {
                    const r2d_u32x4 a0 = *(const r2d_u32x4*)(pa0 + t * 128);
                    dot_4x4(a0, w0_0, 0, 0);
                    dot_4x4(a0, w1_0, 0, 4);
                }
                {
                    const r2d_u32x4 a1 = *(const r2d_u32x4*)(pa1 + t * 128);
                    dot_4x4(a1, w0_0, 4, 0);
                    dot_4x4(a1, w1_0, 4, 4);
                }
                {
                    const r2d_u32x4 a0 = *(const r2d_u32x4*)(pa0 + (t + 1) * 128);
                    dot_4x4(a0, w0_1, 0, 0);
                    dot_4x4(a0, w1_1, 0, 4);
                }
                {
                    const r2d_u32x4 a1 = *(const r2d_u32x4*)(pa1 + (t + 1) * 128);
                    dot_4x4(a1, w0_1, 4, 0);
                    dot_4x4(a1, w1_1, 4, 4);
                }
            }
        }

        if (is_last) {
            const int g = kt / TPG;
            float ws[8];
            ws[0] = __uint_as_float(rws0[0] << 16);
            ws[1] = __uint_as_float(rws0[0] & 0xFFFF0000u);
            ws[2] = __uint_as_float(rws0[1] << 16);
            ws[3] = __uint_as_float(rws0[1] & 0xFFFF0000u);
            ws[4] = __uint_as_float(rws1[0] << 16);
            ws[5] = __uint_as_float(rws1[0] & 0xFFFF0000u);
            ws[6] = __uint_as_float(rws1[1] << 16);
            ws[7] = __uint_as_float(rws1[1] & 0xFFFF0000u);
#pragma unroll
            for (int im = 0; im < 8; ++im) {
                const int sidx = (im < 4) ? (a_col0 + im) : (a_col1 + (im - 4));
                const float as = sS[g & 1][sidx];
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    acc[im][in] = fmaf((float)tmp[im][in], as * ws[in], acc[im][in]);
                }
            }
        }

        if (has_next) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                sA[nxt][asw_row + t][asw_col0] = ra0[t];
                sA[nxt][asw_row + t][asw_col1] = ra1[t];
            }
            sW[nxt][wk0 + 0][wn0] = rw0[0]; sW[nxt][wk0 + 1][wn0] = rw0[1];
            sW[nxt][wk0 + 4][wn0] = rw0[2]; sW[nxt][wk0 + 5][wn0] = rw0[3];
            sW[nxt][wk1 + 0][wn1] = rw1[0]; sW[nxt][wk1 + 1][wn1] = rw1[1];
            sW[nxt][wk1 + 4][wn1] = rw1[2]; sW[nxt][wk1 + 5][wn1] = rw1[3];
            if (((kt + 1) % TPG) == 0 && tid < 128) sS[((kt + 1) / TPG) & 1][tid] = rs;
            lds_barrier();
        }
    }

    const int mbase0 = m0 + a_col0, mbase1 = m0 + a_col1;
    const int ncol0 = n0 + w_col0, ncol1 = ncol0 + 16;
    if (m0 + wm * 64 + 64 <= M) {
#pragma unroll
        for (int im = 0; im < 8; ++im) {
            const int m = (im < 4) ? (mbase0 + im) : (mbase1 + (im - 4));
            __hip_bfloat16* rp = C + (size_t)m * c_ld;
            *(i8pf_g2uw)(rp + ncol0) = i8pf_v2u{ bf16x2_rne_nan(acc[im][0], acc[im][1]),
                                                 bf16x2_rne_nan(acc[im][2], acc[im][3]) };
            *(i8pf_g2uw)(rp + ncol1) = i8pf_v2u{ bf16x2_rne_nan(acc[im][4], acc[im][5]),
                                                 bf16x2_rne_nan(acc[im][6], acc[im][7]) };
        }
    } else {
#pragma unroll
        for (int im = 0; im < 8; ++im) {
            const int m = (im < 4) ? (mbase0 + im) : (mbase1 + (im - 4));
            if (m < M) {
                __hip_bfloat16* rp = C + (size_t)m * c_ld;
                *(i8pf_g2uw)(rp + ncol0) = i8pf_v2u{ bf16x2_rne_nan(acc[im][0], acc[im][1]),
                                                     bf16x2_rne_nan(acc[im][2], acc[im][3]) };
                *(i8pf_g2uw)(rp + ncol1) = i8pf_v2u{ bf16x2_rne_nan(acc[im][4], acc[im][5]),
                                                     bf16x2_rne_nan(acc[im][6], acc[im][7]) };
            }
        }
    }
}

/* Narrow 64x64x64 double-buffered tile (128 threads, 2x2 waves, 4x8 thread tile, 7w/SIMD, 16.5 KB LDS). */
template <int SB>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void r2d_gemm_i8a8_pf_dot4_64_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld) {
    constexpr int TPG = SB / 64;
    __shared__ __attribute__((aligned(16))) uint32_t sA[2][16][64];
    __shared__ __attribute__((aligned(16))) uint32_t sW[2][16][64];
    __shared__ float sS[2][64];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 1, wn = wave & 1;
    const int lm = lane >> 2, ln = lane & 3;

    int m0, n0;
    fp8_tiled_origin(64, 64, &m0, &n0);

    const int ar0 = tid >> 2, ag = tid & 3;
    const int agr0 = m0 + ar0 < M ? m0 + ar0 : M - 1;
    const int agr1 = m0 + ar0 + 32 < M ? m0 + ar0 + 32 : M - 1;
    const uint8_t* ap0 = A + (size_t)agr0 * a_ld + ag * 16;
    const long a_step32 = (long)(agr1 - agr0) * a_ld;
    const int asw0 = ar0 ^ (ag << 3);

    const int wc0 = tid, wt0 = wc0 >> 6, wo0 = (wc0 & 63) * 16;
    const int wc1 = tid + 128, wt1 = wc1 >> 6, wo1 = (wc1 & 63) * 16;
    const uint8_t* wp0 = W + (size_t)((n0 >> 4) + wt0) * (size_t)(K >> 6) * 1024 + wo0;
    const uint8_t* wp1 = W + (size_t)((n0 >> 4) + wt1) * (size_t)(K >> 6) * 1024 + wo1;

    const int wh0 = wo0 >> 9, wrow0 = (wo0 >> 5) & 15, wf0 = (wo0 & 31) >> 3;
    const int wh1 = wo1 >> 9, wrow1 = (wo1 >> 5) & 15, wf1 = (wo1 & 31) >> 3;
    const int wn0 = (wt0 * 16 + wrow0) ^ ((wf0 >> 1) << 4), wk0 = wf0 * 4 + wh0 * 2;
    const int wn1 = (wt1 * 16 + wrow1) ^ ((wf1 >> 1) << 4), wk1 = wf1 * 4 + wh1 * 2;

    const float* sp = Ascale + (size_t)(tid < 64 ? (m0 + tid < M ? m0 + tid : M - 1) : 0) * sa_ld;
    const int nkb = K / SB;
    const uint16_t* wsp0 = Ws + (size_t)((n0 >> 4) + wn * 2) * (size_t)nkb * 16 + ln * 4;
    const uint16_t* wsp1 = wsp0 + (size_t)nkb * 16;

    float acc[4][8];
    int tmp[4][8];
#pragma unroll
    for (int im = 0; im < 4; ++im) {
#pragma unroll
        for (int in = 0; in < 8; ++in) {
            acc[im][in] = 0.0f;
            tmp[im][in] = 0;
        }
    }

    r2d_u32x4 ra0 = *(i8pf_g4u)ap0;
    r2d_u32x4 ra1 = *(i8pf_g4u)(ap0 + a_step32);
    r2d_u32x4 rw0 = *(i8pf_g4u)wp0;
    r2d_u32x4 rw1 = *(i8pf_g4u)wp1;
    float rs = (tid < 64) ? sp[0] : 0.0f;

    const int a_col0 = wm * 32 + lm * 4;
    const int w_col0 = wn * 32 + ln * 4;
    const int w_col1 = w_col0 + 16;

    const int nk = K / 64;
    if (nk > 0) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            sA[0][ag * 4 + t][asw0] = ra0[t];
            sA[0][ag * 4 + t][asw0 + 32] = ra1[t];
        }
        sW[0][wk0 + 0][wn0] = rw0[0]; sW[0][wk0 + 1][wn0] = rw0[1];
        sW[0][wk0 + 4][wn0] = rw0[2]; sW[0][wk0 + 5][wn0] = rw0[3];
        sW[0][wk1 + 0][wn1] = rw1[0]; sW[0][wk1 + 1][wn1] = rw1[1];
        sW[0][wk1 + 4][wn1] = rw1[2]; sW[0][wk1 + 5][wn1] = rw1[3];
        if (tid < 64) sS[0][tid] = rs;
        lds_barrier();
        if (nk > 1) {
            ap0 += 64;
            wp0 += 1024; wp1 += 1024;
            ra0 = *(i8pf_g4u)ap0;
            ra1 = *(i8pf_g4u)(ap0 + a_step32);
            rw0 = *(i8pf_g4u)wp0;
            rw1 = *(i8pf_g4u)wp1;
            if ((1 % TPG) == 0 && tid < 64) rs = sp[1 / TPG];
        }
    }

    for (int kt = 0; kt < nk; ++kt) {
        const int buf = kt & 1, nxt = buf ^ 1, sbuf = (kt / TPG) & 1;
        const bool is_first = ((kt % TPG) == 0);
        const bool is_last = ((kt % TPG) == TPG - 1);
        i8pf_v2u rws0{}, rws1{};
        if (is_last) {
            const int g = kt / TPG;
            rws0 = *(i8pf_g2u)(wsp0 + (size_t)g * 16);
            rws1 = *(i8pf_g2u)(wsp1 + (size_t)g * 16);
        }

        auto dot_4x4_init = [&](const r2d_u32x4& a4, const r2d_u32x4& w, int coff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[im][coff + in] = r2d_sdot4_3op_zero((int)a4[im], (int)w[in]);
        };
        auto dot_4x4 = [&](const r2d_u32x4& a4, const r2d_u32x4& w, int coff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[im][coff + in] = r2d_sdot4((int)a4[im], (int)w[in], tmp[im][coff + in]);
        };

        if (is_first) {
            const uint32_t* pa  = &sA[buf][0][a_col0];
            const uint32_t* pw0 = &sW[buf][0][w_col0];
            const uint32_t* pw1 = &sW[buf][0][w_col1];
            const r2d_u32x4 w0_0 = *(const r2d_u32x4*)(pw0);
            const r2d_u32x4 w1_0 = *(const r2d_u32x4*)(pw1);
            const r2d_u32x4 w0_1 = *(const r2d_u32x4*)(pw0 + 64);
            const r2d_u32x4 w1_1 = *(const r2d_u32x4*)(pw1 + 64);
            {
                const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa);
                dot_4x4_init(a4, w0_0, 0);
                dot_4x4_init(a4, w1_0, 4);
            }
            {
                const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa + 64);
                dot_4x4(a4, w0_1, 0);
                dot_4x4(a4, w1_1, 4);
            }
        }
#pragma unroll 1
        for (int kg = 0; kg < 4; ++kg) {
            const uint32_t* pa  = &sA[buf][kg * 4][a_col0 ^ (kg << 3)];
            const uint32_t* pw0 = &sW[buf][kg * 4][w_col0 ^ ((kg >> 1) << 4)];
            const uint32_t* pw1 = &sW[buf][kg * 4][w_col1 ^ ((kg >> 1) << 4)];
            const int t0 = (kg == 0 && is_first) ? 2 : 0;
#pragma unroll 1
            for (int t = t0; t < 4; t += 2) {
                const r2d_u32x4 w0_0 = *(const r2d_u32x4*)(pw0 + t * 64);
                const r2d_u32x4 w1_0 = *(const r2d_u32x4*)(pw1 + t * 64);
                const r2d_u32x4 w0_1 = *(const r2d_u32x4*)(pw0 + (t + 1) * 64);
                const r2d_u32x4 w1_1 = *(const r2d_u32x4*)(pw1 + (t + 1) * 64);
                {
                    const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa + t * 64);
                    dot_4x4(a4, w0_0, 0);
                    dot_4x4(a4, w1_0, 4);
                }
                {
                    const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa + (t + 1) * 64);
                    dot_4x4(a4, w0_1, 0);
                    dot_4x4(a4, w1_1, 4);
                }
            }
        }

        if (is_last) {
            float ws[8];
            ws[0] = __uint_as_float(rws0[0] << 16);
            ws[1] = __uint_as_float(rws0[0] & 0xFFFF0000u);
            ws[2] = __uint_as_float(rws0[1] << 16);
            ws[3] = __uint_as_float(rws0[1] & 0xFFFF0000u);
            ws[4] = __uint_as_float(rws1[0] << 16);
            ws[5] = __uint_as_float(rws1[0] & 0xFFFF0000u);
            ws[6] = __uint_as_float(rws1[1] << 16);
            ws[7] = __uint_as_float(rws1[1] & 0xFFFF0000u);
#pragma unroll
            for (int im = 0; im < 4; ++im) {
                const float as = sS[sbuf][a_col0 + im];
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    acc[im][in] = fmaf((float)tmp[im][in], as * ws[in], acc[im][in]);
                }
            }
        }

        if (kt + 1 < nk) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                sA[nxt][ag * 4 + t][asw0] = ra0[t];
                sA[nxt][ag * 4 + t][asw0 + 32] = ra1[t];
            }
            sW[nxt][wk0 + 0][wn0] = rw0[0]; sW[nxt][wk0 + 1][wn0] = rw0[1];
            sW[nxt][wk0 + 4][wn0] = rw0[2]; sW[nxt][wk0 + 5][wn0] = rw0[3];
            sW[nxt][wk1 + 0][wn1] = rw1[0]; sW[nxt][wk1 + 1][wn1] = rw1[1];
            sW[nxt][wk1 + 4][wn1] = rw1[2]; sW[nxt][wk1 + 5][wn1] = rw1[3];
            if (((kt + 1) % TPG) == 0 && tid < 64) sS[((kt + 1) / TPG) & 1][tid] = rs;
            lds_barrier();
            if (kt + 2 < nk) {
                ap0 += 64;
                wp0 += 1024; wp1 += 1024;
                ra0 = *(i8pf_g4u)ap0;
                ra1 = *(i8pf_g4u)(ap0 + a_step32);
                rw0 = *(i8pf_g4u)wp0;
                rw1 = *(i8pf_g4u)wp1;
                if (((kt + 2) % TPG) == 0 && tid < 64) rs = sp[(kt + 2) / TPG];
            }
        }
    }

    const int mbase = m0 + wm * 32 + lm * 4;
    const int ncol0 = n0 + wn * 32 + ln * 4;
    const int ncol1 = ncol0 + 16;
    if (m0 + wm * 32 + 32 <= M) {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            __hip_bfloat16* rp = C + (size_t)(mbase + im) * c_ld;
            *(i8pf_g2uw)(rp + ncol0) = i8pf_v2u{ bf16x2_rne_nan(acc[im][0], acc[im][1]),
                                                 bf16x2_rne_nan(acc[im][2], acc[im][3]) };
            *(i8pf_g2uw)(rp + ncol1) = i8pf_v2u{ bf16x2_rne_nan(acc[im][4], acc[im][5]),
                                                 bf16x2_rne_nan(acc[im][6], acc[im][7]) };
        }
    } else {
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            const int m = mbase + im;
            if (m < M) {
                __hip_bfloat16* rp = C + (size_t)m * c_ld;
                *(i8pf_g2uw)(rp + ncol0) = i8pf_v2u{ bf16x2_rne_nan(acc[im][0], acc[im][1]),
                                                     bf16x2_rne_nan(acc[im][2], acc[im][3]) };
                *(i8pf_g2uw)(rp + ncol1) = i8pf_v2u{ bf16x2_rne_nan(acc[im][4], acc[im][5]),
                                                     bf16x2_rne_nan(acc[im][6], acc[im][7]) };
            }
        }
    }
}

/* Non-DPP v_dot4c_i32_i8 small/medium-M kernel (BM in {16,32,64}, BN in {16,32}, SK=1).
 * Bit-identical to r2d_gemm_i8a8_pf_dot4_kernel; eliminates M=9..16 emulated WMMA and
 * M=17..64 CU starvation on narrow/medium N. */
template <int BM, int BN, int SB, class CH>
__global__ __launch_bounds__((BM / 16) * (BN / 16) * 32)
void r2d_gemm_i8a8_sm_dot4_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        __hip_bfloat16* __restrict__ C, int M, int K, int N, int a_ld, int sa_ld, int c_ld) {
    if constexpr (CH::on) r2d_chain_wait();
    constexpr int TPG = SB / 64;
    constexpr int NW_M = BM / 16;
    constexpr int NW_N = BN / 16;
    constexpr int NT = NW_M * NW_N * 32;
    constexpr int A_ITERS = (BM * 4) / NT;
    constexpr int W_TOTAL = (BN / 16) * 64;
    constexpr int W_ITERS = W_TOTAL >= NT ? (W_TOTAL / NT) : 1;

    __shared__ __attribute__((aligned(16))) uint32_t sA[16][BM];
    __shared__ __attribute__((aligned(16))) uint32_t sW[16][BN];
    __shared__ float sS[BM];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = (NW_N == 2) ? (wave >> 1) : wave;
    const int wn = (NW_N == 2) ? (wave & 1) : 0;
    const int lm = lane >> 3, ln = lane & 7;
    const int m0 = (int)blockIdx.y * BM;
    const int n0 = (int)blockIdx.x * BN;

    const uint8_t* ap[A_ITERS];
    int ag[A_ITERS], asw[A_ITERS];
    r2d_u32x4 ra[A_ITERS];
#pragma unroll
    for (int ia = 0; ia < A_ITERS; ++ia) {
        const int idx = tid + ia * NT;
        const int ar = idx >> 2;
        ag[ia] = idx & 3;
        const int agr = m0 + ar < M ? m0 + ar : M - 1;
        ap[ia] = A + (size_t)agr * a_ld + ag[ia] * 16;
        asw[ia] = ar ^ ((ag[ia] & 1) << 3);
        ra[ia] = *(i8pf_g4u)ap[ia];
    }

    const bool w_do = (NT <= W_TOTAL) || (tid < W_TOTAL);
    const uint8_t* wp[W_ITERS];
    int wk[W_ITERS], wn_idx[W_ITERS];
    r2d_u32x4 rw[W_ITERS];
#pragma unroll
    for (int iw = 0; iw < W_ITERS; ++iw) {
        if (w_do) {
            const int wc = tid + iw * NT;
            const int wt = wc >> 6, wo = (wc & 63) * 16;
            wp[iw] = W + (size_t)((n0 >> 4) + wt) * (size_t)(K >> 6) * 1024 + wo;
            const int wh = wo >> 9, wrow = (wo >> 5) & 15, wf = (wo & 31) >> 3;
            wk[iw] = wf * 4 + wh * 2;
            wn_idx[iw] = (BN == 32) ? ((wt * 16 + wrow) ^ ((wf >> 1) << 4)) : wrow;
            rw[iw] = *(i8pf_g4u)wp[iw];
        }
    }

    const float* sp = Ascale + (size_t)(tid < BM ? (m0 + tid < M ? m0 + tid : M - 1) : 0) * sa_ld;
    float rs = (tid < BM) ? sp[0] : 0.0f;
    const int nkb = K / SB;
    const uint16_t* wsp = Ws + (size_t)((n0 >> 4) + wn) * (size_t)nkb * 16 + ln * 2;
    uint16_t rws0 = wsp[0], rws1 = wsp[1];

    float acc[4][2];
    int tmp[4][2];
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        acc[im][0] = 0.0f; acc[im][1] = 0.0f;
        tmp[im][0] = 0;    tmp[im][1] = 0;
    }

    const int a_base = wm * 16 + lm * 4;
    const int w_base = wn * 16 + ln * 2;
    const int nk = K / 64;
    for (int kt = 0; kt < nk; ++kt) {
        lds_barrier();
#pragma unroll
        for (int ia = 0; ia < A_ITERS; ++ia) {
#pragma unroll
            for (int t = 0; t < 4; ++t)
                sA[ag[ia] * 4 + t][asw[ia]] = ra[ia][t];
        }
        if (w_do) {
#pragma unroll
            for (int iw = 0; iw < W_ITERS; ++iw) {
                sW[wk[iw] + 0][wn_idx[iw]] = rw[iw][0];
                sW[wk[iw] + 1][wn_idx[iw]] = rw[iw][1];
                sW[wk[iw] + 4][wn_idx[iw]] = rw[iw][2];
                sW[wk[iw] + 5][wn_idx[iw]] = rw[iw][3];
            }
        }
        if ((kt % TPG) == 0 && tid < BM) sS[tid] = rs;
        lds_barrier();

        if (kt + 1 < nk) {
#pragma unroll
            for (int ia = 0; ia < A_ITERS; ++ia) {
                ap[ia] += 64;
                ra[ia] = *(i8pf_g4u)ap[ia];
            }
            if (w_do) {
#pragma unroll
                for (int iw = 0; iw < W_ITERS; ++iw) {
                    wp[iw] += 1024;
                    rw[iw] = *(i8pf_g4u)wp[iw];
                }
            }
            if (((kt + 1) % TPG) == 0 && tid < BM) rs = sp[(kt + 1) / TPG];
        }

#pragma unroll 1
        for (int kg = 0; kg < 4; ++kg) {
            const uint32_t* pa = &sA[kg * 4][a_base ^ ((kg & 1) << 3)];
            const uint32_t* pw = &sW[kg * 4][(BN == 32) ? (w_base ^ ((kg >> 1) << 4)) : w_base];
#pragma unroll 2
            for (int t = 0; t < 4; ++t) {
                const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa + t * BM);
                const i8pf_v2u  w2 = *(const i8pf_v2u*)(pw + t * BN);
#pragma unroll
                for (int im = 0; im < 4; ++im) {
                    tmp[im][0] = r2d_sdot4((int)a4[im], (int)w2[0], tmp[im][0]);
                    tmp[im][1] = r2d_sdot4((int)a4[im], (int)w2[1], tmp[im][1]);
                }
            }
        }

        if ((kt % TPG) == TPG - 1) {
            const float ws0 = __uint_as_float((uint32_t)rws0 << 16);
            const float ws1 = __uint_as_float((uint32_t)rws1 << 16);
            if (kt + 1 < nk) {
                const int gnext = (kt + 1) / TPG;
                rws0 = wsp[(size_t)gnext * 16];
                rws1 = wsp[(size_t)gnext * 16 + 1];
            }
#pragma unroll
            for (int im = 0; im < 4; ++im) {
                const float as = sS[a_base + im];
                acc[im][0] = fmaf((float)tmp[im][0], as * ws0, acc[im][0]);
                acc[im][1] = fmaf((float)tmp[im][1], as * ws1, acc[im][1]);
                tmp[im][0] = 0;
                tmp[im][1] = 0;
            }
        }
    }

    const int mbase = m0 + wm * 16 + lm * 4;
    const int ncol = n0 + wn * 16 + ln * 2;
    const bool vec_c = ((c_ld & 1) == 0) && (((uintptr_t)C & 3u) == 0);
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        const int m = mbase + im;
        if (m < M) {
            const uint32_t pk = bf16x2_rne_nan(acc[im][0], acc[im][1]);
            if (vec_c) {
                *(uint32_t*)(C + (size_t)m * c_ld + ncol) = pk;
            } else {
                uint16_t* cp = (uint16_t*)(C + (size_t)m * c_ld + ncol);
                cp[0] = (uint16_t)(pk & 0xFFFFu);
                cp[1] = (uint16_t)(pk >> 16);
            }
        }
    }
    if constexpr (CH::on) r2d_chain_done();
}

/* `sb`: the scale group along K, 128 or IQ8R's 256 (gemm_iq8r_tiled). */
static int i8_tiled(long a, long ascale, long wq, long ws, long c, int M, int K, int N, int a_ld,
                    int sa_ld, long stream, int sb) {
    if (sb != 128 && sb != 256) return -1;
    if (M <= R2D_GEMM_FP8_MAX_M || (N % 128) || K < sb || (K % sb))
        return i8_gemm(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, N, 1, (hipStream_t)stream, sb);
    /* Past one 64-row band, the non-DPP v_dot4c_i32_i8 tiled prefill kernel: same bytes. */
    if (a_ld <= 0) a_ld = K;
    if (sa_ld <= 0) sa_ld = K / sb;
    auto A = (const uint8_t*)a; auto As = (const float*)ascale;
    auto W = (const uint8_t*)wq; auto Ws = (const uint16_t*)ws;
    auto C = (__hip_bfloat16*)c;
    hipStream_t st = (hipStream_t)stream;
    const int g128 = (N / 128) * ((M + 127) / 128);
    if (M >= 128 && g128 >= 32 && !(g128 > 72 && g128 <= 80 && K <= 1536)) {
        const dim3 grid128((unsigned)(N / 128), (unsigned)((M + 127) / 128));
        if (sb == 256) {
            hipLaunchKernelGGL((r2d_gemm_i8a8_pf_dot4_128_kernel<256>), grid128, dim3(256), 0, st,
                               A, As, W, Ws, C, M, K, N, a_ld, sa_ld, N);
        } else {
            hipLaunchKernelGGL((r2d_gemm_i8a8_pf_dot4_128_kernel<128>), grid128, dim3(256), 0, st,
                               A, As, W, Ws, C, M, K, N, a_ld, sa_ld, N);
        }
    } else if ((N <= 512 && ((N / 128) * ((M + 63) / 64)) < 128) || (g128 > 72 && g128 <= 80 && K <= 1536)) {
        const dim3 grid64((unsigned)(N / 64), (unsigned)((M + 63) / 64));
        if (sb == 256) {
            hipLaunchKernelGGL((r2d_gemm_i8a8_pf_dot4_64_kernel<256>), grid64, dim3(128), 0, st,
                               A, As, W, Ws, C, M, K, N, a_ld, sa_ld, N);
        } else {
            hipLaunchKernelGGL((r2d_gemm_i8a8_pf_dot4_64_kernel<128>), grid64, dim3(128), 0, st,
                               A, As, W, Ws, C, M, K, N, a_ld, sa_ld, N);
        }
    } else {
        const dim3 grid((unsigned)(N / 128), (unsigned)((M + 63) / 64));
        if (sb == 256) {
            hipLaunchKernelGGL((r2d_gemm_i8a8_pf_dot4_kernel<256>), grid, dim3(256), 0, st,
                               A, As, W, Ws, C, M, K, N, a_ld, sa_ld, N);
        } else {
            hipLaunchKernelGGL((r2d_gemm_i8a8_pf_dot4_kernel<128>), grid, dim3(256), 0, st,
                               A, As, W, Ws, C, M, K, N, a_ld, sa_ld, N);
        }
    }
    return hipGetLastError() == hipSuccess ? 0 : -5;
}

int r2d_gemm_i8a8_tiled(long a, long ascale, long wq, long ws, long c,
                         int M, int K, int N, int a_ld, int sa_ld, int w_ld, int sw_ld,
                         long stream) {
    (void)w_ld; (void)sw_ld;
    return i8_tiled(a, ascale, wq, ws, c, M, K, N, a_ld, sa_ld, stream, 128);
}

/* ---- the gated narrow row (gemm_fp8a8_gated_nt_m16) ----------------------------------------
 *
 * The narrow GEMM with gated_quant_fp8's epilogue folded in, byte-identical to the pair: the
 * accumulators round to bf16 first (as the GEMM's store does), silu(gate) * up is taken over
 * those rounded values and rounded again (as the quantiser's pass does), and the group's amax
 * closes over the block's eight column tiles in LDS. One K loop serves both halves -- the
 * activation fragment is shared, the weight fragment read twice -- so the accumulation order
 * per element is the ungated kernel's own. No split-K: the shim refuses the grids the split
 * law would split, as libr4d's entry point does. */
template <int MT>
__global__ __launch_bounds__(512) void r2d_gemm_fp8a8_gated_kernel(
        const uint8_t* __restrict__ A, const float* __restrict__ Ascale,
        const uint8_t* __restrict__ W, const uint16_t* __restrict__ Ws,
        uint8_t* __restrict__ Q, float* __restrict__ Qs, uint16_t* __restrict__ Y,
        int M, int K, int N, int a_ld, int sa_ld, int sw_ld, int q_ld, int s_ld, int y_ld) {
    R2D_DYN_LDS(float, red);                     // [16 waves][32 lanes][8] products, a tile at a time
    const int lane = threadIdx.x & (WAVE - 1), wave = threadIdx.x / WAVE;
    const int slot = lane & 15;
    const int nout = N / 2;
    const int n = (int)blockIdx.x * 256 + wave * 16 + slot;
    const bool nlive = n < nout;
    const int ns = nlive ? n : 0;

    const int ngroups = K / 128;
    const uint16_t* Sg = Ws + (size_t)(ns / 128) * sw_ld;
    const uint16_t* Su = Ws + (size_t)((ns + nout) / 128) * sw_ld;
    const uint8_t* Ap[MT];
    int mrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int m = blockIdx.y * (MT * 16) + t * 16 + slot;
        mrow[t] = m < M ? m : M - 1;
        Ap[t] = A + (size_t)mrow[t] * a_ld;
    }

    v8f accg[MT], accu[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) accg[t] = accu[t] = (v8f)0.f;

    for (int g = 0; g < ngroups; ++g) {
        const int k0 = g * 128;
        const float wsg = nlive ? __uint_as_float((uint32_t)Sg[g] << 16) : 0.f;
        const float wsu = nlive ? __uint_as_float((uint32_t)Su[g] << 16) : 0.f;
        v8f tmpg[MT], tmpu[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) tmpg[t] = tmpu[t] = (v8f)0.f;
        /* As in the ungated kernel: a full unroll hoists every step's loads and spills from MT 3. */
        constexpr int KU = MT <= 2 ? 8 : 2;
#pragma unroll KU
        for (int u = 0; u < 8; ++u) {
            const int kabs = k0 + u * 16;
            const size_t wbase = ((size_t)(kabs >> 6)) * 1024 + slot * 32 + ((kabs >> 4) & 3) * 8;
            uint32_t wd[4];
            const uint8_t* chg = W + ((size_t)(ns >> 4) * (K >> 6)) * 1024 + wbase;
            *(uint2*)&wd[0] = *(const uint2*)chg;
            *(uint2*)&wd[2] = *(const uint2*)(chg + 16 * 32);
            const v16bf bfg = deq16_e4m3(wd);
            const uint8_t* chu = W + ((size_t)((ns + nout) >> 4) * (K >> 6)) * 1024 + wbase;
            *(uint2*)&wd[0] = *(const uint2*)chu;
            *(uint2*)&wd[2] = *(const uint2*)(chu + 16 * 32);
            const v16bf bfu = deq16_e4m3(wd);
            v16bf af[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int4v av = *(const int4v*)(Ap[t] + k0 + u * 16);
                af[t] = deq16_exact((const uint32_t*)&av);
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                tmpg[t] = r2d::mma(af[t], bfg, tmpg[t]);
                tmpu[t] = r2d::mma(af[t], bfu, tmpu[t]);
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                int mr = blockIdx.y * (MT * 16) + t * 16 + 2 * e + (lane >> 4);
                mr = mr < M ? mr : M - 1;
                const float as = Ascale[(size_t)mr * sa_ld + g];
                accg[t][e] = fmaf(tmpg[t][e], as * wsg * R2D_FP8_FIX, accg[t][e]);
                accu[t][e] = fmaf(tmpu[t][e], as * wsu * R2D_FP8_FIX, accu[t][e]);
            }
    }

    /* No early return here: the epilogue's __syncthreads needs every wave, live or not. */
    const int gkb = s_ld;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        /* The quantiser over the bf16-rounded product, per (row, 128 columns). */
        float v[8];
        uint16_t h[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float gv = (float)(__hip_bfloat16)accg[t][e];
            const float uv = (float)(__hip_bfloat16)accu[t][e];
            const uint16_t hb = f32_to_bf16(gv / (1.0f + __expf(-gv)) * uv);
            h[e] = hb;
            v[e] = bf16_to_f32(hb);
        }
        float* mine = red + ((size_t)wave * WAVE + lane) * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) mine[e] = v[e];
        __syncthreads();
        const int gw = (wave / 8) * 8;                 // the eight column tiles of this group
        const int half = lane >> 4;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float amax = 0.f;
#pragma unroll
            for (int w2 = 0; w2 < 8; ++w2)
#pragma unroll
                for (int s2 = 0; s2 < 16; ++s2)
                    amax = fmaxf(amax, fabsf(red[((size_t)(gw + w2) * WAVE + s2 + 16 * half) * 8 + e]));
            const float sc = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
            const int m = blockIdx.y * (MT * 16) + t * 16 + 2 * e + half;
            if (nlive && m < M) {
                if (slot == 0)
                    Qs[(size_t)m * gkb + (int)blockIdx.x * 2 + wave / 8] = sc;
                Q[(size_t)m * q_ld + n] = (uint8_t)r2d_fp8::f32_to_e4m3(
                    fminf(fmaxf(v[e] * (1.0f / sc), -448.0f), 448.0f));
                if (Y) Y[(size_t)m * y_ld + n] = h[e];
            }
        }
        __syncthreads();
    }
}

// ============================================================== the plugin ABI entry points

extern "C" int r2d_rad_gemm_fp8a8_m16(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if (g.M > R2D_GEMM_FP8_MAX_M) return R2D_NO(RAD_E_SHAPE);
    if ((g.K % 128) || (g.N % 16)) return R2D_NO(RAD_E_SHAPE);
    rc = fp8_nt_m16(r2d_addr(g.a), r2d_addr(g.ascale), r2d_addr(g.b), r2d_addr(g.bscale),
                    r2d_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                    (int)g.w_ld, (int)g.sw_ld, (long)(uintptr_t)a->scratch, a->scratch_bytes,
                    (long)(uintptr_t)s, law_sk(a, g.M, g.K, g.N));
    return rc ? R2D_NO(RAD_E_DEVICE) : RAD_OK;
}

extern "C" int64_t r2d_rad_gemm_fp8a8_m16_scratch(const RadArgs* a) {
    /* Declare-time sizing runs with no tensors (core/build/rad_builder.cpp), so the
     * geometry comes from the parameters, as libr4d's hook does. Split-K is in-block
     * (the helper's 0); the bytes asked for are the activation plane's, M*K bf16. */
    const long long M = r2d_geti_or(a, "M", 0), N = r2d_geti_or(a, "N", 0),
                    K = r2d_geti_or(a, "K", 0);
    if (M < 1 || N < 1 || K < 1) return 0;
    if (M > R2D_GEMM_FP8_MAX_M) return 0;
    return r2d_gemm_fp8a8_nt_m16_scratch((int)M, (int)K, (int)N) + M * K * 2;
}

/* The tiled row's scratch: the activation plane, while it fits 256 MiB. Past that (a long
 * prefill band at a wide K) the prefill kernel decodes while staging and the program does not
 * reserve the plane. */
extern "C" int64_t r2d_rad_gemm_fp8a8_tiled_scratch(const RadArgs* a) {
    const long long M = r2d_geti_or(a, "M", 0), K = r2d_geti_or(a, "K", 0);
    if (M < 1 || K < 1) return 0;
    const long long b = M * K * 2;   /* the activation plane */
    return b <= (256ll << 20) ? b : 0;
}

extern "C" int r2d_rad_gemm_fp8a8_tiled(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1);
    if (rc != RAD_OK) return rc;
    if ((g.K % 128) || (g.N % 16)) return R2D_NO(RAD_E_SHAPE);
    rc = fp8_tiled(r2d_addr(g.a), r2d_addr(g.ascale), r2d_addr(g.b), r2d_addr(g.bscale),
                   r2d_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                   (int)g.w_ld, (int)g.sw_ld, (long)(uintptr_t)s, (long)(uintptr_t)a->scratch,
                   a->scratch_bytes);
    return rc ? R2D_NO(RAD_E_DEVICE) : RAD_OK;
}

extern "C" int r2d_rad_gemm_fp8a8_bias_m16(const RadArgs* a, RadStream s) {
    /* gemm_nt_q_bias's operands: fp8_ops's five with the bias at 4 and C at 5 (oGemmNtQBias),
     * and C at its own pitch. Read directly, as libr4d's shim does. */
    const RadTensor *ta = r2d_opt(a, 0), *ts = r2d_opt(a, 1), *tw = r2d_opt(a, 2),
                    *tws = r2d_opt(a, 3), *tb = r2d_opt(a, 4), *ty = r2d_opt(a, 5);
    if (!ta || !ts || !tw || !tws || !tb || !ty) return R2D_NO(RAD_E_INVAL);
    if (ty->rank < 2) return R2D_NO(RAD_E_SHAPE);
    const long long M = ty->shape[0];
    if (M < 1 || M > R2D_GEMM_FP8_MAX_M || r2d_numel(ty) % M) return R2D_NO(RAD_E_SHAPE);
    const long long N = r2d_numel(ty) / M, K = tw->shape[1];
    if (tw->rank != 2 || tw->shape[0] != N) return R2D_NO(RAD_E_SHAPE);
    if ((K % 128) || (N % 16)) return R2D_NO(RAD_E_SHAPE);
    const long long yp = r2d_row_pitch(ty);
    if (yp < N) return R2D_NO(RAD_E_STRIDE);
    const int rc = r2d_gemm_fp8a8_bias_nt_m16(
        r2d_addr(ta), r2d_addr(ts), r2d_addr(tw), r2d_addr(tws), r2d_addr(tb), r2d_addr(ty),
        (int)M, (int)K, (int)N, (int)r2d_row_pitch(ta), (int)r2d_row_pitch(ts),
        (int)r2d_row_pitch(tw), (int)r2d_row_pitch(tws), (int)yp, (long)(uintptr_t)s);
    return rc ? R2D_NO(RAD_E_DEVICE) : RAD_OK;
}

extern "C" int r2d_rad_gemm_i8a8_m16(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1, FP8_OPS_ROW_SCALE);
    if (rc != RAD_OK) return rc;
    if (g.M > R2D_GEMM_FP8_MAX_M) return R2D_NO(RAD_E_SHAPE);
    if ((g.K % g.group) || (g.N % 16)) return R2D_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    rc = i8_nt_m16(r2d_addr(g.a), r2d_addr(g.ascale), r2d_addr(g.b), r2d_addr(g.bscale),
                   r2d_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                   (long)(uintptr_t)s, law_sk(a, g.M, g.K, g.N), (int)g.group,
                   r2d_geti_or(a, "chain", 0) != 0 && g.M <= 64);   /* decode heights */
    return rc ? R2D_NO(RAD_E_DEVICE) : RAD_OK;
}

extern "C" int64_t r2d_rad_gemm_i8a8_m16_scratch(const RadArgs* a) {
    (void)a;
    return 0;   /* split-K is in-block, as in the fp8 kernel; declare-time sizing has
                 * no tensors to read, and libr4d's hook just forwards to its m16 one */
}

extern "C" int r2d_rad_gemm_i8a8_tiled(const RadArgs* a, RadStream s) {
    Fp8Ops g;
    int rc = fp8_ops(a, &g, 1, FP8_OPS_ROW_SCALE);
    if (rc != RAD_OK) return rc;
    if ((g.K % g.group) || (g.N % 16)) return R2D_NO(RAD_E_SHAPE);
    if (g.a->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    rc = i8_tiled(r2d_addr(g.a), r2d_addr(g.ascale), r2d_addr(g.b), r2d_addr(g.bscale),
                  r2d_addr(g.y), (int)g.M, (int)g.K, (int)g.N, (int)g.a_ld, (int)g.sa_ld,
                  (long)(uintptr_t)s, (int)g.group);
    return rc ? R2D_NO(RAD_E_DEVICE) : RAD_OK;
}

/* gemm_i8a8_rb8_tiled / gemm_i8a8_rb32_tiled: the int8 tile at a weight scale constant over 8 or
 * 32 rows. The plane is the per-row one with each row holding its block's value (the same layout
 * hooks), so gemm_i8a8_tiled's launch reads it as it is and computes the same product; libr4d's
 * rows fold one scale a lane or a wave to save registers on gfx1201, which this tile does not
 * need. The row's band (`w_rb`) is checked by selection, not here. */
extern "C" int r2d_rad_gemm_i8a8_rb8_tiled(const RadArgs* a, RadStream s) {
    if (r2d_geti_or(a, "group", 128) != 128) return R2D_NO(RAD_E_SHAPE);
    return r2d_rad_gemm_i8a8_tiled(a, s);
}

extern "C" int r2d_rad_gemm_i8a8_rb32_tiled(const RadArgs* a, RadStream s) {
    if (r2d_geti_or(a, "group", 128) != 128) return R2D_NO(RAD_E_SHAPE);
    return r2d_rad_gemm_i8a8_tiled(a, s);
}

extern "C" int r2d_rad_gemm_fp8a8_gated_m16(const RadArgs* a, RadStream s) {
    /* gemm_nt_q_gated's operands: the narrow GEMM's five, then the quantiser's codes, scales
     * and optional bf16 product (oGemmNtQGated). Read directly, as the bias shim does. */
    const RadTensor *ta = r2d_opt(a, 0), *ts = r2d_opt(a, 1), *tw = r2d_opt(a, 2),
                    *tws = r2d_opt(a, 3), *tq = r2d_opt(a, 4), *tqs = r2d_opt(a, 5),
                    *ty = r2d_opt(a, 6);
    if (!ta || !ts || !tw || !tws || !tq || !tqs) return R2D_NO(RAD_E_INVAL);
    if (ta->dtype != RAD_F8E4M3 || tw->dtype != RAD_F8E4M3 || tq->dtype != RAD_F8E4M3 ||
        ts->dtype != RAD_F32 || tws->dtype != RAD_BF16 || tqs->dtype != RAD_F32 ||
        (ty && ty->dtype != RAD_BF16))
        return R2D_NO(RAD_E_DTYPE);
    const char* dt = r2d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "fp8a8")) return R2D_NO(RAD_E_DTYPE);
    const char* act = r2d_gets(a, "act");
    if (act && *act && std::strcmp(act, "silu")) return R2D_NO(RAD_E_UNSUPPORTED);
    if (r2d_geti_or(a, "group", 128) != 128) return R2D_NO(RAD_E_SHAPE);

    const long long N = r2d_geti_or(a, "N", r2d_dim(tw, 0));
    const long long K = r2d_geti_or(a, "K", r2d_dim(tw, 1));
    if (K < 1) return R2D_NO(RAD_E_SHAPE);
    /* The rows are the activation's; `M` is the band a step may undershoot. */
    const long long M = r2d_numel(ta) / K;
    if (M < 1 || M > R2D_GEMM_FP8_MAX_M || M > r2d_geti_or(a, "M", M)) return R2D_NO(RAD_E_SHAPE);
    if ((K % 256) || (N % 256)) return R2D_NO(RAD_E_SHAPE);
    /* The fold has no partial plane: a grid the split law would split is refused, as at
     * libr4d's entry point. */
    if (fp8_sk((int)M, (int)K, (int)N) != 1) return R2D_NO(RAD_E_SHAPE);
    const int nout = (int)(N / 2);
    if (r2d_numel(tq) < M * nout || r2d_numel(tqs) < M * (nout / 128) ||
        (ty && r2d_numel(ty) < M * nout))
        return R2D_NO(RAD_E_SHAPE);

    /* Past the crossover, the pair this row is byte-identical to, run as such: the tiled GEMM
     * (unsplit, as fp8_sk said above, so its bytes are the narrow kernel's) into the scratch,
     * then gated_quant_fp8 over it. The fold launches nout/256 blocks whatever M is (68 at
     * gate_up's 34816 rows) and spills at MT 3-4; the pair runs at the tile's rate. */
    const long long gu_bytes = M * N * 2;
    if (M > fp8_tiled_min_m() && a->scratch && a->scratch_bytes >= gu_bytes && g_fp8_pin_nt == 0) {
        char* gu = (char*)a->scratch;
        const long adq = a->scratch_bytes >= gu_bytes + M * K * 2 ? (long)(uintptr_t)(gu + gu_bytes) : 0;
        if (fp8_tiled_body(r2d_addr(ta), r2d_addr(ts), r2d_addr(tw), r2d_addr(tws),
                           (long)(uintptr_t)gu, (int)M, (int)K, (int)N, (int)r2d_row_pitch(ta),
                           (int)r2d_row_pitch(ts), (int)r2d_row_pitch(tws), (int)N,
                           (hipStream_t)s, adq))
            return R2D_NO(RAD_E_DEVICE);
        const int e = r2d_gated_quant_fp8((long)(uintptr_t)gu, ty ? r2d_addr(ty) : 0,
                                           r2d_addr(tq), r2d_addr(tqs), (int)M, nout, 0, (int)N,
                                           nout, nout, nout / 128, (long)(uintptr_t)s);
        return e ? R2D_NO(RAD_E_DEVICE) : RAD_OK;
    }

    int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    if (g_fp8_pin_nt && M <= g_fp8_pin_nt * 16) MT = g_fp8_pin_nt;
    const dim3 grid((nout + 255) / 256, (unsigned)((M + MT * 16 - 1) / (MT * 16)));
    const size_t smem = (size_t)16 * WAVE * 8 * sizeof(float);
    auto launch = [&](auto kern) {
        hipLaunchKernelGGL((kern), grid, 512, smem, (hipStream_t)s, 
            (const uint8_t*)r2d_p(ta), (const float*)r2d_p(ts), (const uint8_t*)r2d_p(tw),
            (const uint16_t*)r2d_p(tws), (uint8_t*)r2d_p(tq), (float*)r2d_p(tqs),
            ty ? (uint16_t*)r2d_p(ty) : nullptr, (int)M, (int)K, (int)N,
            (int)r2d_row_pitch(ta), (int)r2d_row_pitch(ts), (int)r2d_row_pitch(tws),
            nout, nout / 128, nout);
    };
    switch (MT) {
        case 1: launch(r2d_gemm_fp8a8_gated_kernel<1>); break;
        case 2: launch(r2d_gemm_fp8a8_gated_kernel<2>); break;
        case 3: launch(r2d_gemm_fp8a8_gated_kernel<3>); break;
        default: launch(r2d_gemm_fp8a8_gated_kernel<4>); break;
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* The gated row's scratch: the gate_up product (bf16 [M, N]) and the activation plane for the
 * tiled pair above, past the crossover. Declare-time sizing has only the parameters. */
extern "C" int64_t r2d_rad_gemm_fp8a8_gated_m16_scratch(const RadArgs* a) {
    const long long M = r2d_geti_or(a, "M", 0), N = r2d_geti_or(a, "N", 0),
                    K = r2d_geti_or(a, "K", 0);
    if (M <= fp8_tiled_min_m() || M > R2D_GEMM_FP8_MAX_M || N < 1 || K < 1) return 0;
    return M * N * 2 + M * K * 2;
}

/* The raw-pointer gated entry libr4d exports beside the row (halo.h): same kernel, the
 * pitches spelled out. `wq` is this library's fragment-ordered gate_up plane, as the
 * row's, so `w_ld` (a row-major pitch in libr4d's spelling) has no meaning here and is
 * accepted and ignored. Negative codes, as libr4d's: -1 a null pointer, -2 a
 * non-positive extent, -3 M past the band, -4 K not a multiple of 256, -5 `nout` not a
 * multiple of 128, -8 an activation other than silu, -9 a grid the split rule would
 * widen, -6 the launch failed. */
extern "C" int r2d_gemm_fp8a8_gated_nt_m16_max_m(void) { return 64; }

extern "C" int r2d_gemm_fp8a8_gated_nt_m16(long a, long ascale, long wq, long ws,
                                            long q, long s, long y, int act,
                                            int M, int K, int nout,
                                            int a_ld, int sa_ld, int w_ld, int sw_ld,
                                            int q_ld, int s_ld, int y_ld, long stream) {
    (void)w_ld;
    if (!a || !ascale || !wq || !ws || !q || !s) return -1;
    if (M <= 0 || K <= 0 || nout <= 0) return -2;
    if (M > r2d_gemm_fp8a8_gated_nt_m16_max_m()) return -3;
    if (K % 256) return -4;
    if (nout % 128) return -5;
    if (act != 0) return -8;
    const int N = 2 * nout;
    if (fp8_sk(M, K, N) != 1) return -9;
    if (!a_ld) a_ld = K;
    if (!sa_ld) sa_ld = K / 128;
    if (!sw_ld) sw_ld = K / 128;
    if (!q_ld) q_ld = nout;
    if (!s_ld) s_ld = nout / 128;
    if (!y_ld) y_ld = nout;
    int MT = M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : 4;
    if (g_fp8_pin_nt && M <= g_fp8_pin_nt * 16) MT = g_fp8_pin_nt;
    const dim3 grid((nout + 255) / 256, (unsigned)((M + MT * 16 - 1) / (MT * 16)));
    const size_t smem = (size_t)16 * WAVE * 8 * sizeof(float);
    hipStream_t st = (hipStream_t)stream;
    auto launch = [&](auto kern) {
        hipLaunchKernelGGL((kern), grid, 512, smem, st, 
            (const uint8_t*)(uintptr_t)a, (const float*)(uintptr_t)ascale,
            (const uint8_t*)(uintptr_t)wq, (const uint16_t*)(uintptr_t)ws,
            (uint8_t*)(uintptr_t)q, (float*)(uintptr_t)s,
            y ? (uint16_t*)(uintptr_t)y : nullptr, M, K, N, a_ld, sa_ld, sw_ld,
            q_ld, s_ld, y_ld);
    };
    switch (MT) {
        case 1: launch(r2d_gemm_fp8a8_gated_kernel<1>); break;
        case 2: launch(r2d_gemm_fp8a8_gated_kernel<2>); break;
        case 3: launch(r2d_gemm_fp8a8_gated_kernel<3>); break;
        default: launch(r2d_gemm_fp8a8_gated_kernel<4>); break;
    }
    return hipGetLastError() == hipSuccess ? 0 : -6;
}
