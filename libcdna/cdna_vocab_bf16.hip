/* cdna_vocab_bf16.hip -- the lm_head projection (`logits_gemm`) and the same tiling under
 * `gemm_nt` at prefill sizes, for AMD CDNA (gfx908, Instinct MI100, Wave64).
 *
 *   y[M,N] = x[M,K] @ w[N,K]^T, f32 accumulate, k ascending.
 *
 * Supports:
 *   - plain bf16 head (no layout hook)
 *   - joined rad.planes quantised head: E4M3 or int8 codes with bf16, f16, or f32 scale on a
 *     {128, 128} block OR a {1, 128} / {1, 256} per-row group block (Gemma 4 and IQ8R).
 */

#include <hip/hip_runtime.h>
#include <cstring>
#include <type_traits>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_fp8_dequant.h"
#include "rad_tiling.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_planes.h"

namespace {

constexpr int kBlockThreads = 256;
constexpr int kKC           = 32;                      /* codes a tile step */
constexpr int kSkinnyArmMax = 8;                       /* above it the MFMA arm is faster (M=16: 4.4 vs ~3.5 ms on a 248K head) */
constexpr int kChunkK       = 128;                     /* the decode arm's activation chunk */

#if defined(__has_builtin)
#  if __has_builtin(__builtin_nontemporal_load)
#    define CDNA_HAS_NT 1
#  endif
#endif
#ifndef CDNA_HAS_NT
#  define CDNA_HAS_NT 0
#endif

__device__ __forceinline__ uint4 widen8(uint4 w)
{
    return make_uint4(bf16x2_to_f16x2(w.x), bf16x2_to_f16x2(w.y), bf16x2_to_f16x2(w.z),
                      bf16x2_to_f16x2(w.w));
}


struct HeadQ {
    const uint8_t* joined_base;
    const uint8_t* codes;        /* [N][K] */
    const uint8_t* scale;        /* [ceil(N / (1 << s_row_shift))][ceil(K / (1 << s_col_shift))] */
    long long code_row;          /* bytes a codes row */
    long long scale_row;         /* bytes a scale row */
    int sdt;                     /* scale dtype: 0 bf16, 1 f16, 2 f32 */
    int cdt;                     /* codes dtype: 0 E4M3, 1 int8 */
    int s_row_shift;             /* 0 for per-row (block[0] == 1), 7 for 128-row blocks */
    int s_col_shift;             /* 7 for 128-col groups, 8 for 256-col groups */
    /* Split K over grid.z (gemm_mfma_kernel, joined weights): slice z reads K [z kz, (z+1) kz) of
     * the activation and the weights and writes its own partial product kz_y bytes past y. 0: no
     * split. kz is a multiple of the scale group. */
    int kz;
    long long kz_y;
};

__device__ __forceinline__ bool hq_role_eq(const char* a, const char* b)
{
    for (int i = 0; i < RAD_ENC_STR; ++i) {
        if (a[i] != b[i]) return false;
        if (a[i] == '\0') return true;
    }
    return true;
}

__device__ __forceinline__ void hq_resolve_dev(HeadQ& h)
{
    if (!h.joined_base) return;
    const uint8_t* base = h.joined_base;
    const RadPlanesHeader* ph = (const RadPlanesHeader*)base;
    if (ph->magic != RAD_PLANES_MAGIC || ph->n_planes < 1 || ph->n_planes > RAD_ENC_MAX_PLANES)
        return;
    const RadPlanesEntry* entries = (const RadPlanesEntry*)(base + sizeof(RadPlanesHeader));
    for (int i = 0; i < ph->n_planes; ++i) {
        const RadPlanesEntry& e = entries[i];
        const uint8_t* ptr = base + e.offset;
        if (hq_role_eq(e.role, "codes")) {
            h.codes    = ptr;
            h.code_row = e.row_bytes;
            h.cdt      = (e.dtype == RAD_I8) ? 1 : 0;
        } else if (hq_role_eq(e.role, "scale")) {
            h.scale       = ptr;
            h.scale_row   = e.row_bytes;
            h.s_row_shift = (e.block[0] == 128) ? 7 : 0;
            h.s_col_shift = (e.block[1] == 256) ? 8 : (e.block[1] == 64) ? 6 : 7;
            if      (e.dtype == RAD_BF16) h.sdt = 0;
            else if (e.dtype == RAD_F16)  h.sdt = 1;
            else                          h.sdt = 2;
        }
    }
}

__device__ __forceinline__ float scale_at(const HeadQ h, int n, int k)
{
    const uint8_t* p = h.scale + (long long)(n >> h.s_row_shift) * h.scale_row
                     + (long long)(k >> h.s_col_shift) * (h.sdt == 2 ? 4 : 2);
    if (h.sdt == 2) { float f; __builtin_memcpy(&f, p, 4); return f; }
    const uint16_t u = *(const uint16_t*)p;
    return h.sdt == 1 ? f16_to_f32(u) : bf16_to_f32(u);
}

template <int ALU>
__device__ __forceinline__ void codes8_to_f16x4(const uint2 c, int cdt, const uint16_t* tbl,
                                                uint32_t* w)
{
    const uint32_t d[2] = { c.x, c.y };
    if (!cdt) {
        cdna_e4m3x8_decode<ALU>(tbl, c, w);
        return;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t pair = (d[j >> 1] >> (16 * (j & 1))) & 0xffffu;
        w[j] = i8x2_to_f16x2(pair);
    }
}

template <int NT>
__device__ __forceinline__ uint4 loadw8(const uint16_t* p)
{
#if CDNA_HAS_NT
    if (NT) {
        typedef unsigned int v4u __attribute__((ext_vector_type(4)));
        const v4u t = __builtin_nontemporal_load((const v4u*)p);
        uint4 r;
        __builtin_memcpy(&r, &t, 16);
        return r;
    }
#else
    (void)NT;
#endif
    return *(const uint4*)p;
}

template <int NT>
__device__ __forceinline__ uint2 loadc8(const uint8_t* p)
{
#if CDNA_HAS_NT
    if (NT) {
        typedef unsigned int v2u __attribute__((ext_vector_type(2)));
        const v2u t = __builtin_nontemporal_load((const v2u*)p);
        uint2 r;
        __builtin_memcpy(&r, &t, 8);
        return r;
    }
#else
    (void)NT;
#endif
    return *(const uint2*)p;
}

/* ============================================================ the prefill arm, M > 16: MFMA
 *
 * BM activation rows (32, 64 or 128) by 128 weight rows a block, four waves each a BM x 32 strip
 * (BM/16 x 2 16x16 tiles). K is staged through LDS 32 at a time; the next stage's global loads
 * are issued into registers before the current stage's MFMAs. A plain bf16 head runs the f16 MFMA
 * (16x16x16, twice the 16x16x8 bf16 rate) on operands converted exactly to f16, and falls back to
 * the bf16 MFMA for a block whose rows leave f16's exact range (emax8 / erange_bad in cdna_common.h; the
 * products are exact either way, only the f32 summation order differs); a quantised head decodes its codes to f16,
 * applies the block scale in f32, and runs the f16 MFMA against the activation widened to f16.
 * Each lane reads 8 elements (16 bytes) of its row for 4 bf16 / 2 f16 MFMA steps, a permutation of
 * K within the stage that A and B share. */
template <int BM, bool YF32, bool WQ, int ALU>
__global__ void __launch_bounds__(kBlockThreads)
gemm_mfma_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, HeadQ h,
                 void* __restrict__ y, int M, int N, int K, int a_ld, int y_ld)
{
    constexpr int KC  = 32;
    /* LDS rows of KC elements (64 bytes) unpadded, the four 16-byte chunks XOR-swizzled by
     * row & 3 (an 80-byte pitch left the fragment reads 2-way bank conflicted on gfx908). */
    constexpr int LP  = KC;
    constexpr int BN  = 128;
    constexpr int TM  = BM / 16;
    constexpr int NAC = (BM * 4 + kBlockThreads - 1) / kBlockThreads;   /* A 16-byte chunks a thread */
    __shared__ __align__(16) uint16_t sA[BM * LP];
    __shared__ __align__(16) uint16_t sB[BN * LP];
    __shared__ __align__(16) uint16_t sTbl[(WQ && !ALU) ? CDNA_E4M3_TBL : 1];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wid  = tid / kWave;
    const int r    = lane & 15, g = lane >> 4;
    const int m0   = (int)blockIdx.y * BM;
    const int n0   = (int)blockIdx.x * BN;
    if (WQ && !ALU) cdna_e4m3_f16_init(sTbl, tid, kBlockThreads);
    const uint16_t* const tbl = (WQ && !ALU) ? sTbl : (const uint16_t*)nullptr;
    if (WQ) hq_resolve_dev(h);
    if (WQ && h.kz > 0) {
        const long long k0 = (long long)blockIdx.z * h.kz;
        a += k0;
        h.codes += k0;
        h.scale += (k0 >> h.s_col_shift) * (h.sdt == 2 ? 4 : 2);
        K = h.kz;
        y = (uint8_t*)y + (long long)blockIdx.z * h.kz_y;
    }

    uint4 ra[NAC];
    uint4 rb[2];                                       /* bf16: 8 weights; WQ: 8 codes in .x/.y */
    float rs[2];

    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < NAC; ++i) {
            const int idx = i * kBlockThreads + tid;
            const int mm = idx >> 2, c8 = idx & 3;
            const int m = m0 + mm, k = k0 + c8 * 8;
            ra[i] = (idx < BM * 4 && m < M && k < K) ? *(const uint4*)(a + (long long)m * a_ld + k)
                                                    : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * kBlockThreads + tid;
            const int nn = idx >> 2, c8 = idx & 3;
            const int n = n0 + nn, k = k0 + c8 * 8;
            rb[i] = make_uint4(0u, 0u, 0u, 0u);
            rs[i] = 0.0f;
            if (n < N && k < K) {
                if (WQ) {
                    const uint2 c = *(const uint2*)(h.codes + (long long)n * h.code_row + k);
                    rb[i] = make_uint4(c.x, c.y, 0u, 0u);
                    rs[i] = scale_at(h, n, k);
                } else {
                    rb[i] = *(const uint4*)(b + (long long)n * K + k);
                }
            }
        }
    };
    uint32_t ea[NAC], eb[2];                           /* plain head: row exponent maxima, see erange_bad */
#pragma unroll
    for (int i = 0; i < NAC; ++i) ea[i] = 0u;
    eb[0] = eb[1] = 0u;
    auto sstore = [&](auto f16c) {
        constexpr bool F16 = decltype(f16c)::value;     /* stage f16 (WQ always does) */
#pragma unroll
        for (int i = 0; i < NAC; ++i) {
            const int idx = i * kBlockThreads + tid;
            if (!WQ && F16) ea[i] = emax8(ea[i], ra[i]);
            if (idx < BM * 4) *(uint4*)&sA[(idx >> 2) * LP + (((idx & 3) ^ ((idx >> 2) & 3)) * 8)] = F16 ? widen8(ra[i]) : ra[i];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = i * kBlockThreads + tid;
            uint4 st = rb[i];
            if (!WQ && F16) {
                eb[i] = emax8(eb[i], rb[i]);
                st = widen8(rb[i]);
            }
            if (WQ) {
                uint32_t w[4];
                codes8_to_f16x4<ALU>(make_uint2(rb[i].x, rb[i].y), h.cdt, tbl, w);
                const float sc = rs[i];
                uint32_t o[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)                  /* scale in f32, then round to f16 */
                    o[j] = (uint32_t)f32_to_f16(f16_to_f32((uint16_t)(w[j] & 0xffffu)) * sc) |
                           ((uint32_t)f32_to_f16(f16_to_f32((uint16_t)(w[j] >> 16)) * sc) << 16);
                st = make_uint4(o[0], o[1], o[2], o[3]);
            }
            *(uint4*)&sB[(idx >> 2) * LP + (((idx & 3) ^ ((idx >> 2) & 3)) * 8)] = st;
        }
    };

    v4float acc[TM][2];
    auto run = [&](auto f16c) {
        constexpr bool F16 = decltype(f16c)::value;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};
        gload(0);
        for (int k0 = 0; k0 < K; k0 += KC) {
            __syncthreads();
            sstore(f16c);
            __syncthreads();
            if (k0 + KC < K) gload(k0 + KC);
            /* The staging phase (load wait, convert, LDS store, barrier) at a raised priority and
             * the MFMA run at the base one: a block's waves then reach the barrier sooner while the
             * SIMD's other waves keep the MFMA pipe fed (+1-2%). */
            if (!WQ) __builtin_amdgcn_s_setprio(0);
            uint4 bf[2];
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) bf[tn] = *(const uint4*)&sB[(wid * 32 + tn * 16 + r) * LP + 8 * (g ^ (r & 3))];
#pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                const uint4 af = *(const uint4*)&sA[(tm * 16 + r) * LP + 8 * (g ^ (r & 3))];
#pragma unroll
                for (int tn = 0; tn < 2; ++tn) {
                    if (F16) {
                        acc[tm][tn] = mfma_f16(__builtin_bit_cast(v4half, make_uint2(af.x, af.y)),
                                               __builtin_bit_cast(v4half, make_uint2(bf[tn].x, bf[tn].y)), acc[tm][tn]);
                        acc[tm][tn] = mfma_f16(__builtin_bit_cast(v4half, make_uint2(af.z, af.w)),
                                               __builtin_bit_cast(v4half, make_uint2(bf[tn].z, bf[tn].w)), acc[tm][tn]);
                    } else {
                        const uint32_t av[4] = { af.x, af.y, af.z, af.w };
                        const uint32_t bv[4] = { bf[tn].x, bf[tn].y, bf[tn].z, bf[tn].w };
#pragma unroll
                        for (int s4 = 0; s4 < 4; ++s4)
                            acc[tm][tn] = mfma_bf16(__builtin_bit_cast(v2short, av[s4]),
                                                    __builtin_bit_cast(v2short, bv[s4]), acc[tm][tn]);
                    }
                }
            }
            /* keeps the loop-carried copies of the next stage's loads (and their vmcnt wait) out of
             * the MFMA run: 3-5% on the plain head's f16 pass */
            if (!WQ) __builtin_amdgcn_sched_barrier(0);
            if (!WQ) __builtin_amdgcn_s_setprio(2);
        }
        if (!WQ) __builtin_amdgcn_s_setprio(0);
    };

    if (WQ && !ALU) __syncthreads();                   /* the E4M3 table */
    if (WQ) {
        run(std::true_type{});
    } else {
        /* A plain bf16 head runs the f16 MFMA (twice the bf16 rate on CDNA1) on operands converted
         * exactly, and redoes the block with the bf16 MFMA when a row it read is out of f16's
         * exact range (erange_bad). The four lanes of a row (tid & 3) hold its K slices. */
        run(std::true_type{});
        bool bad = false;
#pragma unroll
        for (int i = 0; i < NAC + 2; ++i) {
            uint32_t m = i < NAC ? ea[i] : eb[i - NAC];
            m = emax_pk(m, (uint32_t)__shfl_xor((int)m, 1));
            m = emax_pk(m, (uint32_t)__shfl_xor((int)m, 2));
            bad |= erange_bad(m);
        }
        if (__syncthreads_or(bad)) run(std::false_type{});
    }

    /* Row pointers once a lane, each element a uniform offset from them; f32_to_bf16_nb. */
    const int mr = m0 + 4 * g;
#pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
        const int n = n0 + wid * 32 + tn * 16 + r;
        if (n >= N) continue;
        const long long base = (long long)mr * y_ld + n;
#pragma unroll
        for (int tm = 0; tm < TM; ++tm)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int mo = tm * 16 + e;
                if (mr + mo >= M) continue;
                const float a = acc[tm][tn][e];
                if (YF32) {
                    ((float*)y)[base + (long long)mo * y_ld] = a;
                } else {
                    ((uint16_t*)y)[base + (long long)mo * y_ld] = f32_to_bf16_nb(a);
                }
            }
    }
}

/* ============================================================ the decode arm, M <= 16 */
template <int MT, bool YF32, int NT, bool WQ, int ALU>
__global__ void __launch_bounds__(kBlockThreads) CDNA_WAVES(4)
logits_skinny_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, HeadQ h,
                     void* __restrict__ y, int M, int N, int K, int x_ld, int y_ld)
{
    /* 16 lanes in each DPP row (klane = 0..15) collaborate on ONE vocabulary row `n` across K:
     *   - Each lane reads 8 elements (8 bytes of codes or 16 bytes of bf16) at `k0 + klane * 8`,
     *     so 16 lanes read 128 contiguous K elements (128 or 256 bytes) in one coalesced load.
     *   - A 64-lane wave covers 4 vocabulary rows (subrow = lane >> 4 in 0..3), and 4 waves cover
     *     16 vocabulary rows per block.
     *   - All `MT` query rows (1..16) are accumulated in registers simultaneously from one weight
     *     read, then reduced across the 16 lanes of the DPP row by `cdna_xor_sum<16>`. */
    /* The activation is staged U chunks of 128 at a time and a lane's U weight loads (one a
     * chunk) are issued together before any of them is used: one 8-byte load between two
     * barriers left the int8 head at ~480 GB/s. A lane still sums its chunks in k order, so
     * the result is the one-chunk-a-step kernel's bit for bit. */
    constexpr int U     = 8;
    constexpr int KCH   = kChunkK * U;
    constexpr int STEPS = MT * (KCH / 8);

    __shared__ __align__(16) uint16_t sX[MT * KCH];
    __shared__ __align__(16) uint16_t sTbl[CDNA_E4M3_TBL];
    if (WQ && !ALU) cdna_e4m3_f16_init(sTbl, (int)threadIdx.x, kBlockThreads);
    const uint16_t* const tbl = (WQ && !ALU) ? sTbl : (const uint16_t*)nullptr;

    const int lane   = (int)threadIdx.x & (kWave - 1);
    const int warp   = (int)threadIdx.x / kWave;
    const int subrow = lane >> 4;          /* 0..3 within wave */
    const int klane  = lane & 15;          /* 0..15 within 128-K group */
    const int n      = (int)blockIdx.x * 16 + warp * 4 + subrow;
    const bool live  = (n < N);
    if (WQ) hq_resolve_dev(h);

    const int nr = live ? n : N - 1;
    const uint16_t* wrow = w + (long long)nr * K;
    const int nsteps = M < MT ? M : MT;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int kc = klane * 8;
    for (int k0 = 0; k0 < K; k0 += KCH) {
        for (int j = (int)threadIdx.x; j < STEPS; j += kBlockThreads) {
            const int r = j / (KCH / 8), c8 = j % (KCH / 8);
            const int k = k0 + c8 * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < nsteps && k + 8 <= K) {
                v = *(const uint4*)(x + (long long)r * x_ld + k);
            } else if (r < nsteps && k < K) {
                uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int e = 0; e < 8 && k + e < K; ++e) tmp[e] = x[(long long)r * x_ld + k + e];
                __builtin_memcpy(&v, tmp, 16);
            }
            *(uint4*)&sX[srow(r, c8, KCH)] = widen8(v);
        }

        /* Every chunk's weights (clamped in K, so no load is branched around) before the barrier. */
        uint2 cw[U];
        uint4 bw[U];
        float sc[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            int k = k0 + u * kChunkK + kc;
            k = k < K ? k : K - 8;
            sc[u] = 1.0f;
            if (WQ) {
                cw[u] = loadc8<NT>(h.codes + (long long)nr * h.code_row + k);
                sc[u] = scale_at(h, nr, k);
            } else {
                bw[u] = loadw8<NT>(wrow + k);
            }
        }
        __syncthreads();

        if (live) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int kk = u * kChunkK + kc;
                if (k0 + kk >= K) break;
                uint32_t w0, w1, w2, w3;
                if (WQ) {
                    uint32_t q[4];
                    codes8_to_f16x4<ALU>(cw[u], h.cdt, tbl, q);
                    w0 = q[0]; w1 = q[1]; w2 = q[2]; w3 = q[3];
                } else {
                    w0 = bf16x2_to_f16x2(bw[u].x); w1 = bf16x2_to_f16x2(bw[u].y);
                    w2 = bf16x2_to_f16x2(bw[u].z); w3 = bf16x2_to_f16x2(bw[u].w);
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < nsteps) {
                        const int s = srow_pair(m, kk, KCH);
                        float p = 0.0f;
                        p = dot2_f16x2(*(const uint32_t*)&sX[s],     w0, p);
                        p = dot2_f16x2(*(const uint32_t*)&sX[s + 2], w1, p);
                        p = dot2_f16x2(*(const uint32_t*)&sX[s + 4], w2, p);
                        p = dot2_f16x2(*(const uint32_t*)&sX[s + 6], w3, p);
                        acc[m] += WQ ? (p * sc[u]) : p;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (live) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < nsteps) {
                const float v = cdna_xor_sum<16>(acc[m]);
                if (klane == 0) {
                    if (YF32) ((float*)y)[(long long)m * y_ld + n] = v;
                    else      ((uint16_t*)y)[(long long)m * y_ld + n] = f32_to_bf16(v);
                }
            }
        }
    }
}

template <bool YF32>
int gemm_launch(long xv, long wv, long yv, int M, int N, int K, int x_ld, int y_ld, int sk, int kb,
                int nt, long stream, const HeadQ* hq = nullptr, int alu = 1)
{
    if (!xv || !wv || !yv) return -1;
    if (M < 1 || N < 1 || K < 1) return -2;
    if (sk > 1) return -2;
    if (kb == 0) kb = kKC;
    if (kb != kKC) return -2;
    if (nt < 0 || nt > 1) return -2;
    if (hq && (K % kKC)) return -2;
    if (K % 8) return -3;
    if (!x_ld) x_ld = K;
    if (!y_ld) y_ld = N;
    if (x_ld % 8) return -3;
    /* y is stored an element at a time on both arms: any pitch (a GDP projection's N=132). */
    if (x_ld < K || y_ld < N) return -3;
    if ((xv & 15) || (wv & 15) || (yv & (YF32 ? 3 : 1))) return -5;

    const uint16_t* x = (const uint16_t*)(uintptr_t)xv;
    const uint16_t* w = (const uint16_t*)(uintptr_t)wv;
    void* y = (void*)(uintptr_t)yv;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    HeadQ h;
    std::memset(&h, 0, sizeof h);
    const int wq = hq != nullptr;
    if (hq) {
        h = *hq;
        if (!h.joined_base && (!h.codes || !h.scale)) return -1;
        /* A K split runs on the MFMA arm only, in whole 256-wide groups. */
        if (h.kz && (h.kz < 0 || h.kz % 256 || K % h.kz || M <= kSkinnyArmMax || !YF32)) return -2;
    }

    if (M <= kSkinnyArmMax) {
#define CDNA_SKINNY(MTV, NTV, WQV, ALUV)                                                         \
    do {                                                                                         \
        const dim3 grid((unsigned)((N + 15) / 16)), block(kBlockThreads);                        \
        CDNA_KLAUNCH(CDNA_KNAME((logits_skinny_kernel<MTV, YF32, NTV, WQV, ALUV>)), grid, block, s, x, w, \
                     h, y, M, N, K, x_ld, y_ld);                                                 \
    } while (0)
#define CDNA_SKINNY_MT(MTV)                                                                      \
    do {                                                                                         \
        if (wq) {                                                                                \
            if (alu) { if (nt) CDNA_SKINNY(MTV, 1, 1, 1); else CDNA_SKINNY(MTV, 0, 1, 1); }      \
            else     { if (nt) CDNA_SKINNY(MTV, 1, 1, 0); else CDNA_SKINNY(MTV, 0, 1, 0); }      \
        } else {                                                                                 \
            if (nt) CDNA_SKINNY(MTV, 1, 0, 0); else CDNA_SKINNY(MTV, 0, 0, 0);                   \
        }                                                                                        \
    } while (0)
        if (M == 1) CDNA_SKINNY_MT(1);
        else if (M <= 2) CDNA_SKINNY_MT(2);
        else if (M <= 4) CDNA_SKINNY_MT(4);
        else if (M <= 8) CDNA_SKINNY_MT(8);
        else CDNA_SKINNY_MT(16);
#undef CDNA_SKINNY_MT
#undef CDNA_SKINNY
    } else {
        const dim3 block(kBlockThreads);
        const int zs = (wq && h.kz > 0) ? K / h.kz : 1;
#define CDNA_MF(BMV, WQV, ALUV)                                                                  \
    do {                                                                                         \
        const dim3 grid((unsigned)((N + 127) / 128), (unsigned)((M + BMV - 1) / BMV), (unsigned)zs); \
        CDNA_KLAUNCH(CDNA_KNAME((gemm_mfma_kernel<BMV, YF32, WQV, ALUV>)), grid, block, s, x, w, h, y, \
                     M, N, K, x_ld, y_ld);                                                       \
    } while (0)
#define CDNA_MF_BM(BMV)                                                                          \
    do {                                                                                         \
        if (wq) { if (alu) CDNA_MF(BMV, true, 1); else CDNA_MF(BMV, true, 0); }                 \
        else CDNA_MF(BMV, false, 0);                                                             \
    } while (0)
        /* The row tile: the smallest that holds M, then halved while the grid leaves the 120 CUs
         * short of blocks (< 2 a CU for 128 -> 64, < 1 a CU for 64 -> 32). SDXL's M 2048, N 1280:
         * 0.140 -> 0.120 ms; its M 154 cross-attention projections: 0.134 -> 0.095 ms. */
        auto nblk = [&](int b) { return (long long)((N + 127) / 128) * ((M + b - 1) / b) * zs; };
        int bm = M <= 32 ? 32 : M <= 64 ? 64 : 128;
        if (bm == 128 && nblk(128) < 240) bm = 64;
        if (bm == 64 && nblk(64) < 120) bm = 32;
        if (bm == 32) CDNA_MF_BM(32);
        else if (bm == 64) CDNA_MF_BM(64);
        else CDNA_MF_BM(128);
#undef CDNA_MF_BM
#undef CDNA_MF
    }
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

bool float_scale_dt(uint32_t dt)
{
    return dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32;
}

/* Admits both untransformed affine ("affine", transform="") AND fwht-rotated IQ8R heads if ever
 * passed, though Gemma 4's output.weight is untransformed "affine" with block {1, 128} and
 * MiniCPM5-bf16's is {128, 128}. */
bool enc_scaled_rows(const RadEncoding* enc, const int* sel, int n)
{
    if (!rad_enc_is(enc, "affine") || enc->transform[0] || enc->n_planes != 2) return false;
    if (n != 2 || !sel) return false;
    const char* want[2] = { "codes", "scale" };
    for (int i = 0; i < 2; ++i) {
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return false;
        if (std::strncmp(enc->plane[sel[i]].role, want[i], RAD_ENC_STR) != 0) return false;
    }
    const RadEncPlane& c = enc->plane[sel[0]];
    const RadEncPlane& sc = enc->plane[sel[1]];
    const bool valid_sblock = (sc.block[0] == 128 || sc.block[0] == 1) &&
                              (sc.block[1] == 64 || sc.block[1] == 128 || sc.block[1] == 256);
    return c.kind == RAD_PLANE_TILED && c.block[0] == 1 && c.block[1] == 1 &&
           (c.dtype == RAD_F8E4M3 || c.dtype == RAD_I8) && sc.kind == RAD_PLANE_TILED &&
           valid_sblock && float_scale_dt(sc.dtype);
}

int rad_gemm_run(const RadArgs* a, RadStream s, int y_is_f32, const char* nkey, const char* kkey, int alu)
{
    if (a->n_t < 3 || !a->t[0].data || !a->t[1].data || !a->t[2].data)
        return CDNA_NO(RAD_E_INVAL);
    const RadTensor* x = &a->t[0];
    const RadTensor* w = &a->t[1];
    const RadTensor* y = &a->t[2];

    HeadQ h;
    std::memset(&h, 0, sizeof h);
    int joined = 0;

    const bool plain = w->dtype == RAD_BF16 && w->rank >= 2;
    if (!plain) {
        if (!y_is_f32) return CDNA_NO(RAD_E_DTYPE);
        if (w->dtype != RAD_F8E4M3 && w->dtype != RAD_I8)
            return CDNA_NO(RAD_E_DTYPE);
        h.joined_base = (const uint8_t*)cdna_p(w);
        joined = 1;
    }
    if (x->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (y->dtype != (y_is_f32 ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16)) return CDNA_NO(RAD_E_DTYPE);

    long long N = cdna_geti_or(a, nkey, 0);
    long long K = cdna_geti_or(a, kkey, 0);
    if (N <= 0) N = cdna_dim(w, 0);
    if (K <= 0) K = cdna_dim(w, 1);
    if (N <= 0 || K <= 0) return CDNA_NO(RAD_E_SHAPE);

    long long M = 0, x_rows = 0;
    const long long y_pitch = cdna_rows_pitch(y, N, &M);
    if (y_pitch < N || M <= 0) return CDNA_NO(RAD_E_STRIDE);
    const long long x_pitch = cdna_rows_pitch(x, K, &x_rows);
    if (x_pitch < K || x_rows < M) return CDNA_NO(RAD_E_STRIDE);
    if (cdna_numel(w) < N * K) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_contig(w)) return CDNA_NO(RAD_E_STRIDE);
    if (M > (long long)1 << 24 || N > (long long)1 << 28 || K > (long long)1 << 28)
        return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(x), 16) || !cdna_aligned(cdna_p(w), 16) || !cdna_aligned(cdna_p(y), 2))
        return CDNA_NO(RAD_E_ALIGN);

    const int sk = 1, kb = 0, nt = 0;
    const HeadQ* hp = joined ? &h : nullptr;
    const int e = y_is_f32
        ? gemm_launch<true>(cdna_addr(x), cdna_addr(w), cdna_addr(y), (int)M, (int)N, (int)K,
                            (int)x_pitch, (int)y_pitch, sk, kb, nt, (long)(uintptr_t)s, hp, alu)
        : gemm_launch<false>(cdna_addr(x), cdna_addr(w), cdna_addr(y), (int)M, (int)N, (int)K,
                             (int)x_pitch, (int)y_pitch, sk, kb, nt, (long)(uintptr_t)s, hp, alu);
    if (e == 0) return RAD_OK;
    return CDNA_NO(e == -1 ? RAD_E_INVAL : e == -2 ? RAD_E_SHAPE
                           : e == -3 ? RAD_E_STRIDE : e == -5 ? RAD_E_ALIGN : RAD_E_DEVICE);
}


/* ------------------------------------------------------------------ logit_rerank
 *
 * The exact half of a coarse top-R: each row's R candidate ids (global; `voff` is this rank's
 * first row) rescored against the head logits_gemm reads, then sorted descending, ties to the
 * lower id, a pad (-1, -inf) last. One block a row, the four waves over the candidates; a lane
 * takes 8 columns at a time, k ascending in its own stripe. */
constexpr int kRerankWaves = 4;
constexpr int kRerankMaxR  = 32;

__global__ void __launch_bounds__(kRerankWaves * 64)
logit_rerank_kernel(const uint16_t* __restrict__ X, long long ldx, const int* __restrict__ IN,
                    const uint16_t* __restrict__ Wbf, long long ldw, HeadQ h,
                    int* __restrict__ OI, float* __restrict__ OV, float* __restrict__ OP,
                    int R, int K, long long voff, long long nv)
{
    __shared__ float s_sc[kRerankMaxR];
    __shared__ int   s_id[kRerankMaxR];
    hq_resolve_dev(h);
    const int m = (int)blockIdx.x, lane = (int)threadIdx.x & 63, wv = (int)threadIdx.x >> 6;
    const uint16_t* xr = X + (long long)m * ldx;
    for (int r = wv; r < R; r += kRerankWaves) {
        const int gid = IN[(long long)m * R + r];
        const long long loc = (long long)gid - voff;
        const bool own = gid >= 0 && loc >= 0 && loc < nv;
        float acc = 0.0f;
        if (own) {
            for (int k = lane * 8; k < K; k += 64 * 8) {
                const uint4 xv = *(const uint4*)(xr + k);
                const uint32_t xw[4] = { xv.x, xv.y, xv.z, xv.w };
                float wf[8];
                if (h.joined_base) {
                    const uint2 c = *(const uint2*)(h.codes + loc * h.code_row + k);
                    const uint32_t cw[2] = { c.x, c.y };
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t b = (cw[j >> 2] >> (8 * (j & 3))) & 0xffu;
                        wf[j] = h.cdt ? (float)(int8_t)b : e4m3_to_f32((uint8_t)b);
                    }
                    const float sc = scale_at(h, (int)loc, k);
                    float part = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        part = fmaf(wf[j], bf16_to_f32((uint16_t)(xw[j >> 1] >> (16 * (j & 1)))), part);
                    acc = fmaf(part, sc, acc);
                } else {
                    const uint4 wv4 = *(const uint4*)(Wbf + loc * ldw + k);
                    const uint32_t ww[4] = { wv4.x, wv4.y, wv4.z, wv4.w };
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        acc = fmaf(bf16_to_f32((uint16_t)(ww[j >> 1] >> (16 * (j & 1)))),
                                   bf16_to_f32((uint16_t)(xw[j >> 1] >> (16 * (j & 1)))), acc);
                }
            }
            acc = wave_sum(acc);
        }
        if (lane == 0) { s_sc[r] = own ? acc : -INFINITY; s_id[r] = own ? gid : -1; }
    }
    __syncthreads();
    const int t = (int)threadIdx.x;
    if (t >= R) return;
    const float v = s_sc[t];
    const int id = s_id[t];
    int rank = 0;
    for (int j = 0; j < R; ++j) {
        if (j == t) continue;
        const int ij = s_id[j];
        const float vj = s_sc[j];
        bool before;
        if (id < 0)      before = ij >= 0 || j < t;
        else if (ij < 0) before = false;
        else             before = vj > v || (vj == v && (ij < id || (ij == id && j < t)));
        rank += before;
    }
    const long long o = (long long)m * R + rank;
    OI[o] = id;
    OV[o] = v;
    if (OP) {
        __builtin_memcpy(OP + 2 * o, &id, sizeof id);
        OP[2 * o + 1] = v;
    }
}

}  // namespace

extern "C" int cdna_rad_logits_gemm_bf16(const RadArgs* a, RadStream s)
{
    CdnaGemmCfg c;
    cdna_cfg_gemm(a, &c);
    return rad_gemm_run(a, s, 1, "n_vocab", "n_embd", c.impl);
}

extern "C" int cdna_rad_gemm_nt_bf16_tiled(const RadArgs* a, RadStream s)
{
    CdnaGemmCfg c;
    cdna_cfg_gemm(a, &c);
    return rad_gemm_run(a, s, 0, "N", "K", c.impl);
}

extern "C" int cdna_relayout_logits_head(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* planes, int n_planes, void* dst,
                                         int64_t dst_bytes)
{
    (void)p; (void)n_p;
    if (operand != 1) return CDNA_NO(RAD_E_UNSUPPORTED);
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int cdna_layout_logits_head(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* planes, int n, RadLayout* out)
{
    (void)p; (void)n_p;
    if (n < 2 || operand != 1) return RAD_E_UNSUPPORTED;
    if (!enc_scaled_rows(enc, sel, n)) return RAD_E_DTYPE;
    return rad_planes_layout(enc, sel, planes, n, out);
}

extern "C" int cdna_rad_logit_rerank(const RadArgs* a, RadStream s)
{
    const RadTensor* x   = cdna_opt(a, 0);
    const RadTensor* w   = cdna_opt(a, 1);
    const RadTensor* in  = cdna_opt(a, 2);
    const RadTensor* idx = cdna_opt(a, 3);
    const RadTensor* val = cdna_opt(a, 4);
    const RadTensor* pr  = cdna_opt(a, 5);
    if (!x || !w || !in || !idx || !val || !x->data || !w->data) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || in->dtype != RAD_I32 || idx->dtype != RAD_I32 ||
        val->dtype != RAD_F32 || (pr && pr->data && pr->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);
    const long long K  = cdna_geti_or(a, "n_embd", 0);
    const long long NV = cdna_geti_or(a, "n_vocab", 0);
    const long long R  = cdna_geti_or(a, "R", 0);
    const long long voff = cdna_geti_or(a, "vocab_off", 0);
    if (K < 8 || K % 8 || NV < 1 || R < 1 || R > kRerankMaxR) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long ldx = cdna_rows_pitch(x, K, &M);
    if (ldx < K || M < 1 || ldx % 8) return CDNA_NO(RAD_E_STRIDE);
    if (cdna_numel(in) < M * R || cdna_numel(idx) < M * R || cdna_numel(val) < M * R)
        return CDNA_NO(RAD_E_SHAPE);
    if (pr && pr->data && cdna_numel(pr) < M * R * 2) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_contig(in) || !cdna_contig(idx) || !cdna_contig(val) || !cdna_contig(w) ||
        (pr && pr->data && !cdna_contig(pr)))
        return CDNA_NO(RAD_E_STRIDE);
    if (!cdna_aligned(x->data, 16) || !cdna_aligned(w->data, 16)) return CDNA_NO(RAD_E_ALIGN);
    HeadQ h;
    std::memset(&h, 0, sizeof h);
    const uint16_t* wbf = nullptr;
    if (w->dtype == RAD_BF16) {
        if (cdna_numel(w) < NV * K) return CDNA_NO(RAD_E_SHAPE);
        wbf = (const uint16_t*)w->data;
    } else if (w->dtype == RAD_I8 || w->dtype == RAD_F8E4M3) {
        if (K % 128) return CDNA_NO(RAD_E_SHAPE);
        h.joined_base = (const uint8_t*)w->data;
    } else {
        return CDNA_NO(RAD_E_DTYPE);
    }
    CDNA_KLAUNCH(logit_rerank_kernel, dim3((unsigned)M), dim3(kRerankWaves * 64), (hipStream_t)s,
                 (const uint16_t*)x->data, ldx, (const int*)in->data, wbf, K, h,
                 (int*)idx->data, (float*)val->data,
                 pr && pr->data ? (float*)pr->data : (float*)nullptr, (int)R, (int)K, voff, NV);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* The head GEMM over any joined E4M3/int8 scaled-rows matrix, for the ops that carry such matrices
 * beside other work (hc_read's mixing matrices, mtp_enter's fc): y[M, N] = x[M, K] @ w[N, K]^T,
 * f32 (y_f32) or bf16 out. */
int cdna_joined_gemm(const void* x, long long ldx, const void* joined, void* y, long long ldy,
                     int M, int N, int K, int y_f32, RadStream s)
{
    return cdna_joined_gemm_splitk(x, ldx, joined, y, ldy, M, N, K, y_f32, 0, 0, s);
}

/* The same with K split into K / kz slices over grid.z (kz 0: none), slice z's f32 partial
 * product written kz_y bytes past y: for a narrow N at long K, whose grid is otherwise a few
 * blocks (hc_read's down product, N 256 at K 8192). */
int cdna_joined_gemm_splitk(const void* x, long long ldx, const void* joined, void* y, long long ldy,
                            int M, int N, int K, int y_f32, int kz, long long kz_y, RadStream s)
{
    HeadQ h;
    std::memset(&h, 0, sizeof h);
    h.joined_base = (const uint8_t*)joined;
    h.kz = kz;
    h.kz_y = kz_y;
    const int e = y_f32
        ? gemm_launch<true>((long)(uintptr_t)x, (long)(uintptr_t)joined, (long)(uintptr_t)y, M, N, K,
                            (int)ldx, (int)ldy, 1, 0, 0, (long)(uintptr_t)s, &h, 1)
        : gemm_launch<false>((long)(uintptr_t)x, (long)(uintptr_t)joined, (long)(uintptr_t)y, M, N, K,
                             (int)ldx, (int)ldy, 1, 0, 0, (long)(uintptr_t)s, &h, 1);
    return e == 0 ? RAD_OK : e == -5 ? RAD_E_ALIGN : e == -3 ? RAD_E_STRIDE : e == -2 ? RAD_E_SHAPE
                                                                                : RAD_E_INVAL;
}

/* The scaled-rows layout check for an operand of another op (hc_read's mix matrices at 2 and 3,
 * mtp_enter's fc at 4 and 5): the head's joined form, at those operand slots. */
int cdna_layout_scaled_rows(int operand, int opd_a, int opd_b, const RadEncoding* enc,
                            const int* sel, const RadTensor* planes, int n, RadLayout* out)
{
    if (n < 2 || (operand != opd_a && operand != opd_b)) return RAD_E_UNSUPPORTED;
    if (!enc_scaled_rows(enc, sel, n)) return RAD_E_DTYPE;
    return rad_planes_layout(enc, sel, planes, n, out);
}

int cdna_relayout_scaled_rows(int operand, int opd_a, int opd_b, const RadEncoding* enc,
                              const int* sel, const RadTensor* planes, int n_planes, void* dst,
                              int64_t dst_bytes)
{
    if (operand != opd_a && operand != opd_b) return RAD_E_UNSUPPORTED;
    return rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}
