/* Derived from libr4d/r4d_hc_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx103x; see libr2d/README.md. */
// r2d_hc_read.hip -- hc_read_bf16 / hc_read_e4m3: the gated residual's read.
//
//     N   = grouped_rmsnorm(h)        per sub-stream: bf16(h * rsqrt(ss/n + eps) * (gain + wadd))
//     d   = silu(W_down @ N / hc)     [lowrank], narrowed to bf16
//     x   = mean_c( sigmoid(W_up @ d)[c] * N[c] )
//     inj = 2 * sigmoid(W_inj @ N / hc)
//
// plus the fp8 (or int8) twin of x at one scale per (row, 128) and, with `rotate`, the
// rotated E4M3 twin (unnormalised FWHT over the group, the scale absorbing the norm, as
// libr4d's hc_rot_group quantises it).
//
// libr4d splits this over per-row kernels, decode tiles and two prefill forms with arrival
// counters, all bit-identical by construction. This port runs one path at every M -- a norm
// kernel, two tiled WMMA products (the second over the transposed product into a scratch
// `u`), and a mix kernel that owns one 128-channel group a row so the twins close in-block.
// Every pinned form therefore runs the same launches and the bytes agree trivially; the
// pin hook is accepted and ignored. The E4M3 mixing matrices are decoded to bf16 scratch
// planes first (their stored rows carry f32 group scales in the tail, r2d_hc_fp8.h).
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_chain.h"
#include "r2d_gdn_wmma.h"
#include "r2d_fp8_wmma.h"
#include "r2d_hc_fp8.h"
#include "r2d_hc_f16.h"
#include "r2d_ar_wide.h"
#include "r2d_ar_hc.h"
extern "C" int r2d_ar_hc_wide_info(void*, R2dArHcWideInfo*);
extern "C" int r2d_rad_ar_hc_wide_init(const RadParam*, int, int, int, void**);
extern "C" void r2d_rad_ar_fini(void*);
#include "r2d_wmma.h"
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

__device__ __forceinline__ float hc_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

/* ---- the grouped norm: one block a (row, sub-stream) ---------------------------------- */
__global__ __launch_bounds__(256) void hc_norm_kernel(const uint16_t* __restrict__ h,
                                                      const float* __restrict__ w,
                                                      uint16_t* __restrict__ N,
                                                      long n, long HN, float eps, float wadd) {
    __shared__ float red[8];
    const long m = blockIdx.y, c = blockIdx.x;
    const uint16_t* hr = h + m * HN + c * n;
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (long i = tid; i < n; i += 256) {
        const float v = bf16_to_f32(hr[i]);
        ss += v * v;
    }
    const int lane = tid & 31, wave = tid >> 5;
    ss = r2d_wave_sum(ss);
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        red[0] = 1.0f / sqrtf(t / (float)n + eps);
    }
    __syncthreads();
    const float sc = red[0];
    uint16_t* Nr = N + m * HN + c * n;
    for (long i = tid; i < n; i += 256)
        Nr[i] = f32_to_bf16(bf16_to_f32(hr[i]) * sc * (w[c * n + i] + wadd));
}

/* ---- decode one stored E4M3 plane to bf16: out[r][k] = e4m3(code) * scale[k / G] -------- */
__global__ __launch_bounds__(256) void hc_decode_f8_kernel(const uint8_t* __restrict__ src,
                                                           uint16_t* __restrict__ dst,
                                                           long rows, long K, long G, long ld) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * (K / 16)) return;
    const long r = idx / (K / 16), chunk = idx % (K / 16);
    const uint8_t* rowp = src + r * ld;
    const float* scales = (const float*)(rowp + K);
    const uint4 raw = *(const uint4*)(rowp + chunk * 16);
    const uint32_t d[4] = { raw.x, raw.y, raw.z, raw.w };
    uint16_t* out = dst + r * K + chunk * 16;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        const long k = chunk * 16 + e;
        const unsigned code = (d[e >> 2] >> (8 * (e & 3))) & 0xffu;
        const float v = r2d_fp8::e4m3_pk<false>((uint32_t)code).x;
        out[e] = f32_to_bf16(v * scales[k / G]);
    }
}

/* ---- the inject gains: one wave a (row, stream) ---------------------------------------- */
__global__ __launch_bounds__(128) void hc_inj_kernel(const uint16_t* __restrict__ N,
                                                     const uint16_t* __restrict__ injw,
                                                     uint16_t* __restrict__ inj,
                                                     long HN, int hc, long irow) {
    const long m = blockIdx.y;
    const int c = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const uint16_t* wr = injw + (long)c * HN;
    const uint16_t* Nr = N + m * HN;
    float acc = 0.0f;
    for (long i = lane; i < HN; i += 32)
        acc += bf16_to_f32(Nr[i]) * bf16_to_f32(wr[i]);
    acc = r2d_wave_sum(acc);
    if (lane == 0)
        inj[m * irow + c] = f32_to_bf16(2.0f * hc_sigmoid(acc * (1.0f / (float)hc)));
}

/* ---- the mix and the twins: one block a (row, 128-channel group) ------------------------ */
__global__ __launch_bounds__(128) void hc_mix_kernel(const uint16_t* __restrict__ N,
                                                     const uint16_t* __restrict__ u,
                                                     uint16_t* __restrict__ x,
                                                     uint8_t* __restrict__ q, float* __restrict__ qs,
                                                     uint8_t* __restrict__ rq, float* __restrict__ rs,
                                                     long n, long HN, int hc, long xrow, long qrow,
                                                     long srow, int i8) {
    __shared__ float lds[128];
    const long m = blockIdx.y;
    const long base = (long)blockIdx.x * 128;
    const int j = threadIdx.x;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float uv = bf16_to_f32(u[(m * HN) + c * n + base + j]);
        const float sig = bf16_to_f32(f32_to_bf16(hc_sigmoid(uv)));
        acc += sig * bf16_to_f32(N[(m * HN) + c * n + base + j]);
    }
    const float xv = acc * (1.0f / (float)hc);
    const uint16_t xb = f32_to_bf16(xv);
    x[m * xrow + base + j] = xb;
    const float xf = bf16_to_f32(xb);
    lds[j] = fabsf(xf);
    __syncthreads();
    /* amax over the group */
    for (int stride = 64; stride; stride >>= 1) {
        if (j < stride) lds[j] = fmaxf(lds[j], lds[j + stride]);
        __syncthreads();
    }
    const float amax = lds[0];
    if (q) {
        if (i8) {
            const float sc = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
            if (j == 0) qs[m * srow + blockIdx.x] = sc;
            const float inv = 1.0f / sc;
            q[m * qrow + base + j] =
                (uint8_t)(int8_t)(int)rintf(fminf(fmaxf(xf * inv, -127.0f), 127.0f));
        } else {
            const float sc = amax > 0.0f ? amax * (1.0f / 448.0f) : 1.0f;
            if (j == 0) qs[m * srow + blockIdx.x] = sc;
            const float inv = 1.0f / sc;
            q[m * qrow + base + j] = (uint8_t)r2d_fp8::f32_to_e4m3(
                fminf(fmaxf(xf * inv, -448.0f), 448.0f));
        }
    }
    if (rq) {
        /* The FWHT over the group in LDS: H[i][j] = (-1)^popcount(i & j), unnormalised. */
        lds[j] = xf;
        __syncthreads();
#pragma unroll
        for (int hstep = 1; hstep < 128; hstep <<= 1) {
            if ((j & hstep) == 0) {
                const float a = lds[j], b = lds[j + hstep];
                lds[j] = a + b;
                lds[j + hstep] = a - b;
            }
            __syncthreads();
        }
        const float rv = lds[j];
        float am2 = fabsf(rv);
        lds[j] = am2;
        __syncthreads();
        for (int stride = 64; stride; stride >>= 1) {
            if (j < stride) lds[j] = fmaxf(lds[j], lds[j + stride]);
            __syncthreads();
        }
        const float ramax = lds[0];
        /* The rotated twin takes the plain twin's code: int8 (libr4d's hc_rot_group<true>, for an
         * int8 trunk stored rotated) or E4M3. */
        const float rsc = ramax > 0.0f ? ramax * (1.0f / (i8 ? 127.0f : 448.0f)) : 1.0f;
        if (j == 0) rs[m * srow + blockIdx.x] = rsc;
        const float inv = 1.0f / rsc;
        rq[m * qrow + base + j] =
            i8 ? (uint8_t)(int8_t)(int)rintf(fminf(fmaxf(rv * inv, -127.0f), 127.0f))
               : (uint8_t)r2d_fp8::f32_to_e4m3(fminf(fmaxf(rv * inv, -448.0f), 448.0f));
    }
}

/* ---- the tiled product (clone of r2d_gemm_nt_bias's tile, plain or silu(/hc) epilogue) - */
#define HC_BK 64
#define HC_PITCH (HC_BK + 8)
#define HC_WM 2
#define HC_WN 4

template <int TM, int TN>
__global__ __launch_bounds__(256) void hc_gemm_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N,
    int lda, int ldw, int ldc, int epi_silu, float inv_hc) {
    constexpr int BM = HC_WM * TM * 16, BN = HC_WN * TN * 16;
    constexpr int CPR = HC_BK / 8;
    constexpr int AL = BM * CPR / 256, WL = BN * CPR / 256;
    __shared__ __attribute__((aligned(16))) unsigned short sA[BM * HC_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[BN * HC_PITCH];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / HC_WN, wn = wave % HC_WN;
    const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;

    unsigned aoff[AL], woff[WL];
    unsigned short* adst[AL];
    unsigned short* wdst[WL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c_ = tid + 256 * i, rr = c_ / CPR, e = (c_ % CPR) * 8;
        const int gr = m0 + rr < M ? m0 + rr : M - 1;
        aoff[i] = (unsigned)gr * (unsigned)lda + (unsigned)e;
        adst[i] = sA + rr * HC_PITCH + e;
    }
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c_ = tid + 256 * i, rr = c_ / CPR, e = (c_ % CPR) * 8;
        const int gr = n0 + rr < N ? n0 + rr : N - 1;
        woff[i] = (unsigned)gr * (unsigned)ldw + (unsigned)e;
        wdst[i] = sW + rr * HC_PITCH + e;
    }

    const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * HC_PITCH;
    const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * HC_PITCH;

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (v8f)(0.f);

    const int nk = (K + HC_BK - 1) / HC_BK;
    auto load_tile = [&](int kt, r2d_u32x4* ra, r2d_u32x4* rw) {
        const unsigned k0 = (unsigned)kt * HC_BK;
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            const int c_ = tid + 256 * i, e = (c_ % CPR) * 8;
            ra[i] = (k0 + (unsigned)e < (unsigned)K)
                        ? *(const r2d_u32x4*)(A + aoff[i] + k0) : (r2d_u32x4)0u;
        }
#pragma unroll
        for (int i = 0; i < WL; ++i) {
            const int c_ = tid + 256 * i, e = (c_ % CPR) * 8;
            rw[i] = (k0 + (unsigned)e < (unsigned)K)
                        ? *(const r2d_u32x4*)(W + woff[i] + k0) : (r2d_u32x4)0u;
        }
    };

    r2d_u32x4 ra[AL], rw[WL];
    load_tile(0, ra, rw);

    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < AL; ++i) *(r2d_u32x4*)adst[i] = ra[i];
#pragma unroll
        for (int i = 0; i < WL; ++i) *(r2d_u32x4*)wdst[i] = rw[i];
        __syncthreads();
        if (kt + 1 < nk) load_tile(kt + 1, ra, rw);
#pragma unroll
        for (int s = 0; s < HC_BK / 16; ++s) {
            v16bf af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * HC_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j) bf[j] = fragP(fw + j * 16 * HC_PITCH + s * 16);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = mma(af[i], bf[j], acc[i][j]);
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n_ = n0 + (wn * TN + j) * 16 + (lane & 15);
            const int mb = m0 + (wm * TM + i) * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = mb + accRow(lane, e);
                if (n_ < N && m < M) {
                    float v = acc[i][j][e];
                    if (epi_silu) {
                        v *= inv_hc;
                        v = v * hc_sigmoid(v);
                    }
                    C[(size_t)m * ldc + n_] = (__hip_bfloat16)v;
                }
            }
        }
}

int hc_gemm_launch(const unsigned short* A, const unsigned short* W, __hip_bfloat16* C,
                   int M, int K, int N, int lda, int ldw, int ldc, int epi_silu, float inv_hc,
                   hipStream_t st) {
    const long long g = (long long)((N + 127) / 128) * ((M + 127) / 128);
    const int bt = g >= 32 ? 128 : 64;
    dim3 grid((N + bt - 1) / bt, (M + bt - 1) / bt), block(256);
#define HC_LAUNCH(TM, TN) hipLaunchKernelGGL((hc_gemm_kernel<TM, TN>), grid, block, 0, st, \
    A, W, C, M, K, N, lda, ldw, ldc, epi_silu, inv_hc)
    if (bt == 128) HC_LAUNCH(4, 2); else HC_LAUNCH(2, 1);
#undef HC_LAUNCH
    return (int)hipGetLastError();
}

/* ==== the E4M3 fast path ===================================================================
 *
 * Three launches at every M: the per (row, stream) norm scales; the down product, as split-K
 * partials of W_down @ N plus the inject dots; and the up product, with the mix and both twins
 * closing in the block that owns a 128-channel group. N is never stored: both products rebuild
 * it from h exactly as hc_norm_kernel writes it, bf16(h * sc * (gain + wadd)).
 *
 * The products run on the f16 WMMA over the codes as they are stored (r2d_hc_f16.h); N and d are
 * bf16 by contract and f16 holds them exactly in the range they live in (|N| is sqrt(n) times the
 * gain at most). The inject dots read bf16 weights and run on the VALU in f32 over the same
 * rounded N.
 *
 * Decode (rows <= kHcfDecRows): the down product is split kHcfDecS ways along K, a block of four
 * waves a (16-column tile, slice). Prefill: a block a (64 rows, stream), the stream its K slice.
 * Either writes partials P[s][m][0..lr+hc) that the up kernel sums in slice order, so a call is
 * deterministic; the two forms sum in different orders, which the engine allows (spec §17). */

constexpr int kHcfMaxHc   = 4;     /* the scale table's row stride */
constexpr int kHcfDecRows = 64;    /* the decode form's row bound */
constexpr int kHcfDecS    = 16;    /* its K slices */

__device__ __forceinline__ void hcf_codes16(uint4 r, uint32_t* d) { r2d_hcf::codes16(r, d); }
__device__ __forceinline__ v16hf hcf_frag(const uint32_t* d) { return r2d_hcf::frag(d); }
__device__ __forceinline__ uint32_t hcf_pk16(float a, float b) { return r2d_hcf::pk16(a, b); }
/* sigmoid on v_exp and v_rcp: within a few ulp of hc_sigmoid, and every use rounds it to bf16. */
__device__ __forceinline__ float hcf_sigmoid(float v) {
    return __builtin_amdgcn_rcpf(1.0f + __expf(-v));
}
/* One element of N, rounded as hc_norm_kernel rounds it. */
__device__ __forceinline__ float hcf_n(uint32_t hbits, float s, float g) {
    return bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)hbits) * s * g));
}

/* ---- the norm scales: one block a (row, stream), sc[m][c] = rsqrt(ss/n + eps) ------------ */
__global__ __launch_bounds__(256) void hcf_stats_kernel(const uint16_t* __restrict__ h, long hrow,
                                                        float* __restrict__ sc, int n, float eps) {
    __shared__ float red[8];
    const int m = blockIdx.y, c = blockIdx.x, tid = threadIdx.x;
    const uint4* hr = (const uint4*)(h + (long)m * hrow + (long)c * n);
    float ss = 0.0f;
    for (int i = tid; i < n / 8; i += 256) {
        const uint4 v = hr[i];
        const uint32_t d[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float a = bf16_to_f32((uint16_t)d[e]), b = bf16_to_f32((uint16_t)(d[e] >> 16));
            ss += a * a;
            ss += b * b;
        }
    }
    const int lane = tid & 31, wave = tid >> 5;
    ss = r2d_wave_sum(ss);
    if (lane == 0) red[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        sc[m * kHcfMaxHc + c] = 1.0f / sqrtf(t / (float)n + eps);
    }
}

/* ---- the down product, decode form: a block a (16-column tile, K slice) -------------------
 * The slice is walked a scale group (128 k) at a time, one k step a wave. Every wave issues the
 * codes and scales of all its steps first, so the tile's weight bytes are in flight at once; the
 * block stages each group's N for its rows in LDS (double-buffered, one barrier a group). The
 * eight waves' sums close in LDS in wave order. Column tile 0 also carries the inject dots: the
 * sixteen threads staging a row hold its terms and close them with shuffles. */
#ifndef HCF_EXP_NOH
#define HCF_EXP_NOH 0
#endif
constexpr int kHcfSub = 128;       /* k a staged group: one scale group, a k step a wave */
constexpr int kHcfSubMax = 8;      /* groups a slice at most */

template <int RT>
__global__ __launch_bounds__(256) void hcf_down_dec_kernel(
    const uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain, float wadd,
    const float* __restrict__ sc, const uint8_t* __restrict__ down, long dld,
    const uint16_t* __restrict__ injw, float* __restrict__ P, long pslice, int pw,
    int rows, int n, int hc, int HN, int lr) {
    constexpr int NP = kHcfSub + 8, NB = RT * 16 * NP;
    constexpr int LB = (2 * NB * 2 > 8 * RT * 8 * 32 * 4) ? 2 * NB * 2 : 8 * RT * 8 * 32 * 4;
    __shared__ __attribute__((aligned(16))) unsigned char lds[LB];
    uint16_t* Nb = (uint16_t*)lds;
    const int ct = blockIdx.x, s = blockIdx.y;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15;
    const int sps = HN / kHcfSub / (int)gridDim.y, sub0 = s * sps;
    const uint8_t* wrow = down + (long)(ct * 16 + col) * dld;
    const float* wsc = (const float*)(wrow + HN);

    uint4 cw[kHcfSubMax];
    float cs[kHcfSubMax];
#pragma unroll
    for (int i = 0; i < kHcfSubMax; ++i)
        if (i < sps) {
            cw[i] = *(const uint4*)(wrow + (long)(sub0 + i) * kHcfSub + wave * 16);
            cs[i] = wsc[sub0 + i] * 256.0f;
        }

    const int sr = tid >> 4, sk = (tid & 15) * 8;
    const bool doinj = injw != nullptr && ct == 0;
    float ip[RT][kHcfMaxHc];
    v8f acc[RT];
#pragma unroll
    for (int p = 0; p < RT; ++p) {
        acc[p] = (v8f)(0.0f);
#pragma unroll
        for (int cc = 0; cc < kHcfMaxHc; ++cc) ip[p][cc] = 0.0f;
    }

#pragma unroll
    for (int i = 0; i < kHcfSubMax; ++i) {
        if (i >= sps) break;
        uint16_t* nb = Nb + (i & 1) * NB;
        const long k0 = (long)(sub0 + i) * kHcfSub + sk;
        const int c = (int)(k0 / n);
        const float4 g0 = *(const float4*)(gain + k0), g1 = *(const float4*)(gain + k0 + 4);
        const float gg[8] = { g0.x + wadd, g0.y + wadd, g0.z + wadd, g0.w + wadd,
                              g1.x + wadd, g1.y + wadd, g1.z + wadd, g1.w + wadd };
#pragma unroll
        for (int p = 0; p < RT; ++p) {
            const int m = sr + 16 * p;
            uint32_t ad[4] = { 0u, 0u, 0u, 0u };
            if (HCF_EXP_NOH == 0 && m < rows) {
                const float sm = sc[m * kHcfMaxHc + c];
                const uint4 hv = *(const uint4*)(h + (long)m * hrow + k0);
                const uint32_t hw[4] = { hv.x, hv.y, hv.z, hv.w };
                float nv[8];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    nv[2 * e]     = hcf_n(hw[e] & 0xffffu, sm, gg[2 * e]);
                    nv[2 * e + 1] = hcf_n(hw[e] >> 16, sm, gg[2 * e + 1]);
                    ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
                }
                if (doinj)
                    for (int cc = 0; cc < hc; ++cc) {
                        const uint4 iv = *(const uint4*)(injw + (long)cc * HN + k0);
                        const uint32_t iw[4] = { iv.x, iv.y, iv.z, iv.w };
                        float t = ip[p][cc];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            t += nv[2 * e] * bf16_to_f32((uint16_t)iw[e]);
                            t += nv[2 * e + 1] * bf16_to_f32((uint16_t)(iw[e] >> 16));
                        }
                        ip[p][cc] = t;
                    }
            }
            *(uint4*)(nb + m * NP + sk) = make_uint4(ad[0], ad[1], ad[2], ad[3]);
        }
        __syncthreads();
        const float csi = cs[i];
        uint32_t bd[8];
        hcf_codes16(cw[i], bd);
        const v16hf b = hcf_frag(bd);
#pragma unroll
        for (int p = 0; p < RT; ++p) {
            const uint16_t* ap = nb + (p * 16 + col) * NP + wave * 16;
            union { uint4 w[2]; v16hf f; } a;
            a.w[0] = ((const uint4*)ap)[0];
            a.w[1] = ((const uint4*)ap)[1];
            const v8f t = r2d::mma(a.f, b, (v8f)(0.0f));
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[p][e] = fmaf(csi, t[e], acc[p][e]);
        }
    }

    float* Ps = P + (long)s * pslice;
    if (doinj)
#pragma unroll
        for (int p = 0; p < RT; ++p)
            for (int cc = 0; cc < hc; ++cc) {
                float v = ip[p][cc];
                v = r2d_dpp_xor_add<0x168>(v);
                v = r2d_dpp_xor_add<0x164>(v);
                v = r2d_dpp_xor_add<0x162>(v);
                v = r2d_dpp_xor_add<0x161>(v);
                const int m = sr + 16 * p;
                if ((tid & 15) == 0 && m < rows) Ps[(long)m * pw + lr + cc] = v;
            }
    __syncthreads();
    float* red = (float*)lds;                      /* [8][RT][8][32], over the N buffers */
#pragma unroll
    for (int p = 0; p < RT; ++p)
#pragma unroll
        for (int e = 0; e < 8; ++e) red[((wave * RT + p) * 8 + e) * 32 + lane] = acc[p][e];
    __syncthreads();
    /* Wave w closes row tile w % RT's elements e with e % (8 / RT')... simply: each of the
     * RT*8*32 outputs is summed over the eight waves in order by one thread. */
    for (int o = tid; o < RT * 8 * 32; o += 256) {
        const int p = o / 256, e = (o / 32) & 7, ln = o & 31;
        float v = red[((0 * RT + p) * 8 + e) * 32 + ln];
#pragma unroll
        for (int w = 1; w < 8; ++w) v += red[((w * RT + p) * 8 + e) * 32 + ln];
        const int m = p * 16 + accRow(ln, e);
        if (m < rows) Ps[(long)m * pw + ct * 16 + (ln & 15)] = v;
    }
}

/* ---- decode at up to sixteen rows: N once, then a down product with no staging ------------
 * hcf_normdec_kernel is hcf_stats_kernel (the same sums in the same order, so the same scale)
 * that goes on to write the row's N for its stream, rounded as hcf_n rounds it and held as f16
 * (exact: bf16 values in f16's range), and the stream's inject dots over that N, closed over the
 * block in wave order. hcf_down_dec1_kernel is hcf_down_dec_kernel at one row tile with its A
 * fragments read straight from that N, every group's issued up front with the codes: the twenty
 * column-tile blocks of a slice no longer each normalise the slice behind a barrier a group, which
 * was a third of the kernel. The WMMA chain, the fold and the wave-order close are
 * hcf_down_dec_kernel's, so the partials are the same bits; the inject terms are summed in a
 * different order (per stream, then over the streams, in hcf_normdec_kernel). SPS is the slice's
 * groups (five at Flash-Next's 10240 / 128 over sixteen slices), fixed so the preloads take no
 * registers past it. */
/* A row a block, its HC streams side by side: stream c is threads [256c, 256c + 256), each running
 * hcf_stats_kernel's thread over the stream (the same chunks, sums and wave order). Every load --
 * the row's chunks, their gains and inject weights -- is issued before the first barrier. The
 * inject dots are closed here, over the streams in order, and written as the gate. */
template <int HC, bool WR = false, bool N_BF16 = false>
__device__ __forceinline__ void hcf_normdec_kernel_body(
    uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain, float wadd,
    const uint16_t* __restrict__ injw, float* __restrict__ sc, uint16_t* __restrict__ Nf,
    uint16_t* __restrict__ inj, long irow, int n, float eps,
    const uint16_t* __restrict__ y = nullptr, long yrow = 0,
    const uint16_t* __restrict__ injp = nullptr, long iprow = 0) {
    constexpr int HN_CH = 2;                       /* chunks a thread: n / 8 <= 512 */
    __shared__ float red[HC][8];
    __shared__ float ired[HC][HC][8];
    const int m = blockIdx.x, tid = threadIdx.x, c = tid >> 8, v = tid & 255;
    const int lane = tid & 31, wv = v >> 5;
    const int HN = HC * n, nch = n / 8;
    uint16_t* hr = h + (long)m * hrow + (long)c * n;
    const float g_injp = WR ? bf16_to_f32(injp[(long)m * iprow + c]) : 0.0f;
    uint4 hv[HN_CH];
    float4 g0[HN_CH], g1[HN_CH];
    uint4 iv[HN_CH][HC];
#pragma unroll
    for (int j = 0; j < HN_CH; ++j) {
        const int i = v + 256 * j;
        if (i < nch) {
            const long k0 = (long)c * n + i * 8;
            hv[j] = *(const uint4*)(hr + i * 8);
            if constexpr (WR) {
                const uint4 yv = *(const uint4*)(y + (long)m * yrow + i * 8);
                auto upd = [&](uint32_t hw, uint32_t yw) -> uint32_t {
                    const uint16_t h0 = f32_to_bf16(bf16_to_f32((uint16_t)hw) + g_injp * bf16_to_f32((uint16_t)yw));
                    const uint16_t h1 = f32_to_bf16(bf16_to_f32((uint16_t)(hw >> 16)) + g_injp * bf16_to_f32((uint16_t)(yw >> 16)));
                    return (uint32_t)h0 | ((uint32_t)h1 << 16);
                };
                hv[j] = make_uint4(upd(hv[j].x, yv.x), upd(hv[j].y, yv.y),
                                   upd(hv[j].z, yv.z), upd(hv[j].w, yv.w));
                *(uint4*)(hr + i * 8) = hv[j];
            }
            g0[j] = *(const float4*)(gain + k0);
            g1[j] = *(const float4*)(gain + k0 + 4);
            if (injw)
#pragma unroll
                for (int cc = 0; cc < HC; ++cc) iv[j][cc] = *(const uint4*)(injw + (long)cc * HN + k0);
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < HN_CH; ++j) {
        if (v + 256 * j >= nch) break;
        const uint32_t d[4] = { hv[j].x, hv[j].y, hv[j].z, hv[j].w };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float a = bf16_to_f32((uint16_t)d[e]), b = bf16_to_f32((uint16_t)(d[e] >> 16));
            ss += a * a;
            ss += b * b;
        }
    }
    ss = r2d_wave_sum(ss);
    if (lane == 0) red[c][wv] = ss;
    lds_barrier();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += red[c][i];
    const float sm = 1.0f / sqrtf(t / (float)n + eps);
    if (v == 0) sc[m * kHcfMaxHc + c] = sm;
    float ip[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) ip[cc] = 0.0f;
#pragma unroll
    for (int j = 0; j < HN_CH; ++j) {
        const int i = v + 256 * j;
        if (i >= nch) break;
        const long k0 = (long)c * n + i * 8;
        const uint32_t hw[4] = { hv[j].x, hv[j].y, hv[j].z, hv[j].w };
        const float gg[8] = { g0[j].x + wadd, g0[j].y + wadd, g0[j].z + wadd, g0[j].w + wadd,
                              g1[j].x + wadd, g1[j].y + wadd, g1[j].z + wadd, g1[j].w + wadd };
        float nv[8];
        uint32_t ad[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint16_t nb0 = f32_to_bf16(bf16_to_f32((uint16_t)(hw[e] & 0xffffu)) * sm * gg[2 * e]);
            const uint16_t nb1 = f32_to_bf16(bf16_to_f32((uint16_t)(hw[e] >> 16)) * sm * gg[2 * e + 1]);
            nv[2 * e]     = bf16_to_f32(nb0);
            nv[2 * e + 1] = bf16_to_f32(nb1);
            if constexpr (N_BF16)
                ad[e] = (uint32_t)nb0 | ((uint32_t)nb1 << 16);
            else
                ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
        }
        *(uint4*)(Nf + (long)m * HN + k0) = make_uint4(ad[0], ad[1], ad[2], ad[3]);
        if (injw)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const uint32_t iw[4] = { iv[j][cc].x, iv[j][cc].y, iv[j][cc].z, iv[j][cc].w };
                float u = ip[cc];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    u += nv[2 * e] * bf16_to_f32((uint16_t)iw[e]);
                    u += nv[2 * e + 1] * bf16_to_f32((uint16_t)(iw[e] >> 16));
                }
                ip[cc] = u;
            }
    }
    if (!inj) return;
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        float u = ip[cc];
        u = r2d_wave_sum(u);
        if (lane == 0) ired[cc][c][wv] = u;
    }
    lds_barrier();
    if (tid < HC) {
        float u = 0.0f;
        for (int cs = 0; cs < HC; ++cs)
#pragma unroll
            for (int i = 0; i < 8; ++i) u += ired[tid][cs][i];
        inj[(long)m * irow + tid] = f32_to_bf16(2.0f * hcf_sigmoid(u * (1.0f / (float)HC)));
    }
}

/* hcf_normdec_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <int HC, class CH = R2dUnchained, bool WR = false, bool N_BF16 = false>
__global__ __launch_bounds__(HC * 256)
void hcf_normdec_kernel(
    uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain, float wadd,
    const uint16_t* __restrict__ injw, float* __restrict__ sc, uint16_t* __restrict__ Nf,
    uint16_t* __restrict__ inj, long irow, int n, float eps,
    const uint16_t* __restrict__ y = nullptr, long yrow = 0,
    const uint16_t* __restrict__ injp = nullptr, long iprow = 0) {
    if (CH::on) r2d_chain_wait();
    hcf_normdec_kernel_body<HC, WR, N_BF16>(h, hrow, gain, wadd, injw, sc, Nf, inj, irow, n, eps,
                                            y, yrow, injp, iprow);
    if (CH::on) r2d_chain_done();
}

/* A four-rank decode step's connection write (exact all-reduce of the previous block's output
 * plus its hc_write) followed by this connection's normdec in one launch. Grid `rows` blocks of
 * 1024 threads (rows = 1..16): block b owns row b's 16B words, which is the same row this block's
 * normdec reads after a block barrier. The bytes are those of the separate ar_hc_write_4rank and
 * hcf_normdec_kernel launches, over either the shared host mailbox or the device peer slots. */
__device__ __forceinline__ int4 hcf_ar_vsum4(const int4* const* src, int k) {
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int4 v = src[r][k];
        const __hip_bfloat16* pv = reinterpret_cast<const __hip_bfloat16*>(&v);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += r2d_ar_to_f(pv[j]);
    }
    int4 o;
    __hip_bfloat16* po = reinterpret_cast<__hip_bfloat16*>(&o);
#pragma unroll
    for (int j = 0; j < 8; ++j) r2d_ar_from_f(acc[j], po[j]);
    return o;
}

__device__ __forceinline__ int4 hcf_ar_vsum4_vals(const int4& v0, const int4& v1,
                                                  const int4& v2, const int4& v3) {
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
    const int4 vs[4] = { v0, v1, v2, v3 };
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const __hip_bfloat16* pv = reinterpret_cast<const __hip_bfloat16*>(&vs[r]);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += r2d_ar_to_f(pv[j]);
    }
    int4 o;
    __hip_bfloat16* po = reinterpret_cast<__hip_bfloat16*>(&o);
#pragma unroll
    for (int j = 0; j < 8; ++j) r2d_ar_from_f(acc[j], po[j]);
    return o;
}

/* Preload normdec inputs (overlapped with peer PCIe flight after r2d_ar_publish). */
template <int HC>
__device__ __forceinline__ void hcf_normdec_preload(
    const uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain,
    const uint16_t* __restrict__ injw, int n, int m, int tid,
    uint4 (&hv)[2], float4 (&g0)[2], float4 (&g1)[2], uint4 (&iv)[2][HC]) {
    const int c = tid >> 8, v = tid & 255;
    const int HN = HC * n, nch = n / 8;
    const uint16_t* hr = h + (long)m * hrow + (long)c * n;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = v + 256 * j;
        if (i < nch) {
            const long k0 = (long)c * n + i * 8;
            hv[j] = *(const uint4*)(hr + i * 8);
            g0[j] = *(const float4*)(gain + k0);
            g1[j] = *(const float4*)(gain + k0 + 4);
            if (injw)
#pragma unroll
                for (int cc = 0; cc < HC; ++cc) iv[j][cc] = *(const uint4*)(injw + (long)cc * HN + k0);
        }
    }
}

/* Fuse hc_write (using exact r2d_ar_hc_write_word f2bf round-half-away!) from LDS s_y into the
 * preloaded hv[], write h once, and complete hcf_normdec_kernel_body<4, false, false>. */
template <int HC>
__device__ __forceinline__ void hcf_normdec_finish_from_sy(
    uint16_t* __restrict__ h, long hrow, float wadd,
    const uint16_t* __restrict__ injw, float* __restrict__ sc, uint16_t* __restrict__ Nf,
    uint16_t* __restrict__ inj_out, long irow_out,
    const uint16_t* __restrict__ inj_prev, long iprow,
    const int4* s_y, int n, float eps, int m, int tid,
    uint4 (&hv)[2], const float4 (&g0)[2], const float4 (&g1)[2], const uint4 (&iv)[2][HC]) {
    constexpr int HN_CH = 2;
    __shared__ float red[HC][8];
    __shared__ float ired[HC][HC][8];
    const int c = tid >> 8, v = tid & 255;
    const int lane = tid & 31, wv = v >> 5;
    const int HN = HC * n, nch = n / 8;
    uint16_t* hr = h + (long)m * hrow + (long)c * n;
    const float g_injp = bf2f(inj_prev[(long)m * iprow + c]);
#pragma unroll
    for (int j = 0; j < HN_CH; ++j) {
        const int i = v + 256 * j;
        if (i < nch) {
            const int4 yv = s_y[i];
            auto upd = [&](uint32_t hw, uint32_t yw) -> uint32_t {
                const uint16_t h0 = f2bf(bf2f((uint16_t)hw) + g_injp * bf2f((uint16_t)yw));
                const uint16_t h1 = f2bf(bf2f((uint16_t)(hw >> 16)) + g_injp * bf2f((uint16_t)(yw >> 16)));
                return (uint32_t)h0 | ((uint32_t)h1 << 16);
            };
            hv[j] = make_uint4(upd(hv[j].x, (uint32_t)yv.x), upd(hv[j].y, (uint32_t)yv.y),
                               upd(hv[j].z, (uint32_t)yv.z), upd(hv[j].w, (uint32_t)yv.w));
            *(uint4*)(hr + i * 8) = hv[j];
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < HN_CH; ++j) {
        if (v + 256 * j >= nch) break;
        const uint32_t d[4] = { hv[j].x, hv[j].y, hv[j].z, hv[j].w };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float a = bf16_to_f32((uint16_t)d[e]), b = bf16_to_f32((uint16_t)(d[e] >> 16));
            ss += a * a;
            ss += b * b;
        }
    }
    ss = r2d_wave_sum(ss);
    if (lane == 0) red[c][wv] = ss;
    lds_barrier();
    float t = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += red[c][i];
    const float sm = 1.0f / sqrtf(t / (float)n + eps);
    if (v == 0) sc[m * kHcfMaxHc + c] = sm;
    float ip[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) ip[cc] = 0.0f;
#pragma unroll
    for (int j = 0; j < HN_CH; ++j) {
        const int i = v + 256 * j;
        if (i >= nch) break;
        const long k0 = (long)c * n + i * 8;
        const uint32_t hw[4] = { hv[j].x, hv[j].y, hv[j].z, hv[j].w };
        const float gg[8] = { g0[j].x + wadd, g0[j].y + wadd, g0[j].z + wadd, g0[j].w + wadd,
                              g1[j].x + wadd, g1[j].y + wadd, g1[j].z + wadd, g1[j].w + wadd };
        float nv[8];
        uint32_t ad[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint16_t nb0 = f32_to_bf16(bf16_to_f32((uint16_t)(hw[e] & 0xffffu)) * sm * gg[2 * e]);
            const uint16_t nb1 = f32_to_bf16(bf16_to_f32((uint16_t)(hw[e] >> 16)) * sm * gg[2 * e + 1]);
            nv[2 * e]     = bf16_to_f32(nb0);
            nv[2 * e + 1] = bf16_to_f32(nb1);
            ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
        }
        *(uint4*)(Nf + (long)m * HN + k0) = make_uint4(ad[0], ad[1], ad[2], ad[3]);
        if (injw)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const uint32_t iw[4] = { iv[j][cc].x, iv[j][cc].y, iv[j][cc].z, iv[j][cc].w };
                float u = ip[cc];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    u += nv[2 * e] * bf16_to_f32((uint16_t)iw[e]);
                    u += nv[2 * e + 1] * bf16_to_f32((uint16_t)(iw[e] >> 16));
                }
                ip[cc] = u;
            }
    }
    if (!inj_out) return;
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        float u = ip[cc];
        u = r2d_wave_sum(u);
        if (lane == 0) ired[cc][c][wv] = u;
    }
    lds_barrier();
    if (tid < HC) {
        float u = 0.0f;
        for (int cs = 0; cs < HC; ++cs)
#pragma unroll
            for (int i = 0; i < 8; ++i) u += ired[tid][cs][i];
        inj_out[(long)m * irow_out + tid] = f32_to_bf16(2.0f * hcf_sigmoid(u * (1.0f / (float)HC)));
    }
}

template <class CH>
__global__ __launch_bounds__(1024)
void hcf_ar_normdec_kernel(
    int4* __restrict__ y4, R2dArWidePeers<int4, 3> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    const uint16_t* __restrict__ inj_prev, long iprow,
    uint16_t* __restrict__ h, long hrow,
    const float* __restrict__ gain, float wadd,
    const uint16_t* __restrict__ injw,
    float* __restrict__ sc, uint16_t* __restrict__ Nf,
    uint16_t* __restrict__ inj_out, long irow_out,
    int n, float eps, int slot_stride16, int rank,
    int drain, int acq, int pub, long long* gate, unsigned int* gate_ctr) {
    if (CH::on) r2d_chain_wait();
    constexpr int NPEERS = 3;
    const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ int4 s_y[512];
    const long long gate_word = r2d_ar_link_word(gate, (unsigned int)tid);
    r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;

    const int wpr = n >> 3;
    const int start = b * wpr, end = start + wpr;
    int4* ps[NPEERS];
#pragma unroll
    for (int step = 0; step < NPEERS; ++step) {
        const int target = rank ^ (step + 1);
        const int p = target < rank ? target : target - 1;
        ps[step] = peers.scratch[p] + ((size_t)parity * 4 + rank) * (size_t)slot_stride16;
    }
    const bool shared_mb = (peers.scratch[0] == my_base);
    if (wpr <= 512) {
        int4 my_val{};
        if (tid < wpr) {
            const int k = start + tid;
            my_val = y4[k];
            if (shared_mb) {
                int4* dst = peers.scratch[0] + ((size_t)parity * 4 + rank) * (size_t)slot_stride16;
                dst[k] = my_val;
            } else {
#pragma unroll
                for (int p = 0; p < NPEERS; ++p) ps[p][k] = my_val;
            }
        }
        r2d_ar_publish<4>(peers, b, rank, 2u * s, drain, pub);

        uint4 hv[2];
        float4 g0[2], g1[2];
        uint4 iv[2][4];
        hcf_normdec_preload<4>(h, hrow, gain, injw, n, b, tid, hv, g0, g1, iv);

        r2d_ar_await<4>(peers, my_flags, b, 2u * s, acq);
        r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)gridDim.x, (unsigned int)tid);

        if (tid < wpr) {
            const int k = start + tid;
            const int pr0 = (0 < rank) ? 0 : 1;
            const int pr1 = (1 < rank) ? 1 : 2;
            const int pr2 = (2 < rank) ? 2 : 3;
            const int4 p0 = my_base[((size_t)parity * 4 + pr0) * (size_t)slot_stride16 + k];
            const int4 p1 = my_base[((size_t)parity * 4 + pr1) * (size_t)slot_stride16 + k];
            const int4 p2 = my_base[((size_t)parity * 4 + pr2) * (size_t)slot_stride16 + k];
            const int4 v0 = (rank == 0) ? my_val : p0;
            const int4 v1 = (rank == 1) ? my_val : ((rank < 1) ? p0 : p1);
            const int4 v2 = (rank == 2) ? my_val : ((rank < 2) ? p1 : p2);
            const int4 v3 = (rank == 3) ? my_val : p2;
            const int4 v = hcf_ar_vsum4_vals(v0, v1, v2, v3);
            y4[k] = v;
            s_y[tid] = v;
        }
        lds_barrier();
        hcf_normdec_finish_from_sy<4>(h, hrow, wadd, injw, sc, Nf, inj_out, irow_out,
                                      inj_prev, iprow, s_y, n, eps, b, tid, hv, g0, g1, iv);
    } else {
        /* Fallback for wpr > 512 (currently unreachable from hcf_launch, which enforces n / 8 <= 512). */
        if (shared_mb) {
            int4* dst = peers.scratch[0] + ((size_t)parity * 4 + rank) * (size_t)slot_stride16;
            for (int k = start + tid; k < end; k += nt) dst[k] = y4[k];
        } else {
            for (int k = start + tid; k < end; k += nt) {
                const int4 v = y4[k];
#pragma unroll
                for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
            }
        }

        r2d_ar_handshake<4>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
        r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)gridDim.x, (unsigned int)tid);

        const int4* src[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
            src[r] = (r == rank) ? (const int4*)y4
                                 : (my_base + ((size_t)parity * 4 + r) * (size_t)slot_stride16);
        for (int k = start + tid; k < end; k += nt) {
            const int4 v = hcf_ar_vsum4(src, k);
            y4[k] = v;
            const int row = k / wpr, i0 = (k - row * wpr) * 8;
            r2d_ar_hc_write_word(inj_prev, h, row, i0, n, 4, iprow, hrow,
                                 reinterpret_cast<const unsigned short*>(&v));
        }
        __threadfence_block();
        __syncthreads();
        hcf_normdec_kernel_body<4, false, false>(h, hrow, gain, wadd, injw, sc, Nf, inj_out, irow_out,
                                                 n, eps);
    }
    if (CH::on) r2d_chain_done();
}

/* Four-rank decode MoE gather + exact all-reduce + hc_write + this connection's normdec in one
 * launch. Grid `rows` blocks of 1024 threads (rows = 1..16): block b builds the 1-row slot table
 * in LDS, gathers row b, exchanges via shared host mailbox (or peer slots), reduces + writes h,
 * and runs hcf_normdec_kernel_body for row b. */
template <class CH>
__global__ __launch_bounds__(1024)
void hcf_ar_gather_normdec_kernel(
    int4* __restrict__ y4, R2dArWidePeers<int4, 3> peers, const int4* __restrict__ my_base,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    const uint16_t* __restrict__ inj_prev, long iprow,
    uint16_t* __restrict__ h, long hrow,
    const float* __restrict__ gain, float wadd,
    const uint16_t* __restrict__ injw,
    float* __restrict__ sc, uint16_t* __restrict__ Nf,
    uint16_t* __restrict__ inj_out, long irow_out,
    int n, float eps, int slot_stride16, int rank,
    int drain, int acq, int pub, R2dArGather G, long long* gate, unsigned int* gate_ctr) {
    if (CH::on) r2d_chain_wait();
    constexpr int NPEERS = 3;
    const int b = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    __shared__ unsigned int s_seq, s_slot;
    __shared__ int   s_i[R2D_ARG_SLOTS];
    __shared__ float s_w[R2D_ARG_SLOTS];
    __shared__ float s_g[1];
    __shared__ int4  s_y[512];
    const int K = G.top_k;
    for (int x = tid; x < K; x += nt) s_i[x] = -1;
    const long long gate_word = r2d_ar_link_word(gate, (unsigned int)tid);
    r2d_ar_seq_take(seq_ctrs, R2D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);
    const unsigned int s = s_seq;
    const int parity = (int)s_slot;
    const int lo = b * K, hi = lo + K;
    for (int i = tid; i < G.T; i += nt) {
        const int f = G.sorted[i];
        if (f >= lo && f < hi) s_i[f - lo] = i;
    }
    for (int x = tid; x < K; x += nt)
        s_w[x] = bf2f(G.ew[(long)b * G.ew_ld + x]);
    if (G.sh && tid == 0) {
        const float v0 = bf2f(G.sg[(long)b * G.sg_ld]);
        s_g[0] = G.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
    }
    lds_barrier();

    const int wpr = n >> 3;
    const int start = b * wpr, end = start + wpr;
    int4* ps[NPEERS];
#pragma unroll
    for (int step = 0; step < NPEERS; ++step) {
        const int target = rank ^ (step + 1);
        const int p = target < rank ? target : target - 1;
        ps[step] = peers.scratch[p] + ((size_t)parity * 4 + rank) * (size_t)slot_stride16;
    }
    const bool shared_mb = (peers.scratch[0] == my_base);
    int4* dst_mb = peers.scratch[0] + ((size_t)parity * 4 + rank) * (size_t)slot_stride16;
    if (wpr <= 512) {
        int4 my_val{};
        if (tid < wpr) {
            const int k = start + tid;
            const int i0 = tid * 8;
            my_val = r2d_ar_gather_word<false>(G, nullptr, s_i, s_w, s_g, b, 0, i0);
            if (shared_mb) {
                dst_mb[k] = my_val;
            } else {
#pragma unroll
                for (int p = 0; p < NPEERS; ++p) ps[p][k] = my_val;
            }
        }
        r2d_ar_publish<4>(peers, b, rank, 2u * s, drain, pub);

        uint4 hv[2];
        float4 g0[2], g1[2];
        uint4 iv[2][4];
        hcf_normdec_preload<4>(h, hrow, gain, injw, n, b, tid, hv, g0, g1, iv);

        r2d_ar_await<4>(peers, my_flags, b, 2u * s, acq);
        r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)gridDim.x, (unsigned int)tid);

        if (tid < wpr) {
            const int k = start + tid;
            const int pr0 = (0 < rank) ? 0 : 1;
            const int pr1 = (1 < rank) ? 1 : 2;
            const int pr2 = (2 < rank) ? 2 : 3;
            const int4 p0 = my_base[((size_t)parity * 4 + pr0) * (size_t)slot_stride16 + k];
            const int4 p1 = my_base[((size_t)parity * 4 + pr1) * (size_t)slot_stride16 + k];
            const int4 p2 = my_base[((size_t)parity * 4 + pr2) * (size_t)slot_stride16 + k];
            const int4 v0 = (rank == 0) ? my_val : p0;
            const int4 v1 = (rank == 1) ? my_val : ((rank < 1) ? p0 : p1);
            const int4 v2 = (rank == 2) ? my_val : ((rank < 2) ? p1 : p2);
            const int4 v3 = (rank == 3) ? my_val : p2;
            const int4 v = hcf_ar_vsum4_vals(v0, v1, v2, v3);
            y4[k] = v;
            s_y[tid] = v;
        }
        lds_barrier();
        hcf_normdec_finish_from_sy<4>(h, hrow, wadd, injw, sc, Nf, inj_out, irow_out,
                                      inj_prev, iprow, s_y, n, eps, b, tid, hv, g0, g1, iv);
    } else {
        /* Fallback for wpr > 512 (currently unreachable from hcf_launch, which enforces n / 8 <= 512). */
        for (int k = start + tid; k < end; k += nt) {
            const int i0 = (k - start) * 8;
            const int4 out = r2d_ar_gather_word<false>(G, nullptr, s_i, s_w, s_g, b, 0, i0);
            y4[k] = out;
            if (shared_mb) {
                dst_mb[k] = out;
            } else {
#pragma unroll
                for (int p = 0; p < NPEERS; ++p) ps[p][k] = out;
            }
        }

        r2d_ar_handshake<4>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);
        r2d_ar_link_landed(gate, gate_word, gate_ctr, (unsigned int)gridDim.x, (unsigned int)tid);

        const int4* src[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
            src[r] = (r == rank) ? (const int4*)y4
                                 : (my_base + ((size_t)parity * 4 + r) * (size_t)slot_stride16);
        for (int k = start + tid; k < end; k += nt) {
            const int4 v = hcf_ar_vsum4(src, k);
            y4[k] = v;
            const int i0 = (k - start) * 8;
            r2d_ar_hc_write_word(inj_prev, h, b, i0, n, 4, iprow, hrow,
                                 reinterpret_cast<const unsigned short*>(&v));
        }
        __threadfence_block();
        __syncthreads();
        hcf_normdec_kernel_body<4, false, false>(h, hrow, gain, wadd, injw, sc, Nf, inj_out, irow_out,
                                                 n, eps);
    }
    if (CH::on) r2d_chain_done();
}

__global__ void hc_write_inplace_kernel(
    uint16_t* __restrict__ h, long hrow, const uint16_t* __restrict__ y, long yrow,
    const uint16_t* __restrict__ injp, long iprow, long n, int hc, long rows) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long total = rows * (long)hc * n;
    if (idx >= total) return;
    const long k = idx % n;
    const long rem = idx / n;
    const int c = (int)(rem % hc);
    const long m = rem / hc;
    const float g = bf16_to_f32(injp[m * iprow + c]);
    const float hv = bf16_to_f32(h[m * hrow + (long)c * n + k]);
    const float yv = bf16_to_f32(y[m * yrow + k]);
    h[m * hrow + (long)c * n + k] = f32_to_bf16(hv + g * yv);
}

template <int MR, int SPS, bool EXACT_MR = false>
__device__ __forceinline__ void hcf_down_dec1_kernel_body(
    const uint16_t* __restrict__ Nf, const uint8_t* __restrict__ down, long dld,
    float* __restrict__ P, long pslice, int pw, int rows, int HN) {
    const int ct = blockIdx.x, s = blockIdx.y;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int col0 = ct * 16 + 2 * wave, col1 = col0 + 1;
    const int sub0 = s * SPS;
    const uint8_t* wrow0 = down + (long)col0 * dld;
    const uint8_t* wrow1 = down + (long)col1 * dld;
    const float* wsc0 = (const float*)(wrow0 + HN);
    const float* wsc1 = (const float*)(wrow1 + HN);

    uint32_t cw0[SPS], cw1[SPS];
    float cs0[SPS], cs1[SPS];
#pragma unroll
    for (int i = 0; i < SPS; ++i) {
        const long k = (long)(sub0 + i) * kHcfSub + lane * 4;
        cw0[i] = *(const uint32_t*)(wrow0 + k);
        cw1[i] = *(const uint32_t*)(wrow1 + k);
        cs0[i] = wsc0[sub0 + i] * 256.0f;
        cs1[i] = wsc1[sub0 + i] * 256.0f;
    }

    float acc0[MR], acc1[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    auto step_i = [&](int i) {
        const long k = (long)(sub0 + i) * kHcfSub + lane * 4;
        uint32_t b00, b01, b10, b11;
        r2d_hcf::e4m3x4(cw0[i], b00, b01);
        r2d_hcf::e4m3x4(cw1[i], b10, b11);
        constexpr int MB = (MR <= 4) ? MR : 4;
#pragma unroll
        for (int m0 = 0; m0 < MR; m0 += MB) {
            uint2 av[MB];
#pragma unroll
            for (int dm = 0; dm < MB && m0 + dm < MR; ++dm) {
                const int m = m0 + dm;
                const int rm = (EXACT_MR || MR == 1 || m < rows) ? m : 0;
                av[dm] = *(const uint2*)(Nf + (long)rm * HN + k);
            }
#pragma unroll
            for (int dm = 0; dm < MB && m0 + dm < MR; ++dm) {
                const int m = m0 + dm;
                if (EXACT_MR || MR == 1 || m < rows) {
                    const uint2 a = av[dm];
                    acc0[m] = fmaf(cs0[i], r2d_hcf::fdot2(a.x, b00, r2d_hcf::fdot2_zero(a.y, b01)), acc0[m]);
                    acc1[m] = fmaf(cs1[i], r2d_hcf::fdot2(a.x, b10, r2d_hcf::fdot2_zero(a.y, b11)), acc1[m]);
                }
            }
        }
    };
#pragma unroll
    for (int i = 0; i < SPS; ++i) step_i(i);
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        if (EXACT_MR || MR == 1 || m < rows) {
            float v0 = acc0[m], v1 = acc1[m];
            v0 = r2d_wave_sum(v0);
            v1 = r2d_wave_sum(v1);
            if (lane == 0) {
                float* Ps = P + (long)s * pslice;
                *(float2*)(&Ps[(long)m * pw + col0]) = make_float2(v0, v1);
            }
        }
    }
}

/* hcf_down_dec1_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <int MR, int SPS, class CH = R2dUnchained, bool EXACT_MR = false>
__global__ __launch_bounds__(256)
void hcf_down_dec1_kernel(
    const uint16_t* __restrict__ Nf, const uint8_t* __restrict__ down, long dld,
    float* __restrict__ P, long pslice, int pw, int rows, int HN) {
    if (CH::on) r2d_chain_wait();
    hcf_down_dec1_kernel_body<MR, SPS, EXACT_MR>(Nf, down, dld, P, pslice, pw, rows, HN);
    if (CH::on) r2d_chain_done();
}

__device__ __forceinline__ void hcf_wave_lds_wait() {
#if defined(__GFX12__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

/* Native non-DPP v_dot2c_f32_f16 down product for rows = 17..64 (BM = 32 or 64). */
template <int BM, int SPS, class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void hcf_down_dec_f16_kernel(
    const uint16_t* __restrict__ Nf, const uint8_t* __restrict__ down, long dld,
    float* __restrict__ P, long pslice, int pw, int rows, int HN) {
    if (CH::on) r2d_chain_wait();
    __shared__ union {
        struct {
            uint32_t sA[8][8][BM];
            uint32_t sB[8][8][16];
            float    sCs[8][16];
        } st;
        float red[8][BM][16];
    } sm;
    const int ct = blockIdx.x, s = blockIdx.y, m0 = blockIdx.z * BM;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int lm = lane >> 3, ln = lane & 7;
    const int sub0 = s * SPS;
    constexpr int RM = BM / 4;

    float acc[RM][2];
#pragma unroll
    for (int r = 0; r < RM; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; }

#pragma unroll 1
    for (int i = 0; i < SPS; ++i) {
        const long k0 = (long)(sub0 + i) * kHcfSub + wave * 16;
        if (lane < 16) {
            const uint8_t* wrow = down + (long)(ct * 16 + lane) * dld;
            const uint4 cw = *(const uint4*)(wrow + k0);
            uint32_t bd[8];
            hcf_codes16(cw, bd);
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) sm.st.sB[wave][kp][lane] = bd[kp];
            sm.st.sCs[wave][lane] = ((const float*)(wrow + HN))[sub0 + i] * 256.0f;
        }
#pragma unroll
        for (int ri = 0; ri < BM / 32; ++ri) {
            const int row = ri * 32 + lane;
            const int m = m0 + row;
            const uint4 av = (m < rows)
                ? *(const uint4*)(Nf + (long)m * HN + k0)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 av1 = (m < rows)
                ? *(const uint4*)(Nf + (long)m * HN + k0 + 8)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.st.sA[wave][0][row] = av.x;  sm.st.sA[wave][1][row] = av.y;
            sm.st.sA[wave][2][row] = av.z;  sm.st.sA[wave][3][row] = av.w;
            sm.st.sA[wave][4][row] = av1.x; sm.st.sA[wave][5][row] = av1.y;
            sm.st.sA[wave][6][row] = av1.z; sm.st.sA[wave][7][row] = av1.w;
        }
        hcf_wave_lds_wait();
        const float cs0 = sm.st.sCs[wave][ln * 2 + 0];
        const float cs1 = sm.st.sCs[wave][ln * 2 + 1];
        float t[RM][2];
#pragma unroll
        for (int r = 0; r < RM; ++r) { t[r][0] = 0.0f; t[r][1] = 0.0f; }
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            const uint2 b2 = *(const uint2*)&sm.st.sB[wave][kp][ln * 2];
#pragma unroll
            for (int rb = 0; rb < BM / 16; ++rb) {
                const uint4 a4 = *(const uint4*)&sm.st.sA[wave][kp][rb * 16 + lm * 4];
                const uint32_t au[4] = { a4.x, a4.y, a4.z, a4.w };
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    t[rb * 4 + r][0] = r2d_hcf::fdot2(au[r], b2.x, t[rb * 4 + r][0]);
                    t[rb * 4 + r][1] = r2d_hcf::fdot2(au[r], b2.y, t[rb * 4 + r][1]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            acc[r][0] = fmaf(cs0, t[r][0], acc[r][0]);
            acc[r][1] = fmaf(cs1, t[r][1], acc[r][1]);
        }
        hcf_wave_lds_wait();
    }
    lds_barrier();

#pragma unroll
    for (int rb = 0; rb < BM / 16; ++rb) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sm.red[wave][rb * 16 + lm * 4 + r][ln * 2 + 0] = acc[rb * 4 + r][0];
            sm.red[wave][rb * 16 + lm * 4 + r][ln * 2 + 1] = acc[rb * 4 + r][1];
        }
    }
    lds_barrier();
    float* Ps = P + (long)s * pslice;
    for (int o = tid; o < BM * 16; o += 256) {
        const int ml = o >> 4, c = o & 15, m = m0 + ml;
        if (m < rows) {
            float v = sm.red[0][ml][c];
#pragma unroll
            for (int w = 1; w < 8; ++w) v += sm.red[w][ml][c];
            Ps[(long)m * pw + ct * 16 + c] = v;
        }
    }
    if (CH::on) r2d_chain_done();
}

/* ---- the down product, prefill form: a block a (64 rows, stream), the stream its K slice ---
 * A 64-wide k tile at a time, half a scale group: a thread stages N for one row (sixteen k, as
 * f16) and its inject terms, and decodes five sixteen-code chunks of the tile's codes to f16 with
 * their column's scale (times 2^8) folded in, as W_up's plane holds its weights; the next tile is
 * loaded while this one multiplies. Wave w owns row tiles 2(w%2) and 2(w%2)+1 and five column
 * tiles from (w/2)*5. Decoding a code once at staging, rather than in both waves that build a
 * fragment from it, halves the kernel's VALU work and outweighs the occupancy the larger tile
 * costs (two blocks a WGP instead of three): 300 against 350 us a 1024-row slice. Folding the
 * norm scales in as well (each wave first reducing eight of the block's rows, in
 * hcf_stats_kernel's order) measured slower: nothing else runs while those DRAM reads land. A
 * wave-a-row form of hcf_stats_kernel itself measured no faster (both run near DRAM speed). */
template <int LR>
__global__ __launch_bounds__(256) void hcf_down_pf_kernel(
    const uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain, float wadd,
    const float* __restrict__ sc, const uint8_t* __restrict__ down, long dld,
    const uint16_t* __restrict__ injw, float* __restrict__ P, long pslice, int pw,
    int rows, int n, int hc, int HN, int lr) {
    constexpr int KT = 64, AP = KT + 8, BP = KT + 8;       /* k tile; LDS pitches (halves) */
    constexpr int TPW = LR / 64;                           /* column tiles a wave */
    constexpr int NBC = (LR * (KT / 16) + 255) / 256;      /* code chunks a thread stages */
    __shared__ __attribute__((aligned(16))) uint16_t sA[64 * AP];
    __shared__ __attribute__((aligned(16))) uint16_t sB[LR * BP];
    const int c = blockIdx.y, m0 = blockIdx.x * 64;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15;
    const int sw = __builtin_amdgcn_readfirstlane(wave);
    const int rp = sw & 1, cb = sw >> 1;                   /* row tiles 2rp, 2rp+1; col tiles cb*TPW.. */
    const long kc = (long)c * n;

    /* Staging: wave w takes sixteen k (w%4) of rows (w/4)*32 + lane, so its gains and inject
     * weights are wave-uniform and come through the scalar cache. */
    const int ar = (sw >> 2) * 32 + lane, ak = (sw & 3) * 16, am = m0 + ar;
    const bool arow = am < rows;
    const uint16_t* ahp = h + (long)(arow ? am : 0) * hrow + kc + ak;
    const float* agp = gain + kc + ak;
    const int last = LR * (KT / 16) - 1;

    r2d_u32x4 rh0, rh1, rb[NBC];
    float rbs[NBC];
#define HCF_PFLOAD(KT_)                                                                            \
    do {                                                                                           \
        const int k0 = (KT_) * KT;                                                                 \
        rh0 = arow ? *(const r2d_u32x4*)(ahp + k0) : (r2d_u32x4)0u;                              \
        rh1 = arow ? *(const r2d_u32x4*)(ahp + k0 + 8) : (r2d_u32x4)0u;                          \
        for (int i = 0; i < NBC; ++i) {                                                            \
            const int qd = min(tid + 256 * i, last);                                               \
            const uint8_t* rowp = down + (long)(qd >> 2) * dld;                                    \
            rb[i] = *(const r2d_u32x4*)(rowp + kc + k0 + (qd & 3) * 16);                          \
            rbs[i] = ((const float*)(rowp + HN))[(kc + k0) >> 7];                                  \
        }                                                                                          \
    } while (0)

    const float as = arow ? sc[am * kHcfMaxHc + c] : 0.0f;
    HCF_PFLOAD(0);

    v8f acc[2][TPW];
#pragma unroll
    for (int r2 = 0; r2 < 2; ++r2)
#pragma unroll
        for (int i = 0; i < TPW; ++i) acc[r2][i] = (v8f)(0.0f);
    float ip[kHcfMaxHc] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const int nk = n / KT;
    for (int kt = 0; kt < nk; ++kt) {
        __syncthreads();
        {
            const uint32_t hw[8] = { rh0.x, rh0.y, rh0.z, rh0.w, rh1.x, rh1.y, rh1.z, rh1.w };
            float g[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) g[e] = agp[kt * KT + e];
            float nv[16];
            uint32_t ad[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                nv[2 * e]     = hcf_n(hw[e] & 0xffffu, as, g[2 * e] + wadd);
                nv[2 * e + 1] = hcf_n(hw[e] >> 16, as, g[2 * e + 1] + wadd);
                ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
            }
            *(r2d_u32x4*)(sA + ar * AP + ak) = (r2d_u32x4){ ad[0], ad[1], ad[2], ad[3] };
            *(r2d_u32x4*)(sA + ar * AP + ak + 8) = (r2d_u32x4){ ad[4], ad[5], ad[6], ad[7] };
            if (injw)
#pragma unroll
                for (int cc = 0; cc < kHcfMaxHc; ++cc)
                    if (cc < hc) {
                        /* injw is small and stays in L2; loaded here rather than prefetched. */
                        const uint16_t* ipp = injw + (long)cc * HN + kc + kt * KT + ak;
                        const r2d_u32x4 i0 = ((const r2d_u32x4*)ipp)[0], i1 = ((const r2d_u32x4*)ipp)[1];
                        const uint32_t iw[8] = { i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w };
                        float t = ip[cc];
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            t += nv[2 * e] * bf16_to_f32((uint16_t)iw[e]);
                            t += nv[2 * e + 1] * bf16_to_f32((uint16_t)(iw[e] >> 16));
                        }
                        ip[cc] = t;
                    }
            typedef _Float16 h2 __attribute__((ext_vector_type(2)));
#pragma unroll
            for (int i = 0; i < NBC; ++i) {
                const int qd = min(tid + 256 * i, last);
                const _Float16 wsh = (_Float16)(rbs[i] * 256.0f);
                const h2 ws2 = { wsh, wsh };
                uint32_t bd[8];
                hcf_codes16(make_uint4(rb[i].x, rb[i].y, rb[i].z, rb[i].w), bd);
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    bd[q] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, bd[q]) * ws2);
                uint16_t* dst = sB + (qd >> 2) * BP + (qd & 3) * 16;
                ((r2d_u32x4*)dst)[0] = (r2d_u32x4){ bd[0], bd[1], bd[2], bd[3] };
                ((r2d_u32x4*)dst)[1] = (r2d_u32x4){ bd[4], bd[5], bd[6], bd[7] };
            }
        }
        __syncthreads();
        if (kt + 1 < nk) HCF_PFLOAD(kt + 1);
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const uint16_t* bp = sB + ((cb * TPW + i) * 16 + col) * BP;
#pragma unroll
            for (int ks = 0; ks < KT / 16; ++ks) {
                union { r2d_u32x4 w[2]; v16hf f; } b, a0, a1;
                b.w[0] = ((const r2d_u32x4*)(bp + ks * 16))[0];
                b.w[1] = ((const r2d_u32x4*)(bp + ks * 16))[1];
                const uint16_t* ap0 = sA + ((2 * rp) * 16 + col) * AP + ks * 16;
                const uint16_t* ap1 = ap0 + 16 * AP;
                a0.w[0] = ((const r2d_u32x4*)ap0)[0];
                a0.w[1] = ((const r2d_u32x4*)ap0)[1];
                a1.w[0] = ((const r2d_u32x4*)ap1)[0];
                a1.w[1] = ((const r2d_u32x4*)ap1)[1];
                acc[0][i] = r2d::mma(a0.f, b.f, acc[0][i]);
                acc[1][i] = r2d::mma(a1.f, b.f, acc[1][i]);
            }
        }
    }
#undef HCF_PFLOAD

    float* Ps = P + (long)c * pslice;
#pragma unroll
    for (int r2 = 0; r2 < 2; ++r2)
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int ct = cb * TPW + i;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + (2 * rp + r2) * 16 + accRow(lane, e);
                if (m < rows) Ps[(long)m * pw + ct * 16 + col] = acc[r2][i][e];
            }
        }
    /* A row's inject terms are spread over the four waves of its k quarters: close them in LDS
     * in quarter order. */
    if (injw) {
        __syncthreads();
        float* ired = (float*)sB;                  /* [4 quarters][64 rows][hc] */
        for (int cc = 0; cc < hc; ++cc) ired[((sw & 3) * 64 + ar) * kHcfMaxHc + cc] = ip[cc];
        __syncthreads();
        if (tid < 64 && m0 + tid < rows)
            for (int cc = 0; cc < hc; ++cc)
                Ps[(long)(m0 + tid) * pw + lr + cc] =
                    ((ired[(0 * 64 + tid) * kHcfMaxHc + cc] + ired[(1 * 64 + tid) * kHcfMaxHc + cc])
                     + ired[(2 * 64 + tid) * kHcfMaxHc + cc]) + ired[(3 * 64 + tid) * kHcfMaxHc + cc];
    }
}

__global__ __launch_bounds__(256) void hcf_plane_pair_kernel(
    const uint8_t* __restrict__ upp, long uld, uint16_t* __restrict__ pf_Wup, int HN, int lr, int Gu,
    const uint8_t* __restrict__ dnp, long dld, uint16_t* __restrict__ pf_Wdn, int Gd, long pu, long pd) {
    const long tidx = (long)blockIdx.x * 256 + threadIdx.x;
    if (tidx >= pu + pd) return;
    const bool is_up = tidx < pu;
    const long idx = is_up ? tidx : (tidx - pu);
    const int K = is_up ? lr : HN;
    const int G = is_up ? Gu : Gd;
    const long ld = is_up ? uld : dld;
    const uint8_t* src = is_up ? upp : dnp;
    uint16_t* dst = is_up ? pf_Wup : pf_Wdn;
    const long k16 = K / 16;
    const long r = idx / k16;
    const int k0 = (int)(idx - r * k16) * 16;
    const uint8_t* row = src + r * ld;
    const float s = ((const float*)(row + K))[k0 / G] * 256.0f;
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const _Float16 sh = (_Float16)s;
    const h2 ws2 = { sh, sh };
    uint32_t d[8];
    r2d_hcf::codes16(*(const uint4*)(row + k0), d);
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        o[i] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, d[i]) * ws2);
    uint4* out = (uint4*)(dst + r * K + k0);
    out[0] = make_uint4(o[0], o[1], o[2], o[3]);
    out[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

/* ---- the partials' sum: d = bf16(silu(sum_s P[s][m][j] / hc)) as f16, and the inject gains -
 * One thread an output, the ns partials loaded together (unrolled to kHcfDecS) and summed in
 * slice order, once for every block of the up kernel. */
__global__ __launch_bounds__(256) void hcf_dsum_kernel(const float* __restrict__ P, long pslice,
                                                       int pw, int ns, uint16_t* __restrict__ D,
                                                       uint16_t* __restrict__ inj, long irow,
                                                       int rows, int hc, int lr) {
    const int width = lr + (inj ? hc : 0);
    const long o = (long)blockIdx.x * 256 + threadIdx.x;
    if (o >= (long)rows * width) return;
    const int m = (int)(o / width), j = (int)(o - (long)m * width);
    const float* pp = P + (long)m * pw + j;
    float t[kHcfDecS];
#pragma unroll
    for (int s = 0; s < kHcfDecS; ++s) t[s] = s < ns ? pp[(long)s * pslice] : 0.0f;
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < kHcfDecS; ++s)
        if (s < ns) v += t[s];
    const float inv_hc = 1.0f / (float)hc;
    if (j < lr) {
        v *= inv_hc;
        v = v * hcf_sigmoid(v);
        D[(long)m * lr + j] = (uint16_t)hcf_pk16(bf16_to_f32(f32_to_bf16(v)), 0.0f);
    } else {
        inj[(long)m * irow + (j - lr)] = f32_to_bf16(2.0f * hcf_sigmoid(v * inv_hc));
    }
}

/* ---- Prefill full-rate v_dot2c_f32_f16 pipeline (hc == 4, lr == 320, kHcfPfSlice == 2048) - */
constexpr long long kHcfPfSlice = 2048;
constexpr int kHcfPfS = 4;

static inline bool hcf_pf_i8_on() {
    const char* e = std::getenv("RADIANCE_HC_PF_I8");
    return !(e && e[0] == '0');
}

static inline bool hc_wcache_enabled() {
    const char* e = std::getenv("RADIANCE_HC_W_CACHE");
    return !(e && e[0] == '0');
}

/* Static-weight lifetime invariant: HcWCacheKey keys only on raw {up, down, HN, lr} pointers
 * without a content/generation token. Entries live until r2d_rad_hc_read_fini, so weight buffers
 * must remain immutable and un-reallocated for the op instance lifetime (or set RADIANCE_HC_W_CACHE=0). */
struct HcWCacheKey {
    const void* up;
    const void* down;
    int HN, lr;
    bool operator==(const HcWCacheKey& o) const {
        return up == o.up && down == o.down && HN == o.HN && lr == o.lr;
    }
};

struct HcWCacheHash {
    size_t operator()(const HcWCacheKey& k) const {
        size_t h = std::hash<const void*>{}(k.up);
        h ^= std::hash<const void*>{}(k.down) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= ((size_t)k.HN << 16) ^ (size_t)k.lr;
        return h;
    }
};

struct HcWCacheEntry {
    int dev;
    uint8_t* base;
    int8_t* wup_q;
    float* wup_s;
    int8_t* wdn_q;
    float* wdn_s;
    uint32_t* done_flag;
    size_t bytes;
    void* first_stream;
    bool host_synced;
};

struct HcWCacheInst {
    std::mutex mu;
    int rank = -1;
    void* ar_inst = nullptr;
    std::unordered_map<HcWCacheKey, HcWCacheEntry, HcWCacheHash> map;
};

/* Fused Stage 4A: Decode E4M3 W_up + W_down in one launch into pre-tiled int8 planes.
 * Wup_q layout: [n/128, 4, lr/64, 128, 64] (8 KiB tiles).
 * Wdn_q layout: [lr/64, HN/64, 64, 64]    (4 KiB tiles). */
__global__ __launch_bounds__(256) void hcf_plane_pair_i8_kernel(
    const uint8_t* __restrict__ upp, long uld, int8_t* __restrict__ pf_Wup_q, float* __restrict__ pf_Wup_s, int Gu,
    const uint8_t* __restrict__ dnp, long dld, int8_t* __restrict__ pf_Wdn_q, float* __restrict__ pf_Wdn_s, int Gd,
    int HN, int lr, long pd, int nup_blk, uint32_t* __restrict__ done_flag = nullptr) {
    if (done_flag) {
        __shared__ uint32_t s_done;
        if (threadIdx.x == 0)
            s_done = __hip_atomic_load(done_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (s_done != 0u) return;
    }
    const int b = (int)blockIdx.x;
    const int tid = threadIdx.x;
    if (b < nup_blk) {
        const int wave = tid >> 5, lane = tid & 31;
        const int r = b * 8 + wave;
        if (r < HN) {
            const int chunks = lr >> 4;
            float vf[16];
            float am = 0.0f;
            if (lane < chunks) {
                const int k0 = lane * 16;
                const uint8_t* row = upp + (long)r * uld;
                const float s = ((const float*)(row + lr))[k0 / Gu] * 256.0f;
                typedef _Float16 h2 __attribute__((ext_vector_type(2)));
                const _Float16 sh = (_Float16)s;
                const h2 ws2 = { sh, sh };
                uint32_t d[8];
                r2d_hcf::codes16(*(const uint4*)(row + k0), d);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const h2 v = __builtin_bit_cast(h2, d[i]) * ws2;
                    vf[2 * i + 0] = (float)v[0];
                    vf[2 * i + 1] = (float)v[1];
                    am = fmaxf(am, fmaxf(fabsf(vf[2 * i + 0]), fabsf(vf[2 * i + 1])));
                }
            }
            am = r2d_wave_max(am);
            const float sw = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) pf_Wup_s[r] = sw;
            if (lane < chunks) {
                const float inv = 1.0f / sw;
                uint32_t q[4] = { 0u, 0u, 0u, 0u };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        q[i] |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(vf[4 * i + e] * inv, -127.0f), 127.0f))
                                << (8 * e);
                    }
                }
                const int n_ch = HN >> 2;
                const int c_idx = r / n_ch, col = r - c_idx * n_ch, g_idx = col >> 7, rl = col & 127;
                const int k0 = lane * 16, kt = k0 >> 6, kl = k0 & 63;
                const long tile = ((long)(g_idx * 4 + c_idx) * (lr >> 6) + kt) << 13;
                *(uint4*)(pf_Wup_q + tile + rl * 64 + kl) = make_uint4(q[0], q[1], q[2], q[3]);
            }
        }
    } else {
        const long idx = (long)(b - nup_blk) * 256 + tid;
        if (idx < pd) {
            const long k16 = HN / 16;
            const long r = idx / k16;
            const int k0 = (int)(idx - r * k16) * 16;
            const uint8_t* row = dnp + r * dld;
            const float s = ((const float*)(row + HN))[k0 / Gd] * 256.0f;
            typedef _Float16 h2 __attribute__((ext_vector_type(2)));
            const _Float16 sh = (_Float16)s;
            const h2 ws2 = { sh, sh };
            uint32_t d[8];
            r2d_hcf::codes16(*(const uint4*)(row + k0), d);
            float vf[16];
            float am = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const h2 v = __builtin_bit_cast(h2, d[i]) * ws2;
                vf[2 * i + 0] = (float)v[0];
                vf[2 * i + 1] = (float)v[1];
                am = fmaxf(am, fmaxf(fabsf(vf[2 * i + 0]), fabsf(vf[2 * i + 1])));
            }
            am = fmaxf(am, r2d_xor_lane<1>(am));
            am = fmaxf(am, r2d_xor_lane<2>(am));
            am = fmaxf(am, r2d_xor_lane<4>(am));
            const float sw = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            const int grp = k0 >> 7;
            const int sub = (k0 >> 4) & 7;
            if (sub == 0) pf_Wdn_s[(long)grp * lr + r] = sw;
            const float inv = 1.0f / sw;
            uint32_t q[4] = { 0u, 0u, 0u, 0u };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    q[i] |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(vf[4 * i + e] * inv, -127.0f), 127.0f))
                            << (8 * e);
                }
            }
            const long nb = r >> 6, rl = r & 63, kt = k0 >> 6, kl = k0 & 63;
            *(uint4*)(pf_Wdn_q + ((nb * (HN >> 6) + kt) << 12) + rl * 64 + kl) = make_uint4(q[0], q[1], q[2], q[3]);
        }
    }
    if (done_flag) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            if (__hip_atomic_fetch_add(done_flag + 1, 1u, __ATOMIC_ACQ_REL,
                                       __HIP_MEMORY_SCOPE_AGENT) + 1u == gridDim.x) {
                __hip_atomic_store(done_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

/* Fused [optional hc_write] + norm -> Nf (f16) + Nf_q (int8) + Nf_s (f32, group 128) + inj (bf16). */
template <bool WR = false>
__global__ __launch_bounds__(256) void hcf_norm_inj_pf_i8_kernel(
    uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain, float wadd,
    const uint16_t* __restrict__ injw, float* __restrict__ pf_sm, int8_t* __restrict__ Nf_q,
    float* __restrict__ Nf_s, uint16_t* __restrict__ inj, long irow, int n, float eps,
    const uint16_t* __restrict__ y = nullptr, long yrow = 0,
    const uint16_t* __restrict__ injp = nullptr, long iprow = 0) {
    __shared__ float red[4][2];
    __shared__ float ired[4][4][2];
    const int m = blockIdx.x, tid = threadIdx.x;
    const int c = tid >> 6, v = tid & 63, lane = tid & 31, wv = (tid >> 5) & 1;
    const int g_in_j = v >> 4, l16 = v & 15;
    const int HN = 4 * n, nch = n >> 3;
    uint16_t* hr = h + (long)m * hrow + (long)c * n;
    const float g_injp = WR ? bf16_to_f32(injp[(long)m * iprow + c]) : 0.0f;

    float ss = 0.0f;
    constexpr int MAX_CH = 5;
    if (nch <= 64 * MAX_CH) {
        r2d_u32x4 hv[MAX_CH];
#pragma unroll
        for (int j = 0; j < MAX_CH; ++j) {
            const int grp = j * 4 + g_in_j;
            const int idx = grp * 16 + l16;
            if (idx < nch) {
                r2d_u32x4 vec = *(const r2d_u32x4*)(hr + idx * 8);
                if constexpr (WR) {
                    const r2d_u32x4 yv = *(const r2d_u32x4*)(y + (long)m * yrow + idx * 8);
                    const uint32_t hd[4] = { vec.x, vec.y, vec.z, vec.w };
                    const uint32_t yd[4] = { yv.x, yv.y, yv.z, yv.w };
                    uint32_t nh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint16_t h0 = f32_to_bf16(bf16_to_f32((uint16_t)hd[e]) + g_injp * bf16_to_f32((uint16_t)yd[e]));
                        const uint16_t h1 = f32_to_bf16(bf16_to_f32((uint16_t)(hd[e] >> 16)) + g_injp * bf16_to_f32((uint16_t)(yd[e] >> 16)));
                        const float a = bf16_to_f32(h0);
                        const float b = bf16_to_f32(h1);
                        ss += a * a;
                        ss += b * b;
                        nh[e] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    }
                    vec = (r2d_u32x4){ nh[0], nh[1], nh[2], nh[3] };
                    *(r2d_u32x4*)(hr + idx * 8) = vec;
                } else {
                    const uint32_t d[4] = { vec.x, vec.y, vec.z, vec.w };
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float a = bf16_to_f32((uint16_t)d[e]);
                        const float b = bf16_to_f32((uint16_t)(d[e] >> 16));
                        ss += a * a;
                        ss += b * b;
                    }
                }
                hv[j] = vec;
            }
        }
        ss = r2d_wave_sum(ss);
        if (lane == 0) red[c][wv] = ss;
        lds_barrier();
        const float sm = 1.0f / sqrtf((red[c][0] + red[c][1]) / (float)n + eps);
        if (v == 0) pf_sm[(long)m * 4 + c] = sm;

        float ip[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int j = 0; j < MAX_CH; ++j) {
            const int grp = j * 4 + g_in_j;
            const int idx = grp * 16 + l16;
            if (idx < nch) {
                const long k0 = (long)c * n + (long)idx * 8;
                const float4 g0 = *(const float4*)(gain + k0);
                const float4 g1 = *(const float4*)(gain + k0 + 4);
                const uint32_t hw[4] = { hv[j].x, hv[j].y, hv[j].z, hv[j].w };
                const float gg[8] = { g0.x + wadd, g0.y + wadd, g0.z + wadd, g0.w + wadd,
                                      g1.x + wadd, g1.y + wadd, g1.z + wadd, g1.w + wadd };
                float nv[8];
                float am = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    nv[2 * e]     = hcf_n(hw[e] & 0xffffu, sm, gg[2 * e]);
                    nv[2 * e + 1] = hcf_n(hw[e] >> 16, sm, gg[2 * e + 1]);
                    am = fmaxf(am, fmaxf(fabsf(nv[2 * e]), fabsf(nv[2 * e + 1])));
                }
                am = fmaxf(am, r2d_xor_lane<8>(am));
                am = fmaxf(am, r2d_xor_lane<4>(am));
                am = fmaxf(am, r2d_xor_lane<2>(am));
                am = fmaxf(am, r2d_xor_lane<1>(am));
                const float sa = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
                if (l16 == 0) Nf_s[(long)m * (HN >> 7) + (long)c * (n >> 7) + grp] = sa;
                const float sinv = 1.0f / sa;
                uint32_t q0 = 0u, q1 = 0u;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    q0 |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(nv[e] * sinv, -127.0f), 127.0f)) << (8 * e);
                    q1 |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(nv[4 + e] * sinv, -127.0f), 127.0f)) << (8 * e);
                }
                *(uint2*)(Nf_q + (long)m * HN + k0) = make_uint2(q0, q1);
                if (injw) {
                    uint32_t ad[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
#pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        const r2d_u32x4 iv = *(const r2d_u32x4*)(injw + (long)cc * HN + k0);
                        const uint32_t iw[4] = { iv.x, iv.y, iv.z, iv.w };
                        float u = ip[cc];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t iw16 = hcf_pk16(bf16_to_f32((uint16_t)iw[e]),
                                                           bf16_to_f32((uint16_t)(iw[e] >> 16)));
                            u = r2d_hcf::fdot2(ad[e], iw16, u);
                        }
                        ip[cc] = u;
                    }
                }
            }
        }
        if (!inj) return;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            const float u = r2d_wave_sum(ip[cc]);
            if (lane == 0) ired[cc][c][wv] = u;
        }
    } else {
        for (int idx = v; idx < nch; idx += 64) {
            r2d_u32x4 vec = *(const r2d_u32x4*)(hr + idx * 8);
            if constexpr (WR) {
                const r2d_u32x4 yv = *(const r2d_u32x4*)(y + (long)m * yrow + idx * 8);
                const uint32_t hd[4] = { vec.x, vec.y, vec.z, vec.w };
                const uint32_t yd[4] = { yv.x, yv.y, yv.z, yv.w };
                uint32_t nh[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint16_t h0 = f32_to_bf16(bf16_to_f32((uint16_t)hd[e]) + g_injp * bf16_to_f32((uint16_t)yd[e]));
                    const uint16_t h1 = f32_to_bf16(bf16_to_f32((uint16_t)(hd[e] >> 16)) + g_injp * bf16_to_f32((uint16_t)(yd[e] >> 16)));
                    const float a = bf16_to_f32(h0);
                    const float b = bf16_to_f32(h1);
                    ss += a * a;
                    ss += b * b;
                    nh[e] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
                *(r2d_u32x4*)(hr + idx * 8) = (r2d_u32x4){ nh[0], nh[1], nh[2], nh[3] };
            } else {
                const uint32_t d[4] = { vec.x, vec.y, vec.z, vec.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float a = bf16_to_f32((uint16_t)d[e]);
                    const float b = bf16_to_f32((uint16_t)(d[e] >> 16));
                    ss += a * a;
                    ss += b * b;
                }
            }
        }
        ss = r2d_wave_sum(ss);
        if (lane == 0) red[c][wv] = ss;
        lds_barrier();
        const float sm = 1.0f / sqrtf((red[c][0] + red[c][1]) / (float)n + eps);
        if (v == 0) pf_sm[(long)m * 4 + c] = sm;

        float ip[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int grp = g_in_j; grp < (n >> 7); grp += 4) {
            const int idx = grp * 16 + l16;
            const long k0 = (long)c * n + (long)idx * 8;
            const r2d_u32x4 vec = *(const r2d_u32x4*)(hr + idx * 8);
            const float4 g0 = *(const float4*)(gain + k0);
            const float4 g1 = *(const float4*)(gain + k0 + 4);
            const uint32_t hw[4] = { vec.x, vec.y, vec.z, vec.w };
            const float gg[8] = { g0.x + wadd, g0.y + wadd, g0.z + wadd, g0.w + wadd,
                                  g1.x + wadd, g1.y + wadd, g1.z + wadd, g1.w + wadd };
            float nv[8];
            float am = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                nv[2 * e]     = hcf_n(hw[e] & 0xffffu, sm, gg[2 * e]);
                nv[2 * e + 1] = hcf_n(hw[e] >> 16, sm, gg[2 * e + 1]);
                am = fmaxf(am, fmaxf(fabsf(nv[2 * e]), fabsf(nv[2 * e + 1])));
            }
            am = fmaxf(am, r2d_xor_lane<8>(am));
            am = fmaxf(am, r2d_xor_lane<4>(am));
            am = fmaxf(am, r2d_xor_lane<2>(am));
            am = fmaxf(am, r2d_xor_lane<1>(am));
            const float sa = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            if (l16 == 0) Nf_s[(long)m * (HN >> 7) + (long)c * (n >> 7) + grp] = sa;
            const float sinv = 1.0f / sa;
            uint32_t q0 = 0u, q1 = 0u;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                q0 |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(nv[e] * sinv, -127.0f), 127.0f)) << (8 * e);
                q1 |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(nv[4 + e] * sinv, -127.0f), 127.0f)) << (8 * e);
            }
            *(uint2*)(Nf_q + (long)m * HN + k0) = make_uint2(q0, q1);
            if (injw) {
                uint32_t ad[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) {
                    const r2d_u32x4 iv = *(const r2d_u32x4*)(injw + (long)cc * HN + k0);
                    const uint32_t iw[4] = { iv.x, iv.y, iv.z, iv.w };
                    float u = ip[cc];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t iw16 = hcf_pk16(bf16_to_f32((uint16_t)iw[e]),
                                                       bf16_to_f32((uint16_t)(iw[e] >> 16)));
                        u = r2d_hcf::fdot2(ad[e], iw16, u);
                    }
                    ip[cc] = u;
                }
            }
        }
        if (!inj) return;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            const float u = r2d_wave_sum(ip[cc]);
            if (lane == 0) ired[cc][c][wv] = u;
        }
    }
    lds_barrier();
    if (tid < 4) {
        float u = 0.0f;
#pragma unroll
        for (int cs = 0; cs < 4; ++cs) u += (ired[tid][cs][0] + ired[tid][cs][1]);
        inj[(long)m * irow + tid] = f32_to_bf16(2.0f * hcf_sigmoid(u * 0.25f));
    }
}

/* Down product via native full-rate int8 v_dot4c_i32_i8: 64x128x64 uniform tile (no half_n waste),
 * 256 threads (4M x 2N waves, 8x4 thread tile), software-pipelined LDS loads, group 128. */
template <int KS = kHcfPfS>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void hcf_down_i8_kernel(
    const int8_t* __restrict__ Nf_q, const float* __restrict__ Nf_s,
    const int8_t* __restrict__ Wdn_q, const float* __restrict__ Wdn_s,
    float* __restrict__ P, long pslice_pf, int rows, int HN, int lr) {
    __shared__ __attribute__((aligned(16))) uint32_t sA[16][64];
    __shared__ __attribute__((aligned(16))) uint32_t sB[16][128];
    __shared__ __attribute__((aligned(16))) float sSA[64];
    __shared__ __attribute__((aligned(16))) float sSB[128];

    const int n0 = (int)blockIdx.x * 128;
    const int m0 = (int)blockIdx.y * 64;
    const int s  = (int)blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int lm = lane >> 2, ln = lane & 3;
    const int a_col0 = wm * 32 + lm * 4;
    const int b_col0 = wn * 32 + ln * 4;
    const int b_col1 = b_col0 + 16;
    const bool w_live = (n0 + wn * 32 < lr);

    const int lr_i = tid >> 2, lk_i = tid & 3;
    const int K_slice = HN / KS;
    const long kc = (long)s * K_slice + lk_i * 16;
    const int8_t* ap0 = Nf_q + (long)min(m0 + lr_i, rows - 1) * HN + kc;
    const bool b0_ok = (n0 + lr_i < lr);
    const bool b1_ok = (n0 + lr_i + 64 < lr);
    const int8_t* bp0 = Wdn_q + (long)min(n0 + lr_i, lr - 1) * HN + kc;
    const int8_t* bp1 = Wdn_q + (long)min(n0 + lr_i + 64, lr - 1) * HN + kc;

    float acc[4][8];
    int tmp[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) { acc[r][c] = 0.0f; tmp[r][c] = 0; }

    uint4 ra0 = *(const uint4*)ap0;
    uint4 rb0 = b0_ok ? *(const uint4*)bp0 : make_uint4(0u, 0u, 0u, 0u);
    uint4 rb1 = b1_ok ? *(const uint4*)bp1 : make_uint4(0u, 0u, 0u, 0u);

    const int xsw = lk_i << 3;
    const int xa0 = lr_i ^ xsw;
    const int xb0 = lr_i ^ xsw;
    const int xb1 = (lr_i + 64) ^ xsw;
    const int kb  = lk_i << 2;
    const int nk  = K_slice >> 6;
    for (int kt = 0; kt < nk; ++kt) {
        if (kt) lds_barrier();
        sA[kb + 0][xa0] = ra0.x; sA[kb + 1][xa0] = ra0.y; sA[kb + 2][xa0] = ra0.z; sA[kb + 3][xa0] = ra0.w;
        sB[kb + 0][xb0] = rb0.x; sB[kb + 1][xb0] = rb0.y; sB[kb + 2][xb0] = rb0.z; sB[kb + 3][xb0] = rb0.w;
        sB[kb + 0][xb1] = rb1.x; sB[kb + 1][xb1] = rb1.y; sB[kb + 2][xb1] = rb1.z; sB[kb + 3][xb1] = rb1.w;
        if ((kt & 1) == 0) {
            const int g_k = (s * K_slice >> 7) + (kt >> 1);
            if (tid < 64) sSA[tid] = Nf_s[(long)min(m0 + tid, rows - 1) * (HN >> 7) + g_k];
            else if (tid < 192) {
                const int c = tid - 64;
                sSB[c] = (n0 + c < lr) ? Wdn_s[(long)g_k * lr + n0 + c] : 0.0f;
            }
        }
        lds_barrier();
        if (kt + 1 < nk) {
            ap0 += 64;
            bp0 += 64;
            bp1 += 64;
            ra0 = *(const uint4*)ap0;
            if (b0_ok) rb0 = *(const uint4*)bp0;
            if (b1_ok) rb1 = *(const uint4*)bp1;
        }
        if (w_live) {
#pragma unroll 1
            for (int kg = 0; kg < 4; ++kg) {
                const uint32_t* pa  = &sA[kg * 4][a_col0 ^ (kg << 3)];
                const uint32_t* pb0 = &sB[kg * 4][b_col0 ^ (kg << 3)];
                const uint32_t* pb1 = &sB[kg * 4][b_col1 ^ (kg << 3)];
#pragma unroll 2
                for (int t = 0; t < 4; ++t) {
                    const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa  + t * 64);
                    const r2d_u32x4 b0 = *(const r2d_u32x4*)(pb0 + t * 128);
                    const r2d_u32x4 b1 = *(const r2d_u32x4*)(pb1 + t * 128);
#pragma unroll
                    for (int im = 0; im < 4; ++im)
#pragma unroll
                        for (int in = 0; in < 4; ++in) {
                            tmp[im][in]     = r2d_sdot4((int)a4[im], (int)b0[in], tmp[im][in]);
                            tmp[im][in + 4] = r2d_sdot4((int)a4[im], (int)b1[in], tmp[im][in + 4]);
                        }
                }
            }
            if ((kt & 1) == 1) {
                const float4 sb0 = *(const float4*)&sSB[b_col0];
                const float4 sb1 = *(const float4*)&sSB[b_col1];
                const float sbf[8] = { sb0.x, sb0.y, sb0.z, sb0.w, sb1.x, sb1.y, sb1.z, sb1.w };
#pragma unroll
                for (int im = 0; im < 4; ++im) {
                    const float sa_r = sSA[a_col0 + im];
#pragma unroll
                    for (int in = 0; in < 8; ++in) {
                        acc[im][in] = fmaf((float)tmp[im][in], sa_r * sbf[in], acc[im][in]);
                        tmp[im][in] = 0;
                    }
                }
            }
        }
    }

    if (w_live) {
        float* Ps = P + (long)s * pslice_pf;
        const int col0 = n0 + b_col0;
        const int col1 = n0 + b_col1;
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            const int m = m0 + a_col0 + im;
            if (m < rows) {
                if (col0 < lr)
                    *(float4*)(Ps + (long)m * lr + col0) = make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                if (col1 < lr)
                    *(float4*)(Ps + (long)m * lr + col1) = make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
            }
        }
    }
}

/* 64x64 double-buffered tile (128 threads = 2M x 2N waves, 17 KiB LDS -> 7 blocks/WGP = 7 waves/SIMD):
 * 1 lds_barrier() per kt, 16-VGPR half-step overlap, bit-identical K_slice accumulation. */
template <int KS = kHcfPfS>
__global__ __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(4, 8)))
void hcf_down_i8_64_kernel(
    const int8_t* __restrict__ Nf_q, const float* __restrict__ Nf_s,
    const int8_t* __restrict__ Wdn_q, const float* __restrict__ Wdn_s,
    float* __restrict__ P, long pslice_pf, int rows, int HN, int lr) {
    __shared__ __attribute__((aligned(16))) uint32_t sA[2][16][64];
    __shared__ __attribute__((aligned(16))) uint32_t sB[2][16][64];
    __shared__ __attribute__((aligned(16))) float sSA[2][64];
    __shared__ __attribute__((aligned(16))) float sSB[2][64];

    const int n0 = (int)blockIdx.x * 64;
    const int m0 = (int)blockIdx.y * 64;
    const int s  = (int)blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 1, wn = wave & 1;
    const int lm = lane >> 2, ln = lane & 3;
    const int a_col0 = wm * 32 + lm * 4;
    const int b_col0 = wn * 32 + ln * 4;
    const int b_col1 = b_col0 + 16;

    const int K_slice = HN / KS;
    const int lr0 = tid >> 2, lr1 = lr0 + 32, lk = tid & 3;
    const long kc = (long)s * K_slice + lk * 16;
    const int8_t* ap0 = Nf_q  + (long)min(m0 + lr0, rows - 1) * HN + kc;
    const long a_step32 = (long)(min(m0 + lr1, rows - 1) - min(m0 + lr0, rows - 1)) * HN;
    const int kt0 = (s * K_slice) >> 6;
    const int8_t* bp0 = Wdn_q + (((long)blockIdx.x * (HN >> 6) + kt0) << 12) + tid * 16;

    float acc[4][8];
    int tmp[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) { acc[r][c] = 0.0f; tmp[r][c] = 0; }

    const int xa0 = lr0 ^ (lk << 3);
    const int xa1 = lr1 ^ (lk << 3);
    const int kba = lk << 2;
    const int nk  = K_slice >> 6;

    {
        const uint4 ra0 = *(const uint4*)ap0;
        const uint4 ra1 = *(const uint4*)(ap0 + a_step32);
        const uint4 rb0 = *(const uint4*)bp0;
        const uint4 rb1 = *(const uint4*)(bp0 + 2048);
        sA[0][kba + 0][xa0] = ra0.x; sA[0][kba + 1][xa0] = ra0.y;
        sA[0][kba + 2][xa0] = ra0.z; sA[0][kba + 3][xa0] = ra0.w;
        sA[0][kba + 0][xa1] = ra1.x; sA[0][kba + 1][xa1] = ra1.y;
        sA[0][kba + 2][xa1] = ra1.z; sA[0][kba + 3][xa1] = ra1.w;
        sB[0][kba + 0][xa0] = rb0.x; sB[0][kba + 1][xa0] = rb0.y;
        sB[0][kba + 2][xa0] = rb0.z; sB[0][kba + 3][xa0] = rb0.w;
        sB[0][kba + 0][xa1] = rb1.x; sB[0][kba + 1][xa1] = rb1.y;
        sB[0][kba + 2][xa1] = rb1.z; sB[0][kba + 3][xa1] = rb1.w;
        const int g_k = (s * K_slice) >> 7;
        if (tid < 64) sSA[0][tid] = Nf_s[(long)min(m0 + tid, rows - 1) * (HN >> 7) + g_k];
        else          sSB[0][tid - 64] = Wdn_s[(long)g_k * lr + n0 + (tid - 64)];
    }
    lds_barrier();

    uint4 ra0_n{}, ra1_n{}, rb0_n{}, rb1_n{};
    float rs_n = 0.0f;
    if (nk > 1) {
        ap0 += 64; bp0 += 4096;
        ra0_n = *(const uint4*)ap0;
        ra1_n = *(const uint4*)(ap0 + a_step32);
        rb0_n = *(const uint4*)bp0;
        rb1_n = *(const uint4*)(bp0 + 2048);
    }

    for (int kt = 0; kt < nk; ++kt) {
        const int buf = kt & 1, nxt = buf ^ 1, sbuf = (kt >> 1) & 1;

        auto dot_half = [&](const r2d_u32x4& a4, const r2d_u32x4& b, int coff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[im][coff + in] = r2d_sdot4((int)a4[im], (int)b[in], tmp[im][coff + in]);
        };
#pragma unroll 1
        for (int kg = 0; kg < 4; ++kg) {
            const int sw = kg << 3;
            const uint32_t* pa  = &sA[buf][kg * 4][a_col0 ^ sw];
            const uint32_t* pb0 = &sB[buf][kg * 4][b_col0 ^ sw];
            const uint32_t* pb1 = &sB[buf][kg * 4][b_col1 ^ sw];
#pragma unroll 2
            for (int t = 0; t < 4; ++t) {
                const r2d_u32x4 a4 = *(const r2d_u32x4*)(pa  + t * 64);
                const r2d_u32x4 b0 = *(const r2d_u32x4*)(pb0 + t * 64);
                const r2d_u32x4 b1 = *(const r2d_u32x4*)(pb1 + t * 64);
                dot_half(a4, b0, 0);
                dot_half(a4, b1, 4);
            }
        }
        if ((kt & 1) == 1) {
            const float4 sb0 = *(const float4*)&sSB[sbuf][b_col0];
            const float4 sb1 = *(const float4*)&sSB[sbuf][b_col1];
            const float sbf[8] = { sb0.x, sb0.y, sb0.z, sb0.w, sb1.x, sb1.y, sb1.z, sb1.w };
#pragma unroll
            for (int im = 0; im < 4; ++im) {
                const float sa_r = sSA[sbuf][a_col0 + im];
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    acc[im][in] = fmaf((float)tmp[im][in], sa_r * sbf[in], acc[im][in]);
                    tmp[im][in] = 0;
                }
            }
        }
        if (kt + 1 < nk) {
            sA[nxt][kba + 0][xa0] = ra0_n.x; sA[nxt][kba + 1][xa0] = ra0_n.y;
            sA[nxt][kba + 2][xa0] = ra0_n.z; sA[nxt][kba + 3][xa0] = ra0_n.w;
            sA[nxt][kba + 0][xa1] = ra1_n.x; sA[nxt][kba + 1][xa1] = ra1_n.y;
            sA[nxt][kba + 2][xa1] = ra1_n.z; sA[nxt][kba + 3][xa1] = ra1_n.w;
            sB[nxt][kba + 0][xa0] = rb0_n.x; sB[nxt][kba + 1][xa0] = rb0_n.y;
            sB[nxt][kba + 2][xa0] = rb0_n.z; sB[nxt][kba + 3][xa0] = rb0_n.w;
            sB[nxt][kba + 0][xa1] = rb1_n.x; sB[nxt][kba + 1][xa1] = rb1_n.y;
            sB[nxt][kba + 2][xa1] = rb1_n.z; sB[nxt][kba + 3][xa1] = rb1_n.w;
            if (((kt + 1) & 1) == 0) {
                const int snxt = sbuf ^ 1;
                if (tid < 64) sSA[snxt][tid] = rs_n;
                else          sSB[snxt][tid - 64] = rs_n;
            }
            lds_barrier();
            if (kt + 2 < nk) {
                ap0 += 64; bp0 += 4096;
                ra0_n = *(const uint4*)ap0;
                ra1_n = *(const uint4*)(ap0 + a_step32);
                rb0_n = *(const uint4*)bp0;
                rb1_n = *(const uint4*)(bp0 + 2048);
                if (((kt + 2) & 1) == 0) {
                    const int g_k = (s * K_slice >> 7) + ((kt + 2) >> 1);
                    rs_n = (tid < 64) ? Nf_s[(long)min(m0 + tid, rows - 1) * (HN >> 7) + g_k]
                                      : Wdn_s[(long)g_k * lr + n0 + (tid - 64)];
                }
            }
        }
    }

    float* Ps = P + (long)s * pslice_pf;
    const int col0 = n0 + b_col0;
    const int col1 = n0 + b_col1;
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        const int m = m0 + a_col0 + im;
        if (m < rows) {
            *(float4*)(Ps + (long)m * lr + col0) = make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
            *(float4*)(Ps + (long)m * lr + col1) = make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
        }
    }
}

/* 64x160 tile for lr == 320 (320 threads, 2M x 5N waves, 14.9 KB LDS). */
template <int KS = kHcfPfS>
__global__ __launch_bounds__(320) __attribute__((amdgpu_waves_per_eu(4, 8)))
void hcf_down_i8_160_kernel(
    const int8_t* __restrict__ Nf_q, const float* __restrict__ Nf_s,
    const int8_t* __restrict__ Wdn_q, const float* __restrict__ Wdn_s,
    float* __restrict__ P, long pslice_pf, int rows, int HN, int lr) {
    __shared__ __attribute__((aligned(16))) uint32_t sA[16][64];
    __shared__ __attribute__((aligned(16))) uint32_t sB[16][160];
    __shared__ __attribute__((aligned(16))) float sSA[64];
    __shared__ __attribute__((aligned(16))) float sSB[160];

    const int n0 = (int)blockIdx.x * 160;
    const int m0 = (int)blockIdx.y * 64;
    const int s  = (int)blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = (wave >= 5) ? 1 : 0;
    const int wn = wave - wm * 5;
    const int lm = lane >> 2, ln = lane & 3;
    const int a_col0 = wm * 32 + lm * 4;
    const int b_col0 = wn * 32 + ln * 4;
    const int b_col1 = b_col0 + 16;

    const int K_slice = HN / KS;
    const int la_r = tid >> 2, la_k = tid & 3;
    const int br0 = tid >> 2, br1 = br0 + 80, bg = tid & 3;
    const long kc_a = (long)s * K_slice + la_k * 16;
    const long kc_b = (long)s * K_slice + bg * 16;
    const int8_t* ap0 = Nf_q + (long)min(m0 + la_r, rows - 1) * HN + kc_a;
    const int8_t* bp0 = Wdn_q + (long)(n0 + br0) * HN + kc_b;
    const int8_t* bp1 = Wdn_q + (long)(n0 + br1) * HN + kc_b;

    float acc[4][8];
    int tmp[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) { acc[r][c] = 0.0f; tmp[r][c] = 0; }

    uint4 ra0 = (tid < 256) ? *(const uint4*)ap0 : make_uint4(0u, 0u, 0u, 0u);
    uint4 rb0 = *(const uint4*)bp0;
    uint4 rb1 = *(const uint4*)bp1;

    const int xa0 = la_r ^ (la_k << 3);
    const int kba = la_k << 2;
    const int xb0 = br0 ^ (bg << 3);
    const int xb1 = br1 ^ (bg << 3);
    const int kbb = bg << 2;
    const int nk  = K_slice >> 6;
    for (int kt = 0; kt < nk; ++kt) {
        if (kt) lds_barrier();
        if (tid < 256) {
            sA[kba + 0][xa0] = ra0.x; sA[kba + 1][xa0] = ra0.y;
            sA[kba + 2][xa0] = ra0.z; sA[kba + 3][xa0] = ra0.w;
        }
        sB[kbb + 0][xb0] = rb0.x; sB[kbb + 1][xb0] = rb0.y; sB[kbb + 2][xb0] = rb0.z; sB[kbb + 3][xb0] = rb0.w;
        sB[kbb + 0][xb1] = rb1.x; sB[kbb + 1][xb1] = rb1.y; sB[kbb + 2][xb1] = rb1.z; sB[kbb + 3][xb1] = rb1.w;
        if ((kt & 1) == 0) {
            const int g_k = (s * K_slice >> 7) + (kt >> 1);
            if (tid < 64) sSA[tid] = Nf_s[(long)min(m0 + tid, rows - 1) * (HN >> 7) + g_k];
            else if (tid < 224) {
                const int c = tid - 64;
                sSB[c] = Wdn_s[(long)g_k * lr + n0 + c];
            }
        }
        lds_barrier();
        if (kt + 1 < nk) {
            ap0 += 64;
            bp0 += 64;
            bp1 += 64;
            if (tid < 256) ra0 = *(const uint4*)ap0;
            rb0 = *(const uint4*)bp0;
            rb1 = *(const uint4*)bp1;
        }
        auto dot_half = [&](const r2d_u32x4& a4, const r2d_u32x4& b, int coff) {
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
                    tmp[im][coff + in] = r2d_sdot4((int)a4[im], (int)b[in], tmp[im][coff + in]);
        };
        r2d_u32x4 a4_0 = *(const r2d_u32x4*)(&sA[0][a_col0]);
        r2d_u32x4 b0   = *(const r2d_u32x4*)(&sB[0][b_col0]);
#pragma unroll 1
        for (int r = 0; r < 14; r += 2) {
            const int sw0 = (r >> 2) << 3;
            r2d_u32x4 b1 = *(const r2d_u32x4*)(&sB[r][b_col1 ^ sw0]);
            dot_half(a4_0, b0, 0);
            const int r1 = r + 1, sw1 = (r1 >> 2) << 3;
            const r2d_u32x4 a4_1 = *(const r2d_u32x4*)(&sA[r1][a_col0 ^ sw1]);
            b0 = *(const r2d_u32x4*)(&sB[r1][b_col0 ^ sw1]);
            dot_half(a4_0, b1, 4);
            b1 = *(const r2d_u32x4*)(&sB[r1][b_col1 ^ sw1]);
            dot_half(a4_1, b0, 0);
            const int r2 = r + 2, sw2 = (r2 >> 2) << 3;
            a4_0 = *(const r2d_u32x4*)(&sA[r2][a_col0 ^ sw2]);
            b0   = *(const r2d_u32x4*)(&sB[r2][b_col0 ^ sw2]);
            dot_half(a4_1, b1, 4);
        }
        {
            r2d_u32x4 b1 = *(const r2d_u32x4*)(&sB[14][b_col1 ^ 24]);
            dot_half(a4_0, b0, 0);
            const r2d_u32x4 a4_1 = *(const r2d_u32x4*)(&sA[15][a_col0 ^ 24]);
            b0 = *(const r2d_u32x4*)(&sB[15][b_col0 ^ 24]);
            dot_half(a4_0, b1, 4);
            b1 = *(const r2d_u32x4*)(&sB[15][b_col1 ^ 24]);
            dot_half(a4_1, b0, 0);
            dot_half(a4_1, b1, 4);
        }
        if ((kt & 1) == 1) {
            const float4 sb0 = *(const float4*)&sSB[b_col0];
            const float4 sb1 = *(const float4*)&sSB[b_col1];
            const float sbf[8] = { sb0.x, sb0.y, sb0.z, sb0.w, sb1.x, sb1.y, sb1.z, sb1.w };
#pragma unroll
            for (int im = 0; im < 4; ++im) {
                const float sa_r = sSA[a_col0 + im];
#pragma unroll
                for (int in = 0; in < 8; ++in) {
                    acc[im][in] = fmaf((float)tmp[im][in], sa_r * sbf[in], acc[im][in]);
                    tmp[im][in] = 0;
                }
            }
        }
    }

    float* Ps = P + (long)s * pslice_pf;
    const int col0 = n0 + b_col0;
    const int col1 = n0 + b_col1;
#pragma unroll
    for (int im = 0; im < 4; ++im) {
        const int m = m0 + a_col0 + im;
        if (m < rows) {
            *(float4*)(Ps + (long)m * lr + col0) = make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
            *(float4*)(Ps + (long)m * lr + col1) = make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
        }
    }
}

/* Vectorized partial sum across NS slices -> silu -> per-row int8 + f32 scale (1 warp per row). */
template <int NS = kHcfPfS>
__global__ __launch_bounds__(256) void hcf_dsum_i8_kernel(
    const float* __restrict__ P, long pslice_pf, int8_t* __restrict__ D_q,
    float* __restrict__ D_s, int rows, int lr) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int m = (int)blockIdx.x * 8 + wave;
    if (m >= rows) return;
    const int w4 = lr >> 2;
    float u[3][4];
    float am = 0.0f;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int idx4 = lane + it * 32;
        if (idx4 < w4) {
            const float* pp = P + (long)m * lr + idx4 * 4;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const float4 t = *(const float4*)(pp + (long)s * pslice_pf);
                s0 += t.x; s1 += t.y; s2 += t.z; s3 += t.w;
            }
            const float vs[4] = { s0 * 0.25f, s1 * 0.25f, s2 * 0.25f, s3 * 0.25f };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                u[it][e] = vs[e] * hcf_sigmoid(vs[e]);
                am = fmaxf(am, fabsf(u[it][e]));
            }
        }
    }
    am = r2d_wave_max(am);
    const float sd = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
    if (lane == 0) D_s[m] = sd;
    const float inv = 1.0f / sd;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int idx4 = lane + it * 32;
        if (idx4 < w4) {
            uint32_t q4 = 0u;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                q4 |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(u[it][e] * inv, -127.0f), 127.0f)) << (8 * e);
            *(uint32_t*)(D_q + (long)m * lr + idx4 * 4) = q4;
        }
    }
}

/* Up product via native full-rate int8 v_dot4c_i32_i8: BM=64, BN=128, BK=64, 256 threads (8 waves, 8x4 tile),
 * double-buffered sD (8 KiB) + pre-tiled sW (16 KiB) -> 25.25 KiB LDS (4 blocks/WGP = 8 waves/SIMD), 20 barriers. */
template <int LR, bool HAS_Q = true, bool HAS_RQ = true>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void hcf_upmix_i8_kernel(
    const int8_t* __restrict__ D_q, const float* __restrict__ D_s,
    const int8_t* __restrict__ Wup_q, const float* __restrict__ Wup_s,
    const uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain, float wadd,
    const float* __restrict__ pf_sm, uint16_t* __restrict__ x, long xrow,
    uint8_t* __restrict__ q, float* __restrict__ qs, long qrow, long srow,
    uint8_t* __restrict__ rq, float* __restrict__ rs, long rqrow, long rsrow,
    int rows, int n, int i8) {
    constexpr int nkt = LR >> 6;
    __shared__ __attribute__((aligned(16))) uint32_t sD[nkt][16][64];
    __shared__ __attribute__((aligned(16))) uint32_t sW[16][128];
    __shared__ __attribute__((aligned(16))) float sSD[64];
    __shared__ float sSM[64][4];

    const int m0 = (int)blockIdx.x * 64;
    const int g  = (int)blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const long gc = (long)g * 128 + lane * 4;

    const int d_row = tid >> 2, d_q = tid & 3;
    const int xd = d_row ^ (d_q << 3);
    const int w_row0 = tid >> 2, w_row1 = w_row0 + 64, w_q = tid & 3;
    const int xw0 = w_row0 ^ (w_q << 3), xw1 = w_row1 ^ (w_q << 3);

    if (tid < 64) sSD[tid] = D_s[min(m0 + tid, rows - 1)];
    sSM[tid >> 2][tid & 3] = pf_sm[(long)min(m0 + (tid >> 2), rows - 1) * 4 + (tid & 3)];

    float ax[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int e = 0; e < 4; ++e) ax[r][e] = 0.0f;

    constexpr int total_steps = 4 * nkt;
    const int8_t* dp = D_q + (long)min(m0 + d_row, rows - 1) * LR + d_q * 16;
    const int8_t* wp = Wup_q + (((long)g * 4 * nkt) << 13) + tid * 16;

    uint4 rw0 = *(const uint4*)wp;
    uint4 rw1 = *(const uint4*)(wp + 4096);
    {
        uint4 rd_arr[nkt];
#pragma unroll
        for (int kt = 0; kt < nkt; ++kt) rd_arr[kt] = *(const uint4*)(dp + kt * 64);
#pragma unroll
        for (int kt = 0; kt < nkt; ++kt) {
            sD[kt][d_q * 4 + 0][xd] = rd_arr[kt].x;
            sD[kt][d_q * 4 + 1][xd] = rd_arr[kt].y;
            sD[kt][d_q * 4 + 2][xd] = rd_arr[kt].z;
            sD[kt][d_q * 4 + 3][xd] = rd_arr[kt].w;
        }
    }

    for (int c = 0; c < 4; ++c) {
        int acc[8][4];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[r][e] = 0;

        for (int kt = 0; kt < nkt; ++kt) {
            const int step = c * nkt + kt;
            if (step) lds_barrier();
            sW[w_q * 4 + 0][xw0] = rw0.x; sW[w_q * 4 + 1][xw0] = rw0.y;
            sW[w_q * 4 + 2][xw0] = rw0.z; sW[w_q * 4 + 3][xw0] = rw0.w;
            sW[w_q * 4 + 0][xw1] = rw1.x; sW[w_q * 4 + 1][xw1] = rw1.y;
            sW[w_q * 4 + 2][xw1] = rw1.z; sW[w_q * 4 + 3][xw1] = rw1.w;
            lds_barrier();
            if (step + 1 < total_steps) {
                wp += 8192;
                rw0 = *(const uint4*)wp;
                rw1 = *(const uint4*)(wp + 4096);
            }

            auto dot_half = [&](const r2d_u32x4& a, const r2d_u32x4& bv, int roff) {
                const uint32_t au[4] = { a.x, a.y, a.z, a.w };
                const uint32_t bu[4] = { bv.x, bv.y, bv.z, bv.w };
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        acc[roff + r][e] = r2d_sdot4((int)au[r], (int)bu[e], acc[roff + r][e]);
            };
            const int wa = wave * 8, la = lane * 4;
            r2d_u32x4 a0 = *(const r2d_u32x4*)(&sD[kt][0][wa]);
            r2d_u32x4 bv = *(const r2d_u32x4*)(&sW[0][la]);
#pragma unroll 1
            for (int r = 0; r < 14; r += 2) {
                const int sw0 = (r >> 2) << 3;
                r2d_u32x4 a1 = *(const r2d_u32x4*)(&sD[kt][r][(wa ^ sw0) + 4]);
                dot_half(a0, bv, 0);
                const int r1 = r + 1, sw1 = (r1 >> 2) << 3;
                a0 = *(const r2d_u32x4*)(&sD[kt][r1][wa ^ sw1]);
                const r2d_u32x4 bv1 = *(const r2d_u32x4*)(&sW[r1][la ^ sw1]);
                dot_half(a1, bv, 4);
                a1 = *(const r2d_u32x4*)(&sD[kt][r1][(wa ^ sw1) + 4]);
                dot_half(a0, bv1, 0);
                const int r2 = r + 2, sw2 = (r2 >> 2) << 3;
                a0 = *(const r2d_u32x4*)(&sD[kt][r2][wa ^ sw2]);
                bv = *(const r2d_u32x4*)(&sW[r2][la ^ sw2]);
                dot_half(a1, bv1, 4);
            }
            {
                r2d_u32x4 a1 = *(const r2d_u32x4*)(&sD[kt][14][(wa ^ 24) + 4]);
                dot_half(a0, bv, 0);
                a0 = *(const r2d_u32x4*)(&sD[kt][15][wa ^ 24]);
                const r2d_u32x4 bv1 = *(const r2d_u32x4*)(&sW[15][la ^ 24]);
                dot_half(a1, bv, 4);
                a1 = *(const r2d_u32x4*)(&sD[kt][15][(wa ^ 24) + 4]);
                dot_half(a0, bv1, 0);
                dot_half(a1, bv1, 4);
            }
        }

        const float4 swv = *(const float4*)(Wup_s + (long)c * n + gc);
        const float sw[4] = { swv.x, swv.y, swv.z, swv.w };
        const float4 gv = *(const float4*)(gain + (long)c * n + gc);
        const float gf[4] = { gv.x + wadd, gv.y + wadd, gv.z + wadd, gv.w + wadd };
        const uint16_t* h_base = h + (long)c * n + gc;
        uint2 hv_cur = (m0 + wave * 8 < rows) ? *(const uint2*)(h_base + (long)(m0 + wave * 8) * hrow) : make_uint2(0u, 0u);
#pragma unroll 1
        for (int r = 0; r < 8; ++r) {
            const int m = m0 + wave * 8 + r;
            uint2 hv_nxt = (r + 1 < 8 && m + 1 < rows) ? *(const uint2*)(h_base + (long)(m + 1) * hrow) : make_uint2(0u, 0u);
            if (m < rows) {
                const float sa_r = sSD[wave * 8 + r];
                const float sm_mc = sSM[wave * 8 + r][c];
                const float nf[4] = {
                    hcf_n(hv_cur.x & 0xffffu, sm_mc, gf[0]),
                    hcf_n(hv_cur.x >> 16,     sm_mc, gf[1]),
                    hcf_n(hv_cur.y & 0xffffu, sm_mc, gf[2]),
                    hcf_n(hv_cur.y >> 16,     sm_mc, gf[3])
                };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float sg = hcf_sigmoid((float)acc[r][e] * (sa_r * sw[e]));
                    ax[r][e] += sg * nf[e];
                }
            }
            hv_cur = hv_nxt;
        }
    }

#pragma unroll 1
    for (int r = 0; r < 8; ++r) {
        const int m = m0 + wave * 8 + r;
        if (m < rows) {
            float xf[4];
            uint16_t xb[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                xb[e] = f32_to_bf16(ax[r][e] * 0.25f);
                xf[e] = bf16_to_f32(xb[e]);
            }
            *(uint2*)(x + (long)m * xrow + gc) =
                make_uint2((uint32_t)xb[0] | ((uint32_t)xb[1] << 16),
                           (uint32_t)xb[2] | ((uint32_t)xb[3] << 16));
            if constexpr (HAS_Q) {
                float am = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
                am = r2d_wave_max(am);
                uint32_t qw = 0u;
                if (i8) {
                    const float s8 = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
                    if (lane == 0) qs[(long)m * srow + g] = s8;
                    const float inv = 1.0f / s8;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        qw |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(xf[e] * inv, -127.0f), 127.0f))
                              << (8 * e);
                } else {
                    const float s8 = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
                    if (lane == 0) qs[(long)m * srow + g] = s8;
                    const float inv = 1.0f / s8;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        qw |= r2d_fp8::f32_to_e4m3(fminf(fmaxf(xf[e] * inv, -448.0f), 448.0f)) << (8 * e);
                }
                *(uint32_t*)(q + (long)m * qrow + gc) = qw;
            }
            if constexpr (HAS_RQ) {
                float r0 = xf[0], r1 = xf[1], r2 = xf[2], r3 = xf[3];
                {
                    const float a0 = r0, b0 = r1, a1 = r2, b1 = r3;
                    r0 = a0 + b0; r1 = a0 - b0; r2 = a1 + b1; r3 = a1 - b1;
                }
                {
                    const float a0 = r0, b0 = r2, a1 = r1, b1 = r3;
                    r0 = a0 + b0; r2 = a0 - b0; r1 = a1 + b1; r3 = a1 - b1;
                }
                float rw4[4] = { r0, r1, r2, r3 };
                auto fwht_step = [&](auto xor_fn, int mask) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float o = xor_fn(rw4[e]);
                        rw4[e] = (lane & mask) ? o - rw4[e] : rw4[e] + o;
                    }
                };
                fwht_step([](float v) { return r2d_xor_lane<1>(v); }, 1);
                fwht_step([](float v) { return r2d_xor_lane<2>(v); }, 2);
                fwht_step([](float v) { return r2d_xor_lane<4>(v); }, 4);
                fwht_step([](float v) { return r2d_xor_lane<8>(v); }, 8);
                fwht_step([](float v) { return r2d_xor_lane<16>(v); }, 16);
                float ra = fmaxf(fmaxf(fabsf(rw4[0]), fabsf(rw4[1])), fmaxf(fabsf(rw4[2]), fabsf(rw4[3])));
                ra = r2d_wave_max(ra);
                const float rsc = ra > 0.0f ? ra * (1.0f / (i8 ? 127.0f : 448.0f)) : 1.0f;
                if (lane == 0) rs[(long)m * rsrow + g] = rsc;
                const float rinv = 1.0f / rsc;
                uint32_t rw = 0u;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    rw |= (i8 ? (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(rw4[e] * rinv, -127.0f), 127.0f))
                              : r2d_fp8::f32_to_e4m3(fminf(fmaxf(rw4[e] * rinv, -448.0f), 448.0f)))
                          << (8 * e);
                *(uint32_t*)(rq + (long)m * rqrow + gc) = rw;
            }
        }
    }
}

/* Fused [optional hc_write] + norm -> Nf (f16 [rows, 4*n]) + inj (bf16 [rows, 4]): 4 streams x 64 threads/stream. */
template <bool WR = false>
__global__ __launch_bounds__(256) void hcf_norm_inj_pf_kernel(
    uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain, float wadd,
    const uint16_t* __restrict__ injw, uint16_t* __restrict__ Nf, uint16_t* __restrict__ inj,
    long irow, int n, float eps,
    const uint16_t* __restrict__ y = nullptr, long yrow = 0,
    const uint16_t* __restrict__ injp = nullptr, long iprow = 0) {
    __shared__ float red[4][2];
    __shared__ float ired[4][4][2];
    const int m = blockIdx.x, tid = threadIdx.x;
    const int c = tid >> 6, v = tid & 63, lane = tid & 31, wv = (tid >> 5) & 1;
    const int HN = 4 * n, nch = n >> 3;
    uint16_t* hr = h + (long)m * hrow + (long)c * n;
    const float g_injp = WR ? bf16_to_f32(injp[(long)m * iprow + c]) : 0.0f;

    float ss = 0.0f;
    constexpr int MAX_CH = 5;  /* n <= 2560 -> nch <= 320 -> 5 chunks per thread */
    if (nch <= 64 * MAX_CH) {
        r2d_u32x4 hv[MAX_CH];
#pragma unroll
        for (int j = 0; j < MAX_CH; ++j) {
            const int idx = v + 64 * j;
            if (idx < nch) {
                r2d_u32x4 vec = *(const r2d_u32x4*)(hr + idx * 8);
                if constexpr (WR) {
                    const r2d_u32x4 yv = *(const r2d_u32x4*)(y + (long)m * yrow + idx * 8);
                    const uint32_t hd[4] = { vec.x, vec.y, vec.z, vec.w };
                    const uint32_t yd[4] = { yv.x, yv.y, yv.z, yv.w };
                    uint32_t nh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint16_t h0 = f32_to_bf16(bf16_to_f32((uint16_t)hd[e]) + g_injp * bf16_to_f32((uint16_t)yd[e]));
                        const uint16_t h1 = f32_to_bf16(bf16_to_f32((uint16_t)(hd[e] >> 16)) + g_injp * bf16_to_f32((uint16_t)(yd[e] >> 16)));
                        const float a = bf16_to_f32(h0);
                        const float b = bf16_to_f32(h1);
                        ss += a * a;
                        ss += b * b;
                        nh[e] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                    }
                    vec = (r2d_u32x4){ nh[0], nh[1], nh[2], nh[3] };
                    *(r2d_u32x4*)(hr + idx * 8) = vec;
                } else {
                    const uint32_t d[4] = { vec.x, vec.y, vec.z, vec.w };
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float a = bf16_to_f32((uint16_t)d[e]);
                        const float b = bf16_to_f32((uint16_t)(d[e] >> 16));
                        ss += a * a;
                        ss += b * b;
                    }
                }
                hv[j] = vec;
            }
        }
        ss = r2d_wave_sum(ss);
        if (lane == 0) red[c][wv] = ss;
        lds_barrier();
        const float sm = 1.0f / sqrtf((red[c][0] + red[c][1]) / (float)n + eps);

        float ip[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int j = 0; j < MAX_CH; ++j) {
            const int idx = v + 64 * j;
            if (idx < nch) {
                const long k0 = (long)c * n + (long)idx * 8;
                const float4 g0 = *(const float4*)(gain + k0);
                const float4 g1 = *(const float4*)(gain + k0 + 4);
                const uint32_t hw[4] = { hv[j].x, hv[j].y, hv[j].z, hv[j].w };
                const float gg[8] = { g0.x + wadd, g0.y + wadd, g0.z + wadd, g0.w + wadd,
                                      g1.x + wadd, g1.y + wadd, g1.z + wadd, g1.w + wadd };
                float nv[8];
                uint32_t ad[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    nv[2 * e]     = hcf_n(hw[e] & 0xffffu, sm, gg[2 * e]);
                    nv[2 * e + 1] = hcf_n(hw[e] >> 16, sm, gg[2 * e + 1]);
                    ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
                }
                *(r2d_u32x4*)(Nf + (long)m * HN + k0) = (r2d_u32x4){ ad[0], ad[1], ad[2], ad[3] };
                if (injw) {
#pragma unroll
                    for (int cc = 0; cc < 4; ++cc) {
                        const r2d_u32x4 iv = *(const r2d_u32x4*)(injw + (long)cc * HN + k0);
                        const uint32_t iw[4] = { iv.x, iv.y, iv.z, iv.w };
                        float u = ip[cc];
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const uint32_t iw16 = hcf_pk16(bf16_to_f32((uint16_t)iw[e]),
                                                           bf16_to_f32((uint16_t)(iw[e] >> 16)));
                            u = r2d_hcf::fdot2(ad[e], iw16, u);
                        }
                        ip[cc] = u;
                    }
                }
            }
        }
        if (!inj) return;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            const float u = r2d_wave_sum(ip[cc]);
            if (lane == 0) ired[cc][c][wv] = u;
        }
    } else {
        for (int idx = v; idx < nch; idx += 64) {
            r2d_u32x4 vec = *(const r2d_u32x4*)(hr + idx * 8);
            if constexpr (WR) {
                const r2d_u32x4 yv = *(const r2d_u32x4*)(y + (long)m * yrow + idx * 8);
                const uint32_t hd[4] = { vec.x, vec.y, vec.z, vec.w };
                const uint32_t yd[4] = { yv.x, yv.y, yv.z, yv.w };
                uint32_t nh[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint16_t h0 = f32_to_bf16(bf16_to_f32((uint16_t)hd[e]) + g_injp * bf16_to_f32((uint16_t)yd[e]));
                    const uint16_t h1 = f32_to_bf16(bf16_to_f32((uint16_t)(hd[e] >> 16)) + g_injp * bf16_to_f32((uint16_t)(yd[e] >> 16)));
                    const float a = bf16_to_f32(h0);
                    const float b = bf16_to_f32(h1);
                    ss += a * a;
                    ss += b * b;
                    nh[e] = (uint32_t)h0 | ((uint32_t)h1 << 16);
                }
                *(r2d_u32x4*)(hr + idx * 8) = (r2d_u32x4){ nh[0], nh[1], nh[2], nh[3] };
            } else {
                const uint32_t d[4] = { vec.x, vec.y, vec.z, vec.w };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float a = bf16_to_f32((uint16_t)d[e]);
                    const float b = bf16_to_f32((uint16_t)(d[e] >> 16));
                    ss += a * a;
                    ss += b * b;
                }
            }
        }
        ss = r2d_wave_sum(ss);
        if (lane == 0) red[c][wv] = ss;
        lds_barrier();
        const float sm = 1.0f / sqrtf((red[c][0] + red[c][1]) / (float)n + eps);

        float ip[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int idx = v; idx < nch; idx += 64) {
            const long k0 = (long)c * n + (long)idx * 8;
            const r2d_u32x4 vec = *(const r2d_u32x4*)(hr + idx * 8);
            const float4 g0 = *(const float4*)(gain + k0);
            const float4 g1 = *(const float4*)(gain + k0 + 4);
            const uint32_t hw[4] = { vec.x, vec.y, vec.z, vec.w };
            const float gg[8] = { g0.x + wadd, g0.y + wadd, g0.z + wadd, g0.w + wadd,
                                  g1.x + wadd, g1.y + wadd, g1.z + wadd, g1.w + wadd };
            float nv[8];
            uint32_t ad[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                nv[2 * e]     = hcf_n(hw[e] & 0xffffu, sm, gg[2 * e]);
                nv[2 * e + 1] = hcf_n(hw[e] >> 16, sm, gg[2 * e + 1]);
                ad[e] = hcf_pk16(nv[2 * e], nv[2 * e + 1]);
            }
            *(r2d_u32x4*)(Nf + (long)m * HN + k0) = (r2d_u32x4){ ad[0], ad[1], ad[2], ad[3] };
            if (injw) {
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) {
                    const r2d_u32x4 iv = *(const r2d_u32x4*)(injw + (long)cc * HN + k0);
                    const uint32_t iw[4] = { iv.x, iv.y, iv.z, iv.w };
                    float u = ip[cc];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint32_t iw16 = hcf_pk16(bf16_to_f32((uint16_t)iw[e]),
                                                       bf16_to_f32((uint16_t)(iw[e] >> 16)));
                        u = r2d_hcf::fdot2(ad[e], iw16, u);
                    }
                    ip[cc] = u;
                }
            }
        }
        if (!inj) return;
#pragma unroll
        for (int cc = 0; cc < 4; ++cc) {
            const float u = r2d_wave_sum(ip[cc]);
            if (lane == 0) ired[cc][c][wv] = u;
        }
    }
    lds_barrier();
    if (tid < 4) {
        float u = 0.0f;
#pragma unroll
        for (int cs = 0; cs < 4; ++cs) u += (ired[tid][cs][0] + ired[tid][cs][1]);
        inj[(long)m * irow + tid] = f32_to_bf16(2.0f * hcf_sigmoid(u * 0.25f));
    }
}

/* Down product via native full-rate v_dot2c_f32_f16: Nf[sr, HN] @ Wdn[lr, HN]^T -> P[KS, sr, lr] (128x128 with half_n tail skip). */
template <int KS = kHcfPfS>
__global__ __launch_bounds__(256)
void hcf_down_f16_kernel(
    const uint16_t* __restrict__ Nf, const uint16_t* __restrict__ Wdn,
    float* __restrict__ P, long pslice_pf, int rows, int n, int HN, int lr) {
    __shared__ __attribute__((aligned(16))) uint32_t sA[16][128];
    __shared__ __attribute__((aligned(16))) uint32_t sB[16][128];

    const int n0 = (int)blockIdx.x * 128;
    const int m0 = (int)blockIdx.y * 128;
    const int s  = (int)blockIdx.z;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 1, wn = wave & 1;
    const int ty = wm * 4 + (lane >> 3);
    const int tx = wn * 8 + (lane & 7);
    const int lr_i = tid >> 2, lk_i = tid & 3;
    const bool half_n = (n0 + 64 >= lr);

    const int K_slice = HN / KS;
    const long kc = (long)s * K_slice + lk_i * 8;
    const uint16_t* ap0 = Nf  + (long)min(m0 + lr_i + 0,  rows - 1) * HN + kc;
    const uint16_t* ap1 = Nf  + (long)min(m0 + lr_i + 64, rows - 1) * HN + kc;
    const uint16_t* bp0 = Wdn + (long)(n0 + lr_i + 0)  * HN + kc;
    const uint16_t* bp1 = half_n ? nullptr : (Wdn + (long)(n0 + lr_i + 64) * HN + kc);

    float acc[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    r2d_u32x4 ra0 = *(const r2d_u32x4*)ap0;
    r2d_u32x4 ra1 = *(const r2d_u32x4*)ap1;
    r2d_u32x4 rb0 = *(const r2d_u32x4*)bp0;
    r2d_u32x4 rb1 = half_n ? (r2d_u32x4)0u : *(const r2d_u32x4*)bp1;

    const int xsw = lk_i << 3;
    const int x0  = (lr_i + 0) ^ xsw;
    const int x1  = (lr_i + 64) ^ xsw;
    const int kb  = lk_i << 2;
    const int nk  = K_slice >> 5;
    for (int kt = 0; kt < nk; ++kt) {
        if (kt) lds_barrier();
        sA[kb + 0][x0] = ra0.x; sA[kb + 1][x0] = ra0.y; sA[kb + 2][x0] = ra0.z; sA[kb + 3][x0] = ra0.w;
        sA[kb + 0][x1] = ra1.x; sA[kb + 1][x1] = ra1.y; sA[kb + 2][x1] = ra1.z; sA[kb + 3][x1] = ra1.w;
        sB[kb + 0][x0] = rb0.x; sB[kb + 1][x0] = rb0.y; sB[kb + 2][x0] = rb0.z; sB[kb + 3][x0] = rb0.w;
        if (!half_n) {
            sB[kb + 0][x1] = rb1.x; sB[kb + 1][x1] = rb1.y; sB[kb + 2][x1] = rb1.z; sB[kb + 3][x1] = rb1.w;
        }
        lds_barrier();
        if (kt + 1 < nk) {
            const int ko = (kt + 1) * 32;
            ra0 = *(const r2d_u32x4*)(ap0 + ko);
            ra1 = *(const r2d_u32x4*)(ap1 + ko);
            rb0 = *(const r2d_u32x4*)(bp0 + ko);
            if (!half_n) rb1 = *(const r2d_u32x4*)(bp1 + ko);
        }
        if (half_n) {
#pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                const int xorm = (kp & 12) << 1;
                const r2d_u32x4 a0v = *(const r2d_u32x4*)&sA[kp][(ty * 4) ^ xorm];
                const r2d_u32x4 a1v = *(const r2d_u32x4*)&sA[kp][(ty * 4 + 64) ^ xorm];
                const r2d_u32x4 b0v = *(const r2d_u32x4*)&sB[kp][(tx * 4) ^ xorm];
                const uint32_t au[8] = { a0v.x, a0v.y, a0v.z, a0v.w, a1v.x, a1v.y, a1v.z, a1v.w };
                const uint32_t bu[4] = { b0v.x, b0v.y, b0v.z, b0v.w };
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] = r2d_hcf::fdot2(au[r], bu[c], acc[r][c]);
            }
        } else {
#pragma unroll 2
            for (int kp = 0; kp < 16; ++kp) {
                const int xorm = (kp & 12) << 1;
                const r2d_u32x4 a0v = *(const r2d_u32x4*)&sA[kp][(ty * 4) ^ xorm];
                const r2d_u32x4 a1v = *(const r2d_u32x4*)&sA[kp][(ty * 4 + 64) ^ xorm];
                const r2d_u32x4 b0v = *(const r2d_u32x4*)&sB[kp][(tx * 4) ^ xorm];
                const r2d_u32x4 b1v = *(const r2d_u32x4*)&sB[kp][(tx * 4 + 64) ^ xorm];
                const uint32_t au[8] = { a0v.x, a0v.y, a0v.z, a0v.w, a1v.x, a1v.y, a1v.z, a1v.w };
                const uint32_t bu[8] = { b0v.x, b0v.y, b0v.z, b0v.w, b1v.x, b1v.y, b1v.z, b1v.w };
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 8; ++c)
                        acc[r][c] = r2d_hcf::fdot2(au[r], bu[c], acc[r][c]);
            }
        }
    }

    float* Ps = P + (long)s * pslice_pf;
    const int col0 = n0 + tx * 4;
    const int col1 = col0 + 64;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int m = m0 + ty * 4 + r;
        if (m < rows) {
            float* pr = Ps + (long)m * lr;
            *(float4*)(pr + col0) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            if (!half_n) *(float4*)(pr + col1) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int m = m0 + ty * 4 + 64 + r;
        if (m < rows) {
            float* pr = Ps + (long)m * lr;
            *(float4*)(pr + col0) = make_float4(acc[4 + r][0], acc[4 + r][1], acc[4 + r][2], acc[4 + r][3]);
            if (!half_n) *(float4*)(pr + col1) = make_float4(acc[4 + r][4], acc[4 + r][5], acc[4 + r][6], acc[4 + r][7]);
        }
    }
}

/* Vectorized partial sum across NS slices: D = silu(sum_s P[s] / 4), bf16-rounded to f16. */
template <int NS = kHcfPfS>
__global__ __launch_bounds__(256) void hcf_dsum_f16_kernel(
    const float* __restrict__ P, long pslice_pf, uint16_t* __restrict__ D, int rows, int lr) {
    const int w4 = lr >> 2;
    const long o = (long)blockIdx.x * 256 + threadIdx.x;
    if (o >= (long)rows * w4) return;
    const int m = (int)(o / w4), j4 = (int)(o - (long)m * w4) * 4;
    const float* pp = P + (long)m * lr + j4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        const float4 t = *(const float4*)(pp + (long)s * pslice_pf);
        s0 += t.x; s1 += t.y; s2 += t.z; s3 += t.w;
    }
    const float vs[4] = { s0 * 0.25f, s1 * 0.25f, s2 * 0.25f, s3 * 0.25f };
    float u[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float sv = vs[e] * hcf_sigmoid(vs[e]);
        u[e] = bf16_to_f32(f32_to_bf16(sv));
    }
    *(uint2*)(D + (long)m * lr + j4) =
        make_uint2(hcf_pk16(u[0], u[1]), hcf_pk16(u[2], u[3]));
}

/* Up product via native full-rate v_dot2c_f32_f16 + register-only mix and twins (0 epilogue LDS). */
template <int LR>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void hcf_upmix_f16_kernel(
    const uint16_t* __restrict__ D, const uint16_t* __restrict__ Wup,
    const uint16_t* __restrict__ Nf, uint16_t* __restrict__ x, long xrow,
    uint8_t* __restrict__ q, float* __restrict__ qs, long qrow, long srow,
    uint8_t* __restrict__ rq, float* __restrict__ rs, long rqrow, long rsrow,
    int rows, int n, int i8) {
    __shared__ __attribute__((aligned(16))) uint32_t sD[8][32];
    __shared__ __attribute__((aligned(16))) uint32_t sW[8][4][128];

    const int m0 = (int)blockIdx.x * 32;
    const int g  = (int)blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int HN = 4 * n;

    const int lr_d = tid >> 1, lk_d = tid & 1;
    const int lch  = tid >> 1, lk_w = tid & 1;
    const uint16_t* dp = D + (long)min(m0 + lr_d, rows - 1) * LR + lk_d * 8;
    const uint16_t* wp[4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
        wp[c] = Wup + ((long)c * n + (long)g * 128 + lch) * LR + lk_w * 8;

    float acc[4][4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[r][c][e] = 0.0f;

    r2d_u32x4 rd = (r2d_u32x4)0u;
    r2d_u32x4 rw[4];
    if (tid < 64) rd = *(const r2d_u32x4*)dp;
#pragma unroll
    for (int c = 0; c < 4; ++c) rw[c] = *(const r2d_u32x4*)wp[c];

    for (int kt = 0; kt < LR / 16; ++kt) {
        if (kt > 0) lds_barrier();
        if (tid < 64) {
            const int xd = lr_d ^ (lk_d << 4);
            const int kd = lk_d << 2;
            sD[kd + 0][xd] = rd.x;
            sD[kd + 1][xd] = rd.y;
            sD[kd + 2][xd] = rd.z;
            sD[kd + 3][xd] = rd.w;
        }
        const int xw = lch ^ (lk_w << 4);
        const int kw = lk_w << 2;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            sW[kw + 0][c][xw] = rw[c].x;
            sW[kw + 1][c][xw] = rw[c].y;
            sW[kw + 2][c][xw] = rw[c].z;
            sW[kw + 3][c][xw] = rw[c].w;
        }
        lds_barrier();
        if (kt + 1 < LR / 16) {
            const int koff = (kt + 1) * 16;
            if (tid < 64) rd = *(const r2d_u32x4*)(dp + koff);
#pragma unroll
            for (int c = 0; c < 4; ++c) rw[c] = *(const r2d_u32x4*)(wp[c] + koff);
        }
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
            const int xorm = (kp & 4) << 2;
            const r2d_u32x4 av = *(const r2d_u32x4*)&sD[kp][(wave * 4) ^ xorm];
            const uint32_t au[4] = { av.x, av.y, av.z, av.w };
            const int wcol = (lane * 4) ^ xorm;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const r2d_u32x4 bv = *(const r2d_u32x4*)&sW[kp][c][wcol];
                const uint32_t bu[4] = { bv.x, bv.y, bv.z, bv.w };
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        acc[r][c][e] = r2d_hcf::fdot2(au[r], bu[e], acc[r][c][e]);
            }
        }
    }

    const long gc = (long)g * 128 + lane * 4;
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int m = m0 + wave * 4 + r;
        if (m >= rows) break;
        float ax[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint2 nv = *(const uint2*)(Nf + (long)m * HN + (long)c * n + gc);
            const h2 n01 = __builtin_bit_cast(h2, nv.x);
            const h2 n23 = __builtin_bit_cast(h2, nv.y);
            const float nf[4] = { (float)n01[0], (float)n01[1], (float)n23[0], (float)n23[1] };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float sg = bf16_to_f32(f32_to_bf16(hcf_sigmoid(acc[r][c][e])));
                ax[e] += sg * nf[e];
            }
        }
        float xf[4];
        uint16_t xb[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            xb[e] = f32_to_bf16(ax[e] * 0.25f);
            xf[e] = bf16_to_f32(xb[e]);
        }
        *(uint2*)(x + (long)m * xrow + gc) =
            make_uint2((uint32_t)xb[0] | ((uint32_t)xb[1] << 16),
                       (uint32_t)xb[2] | ((uint32_t)xb[3] << 16));
        if (!q && !rq) continue;
        if (q) {
            float am = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
            am = r2d_wave_max(am);
            uint32_t qw = 0u;
            if (i8) {
                const float s8 = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
                if (lane == 0) qs[(long)m * srow + g] = s8;
                const float inv = 1.0f / s8;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    qw |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(xf[e] * inv, -127.0f), 127.0f))
                          << (8 * e);
            } else {
                const float s8 = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
                if (lane == 0) qs[(long)m * srow + g] = s8;
                const float inv = 1.0f / s8;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    qw |= r2d_fp8::f32_to_e4m3(fminf(fmaxf(xf[e] * inv, -448.0f), 448.0f)) << (8 * e);
            }
            *(uint32_t*)(q + (long)m * qrow + gc) = qw;
        }
        if (!rq) continue;
        float r0 = xf[0], r1 = xf[1], r2 = xf[2], r3 = xf[3];
        {
            const float a0 = r0, b0 = r1, a1 = r2, b1 = r3;
            r0 = a0 + b0; r1 = a0 - b0; r2 = a1 + b1; r3 = a1 - b1;
        }
        {
            const float a0 = r0, b0 = r2, a1 = r1, b1 = r3;
            r0 = a0 + b0; r2 = a0 - b0; r1 = a1 + b1; r3 = a1 - b1;
        }
        float rw4[4] = { r0, r1, r2, r3 };
        auto fwht_step = [&](int mask) {
            if (mask == 1) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float o = r2d_xor_lane<1>(rw4[e]);
                    rw4[e] = (lane & 1) ? o - rw4[e] : rw4[e] + o;
                }
            } else if (mask == 2) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float o = r2d_xor_lane<2>(rw4[e]);
                    rw4[e] = (lane & 2) ? o - rw4[e] : rw4[e] + o;
                }
            } else if (mask == 4) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float o = r2d_xor_lane<4>(rw4[e]);
                    rw4[e] = (lane & 4) ? o - rw4[e] : rw4[e] + o;
                }
            } else if (mask == 8) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float o = r2d_xor_lane<8>(rw4[e]);
                    rw4[e] = (lane & 8) ? o - rw4[e] : rw4[e] + o;
                }
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float o = r2d_xor_lane<16>(rw4[e]);
                    rw4[e] = (lane & 16) ? o - rw4[e] : rw4[e] + o;
                }
            }
        };
        fwht_step(1); fwht_step(2); fwht_step(4); fwht_step(8); fwht_step(16);
        float ra = fmaxf(fmaxf(fabsf(rw4[0]), fabsf(rw4[1])), fmaxf(fabsf(rw4[2]), fabsf(rw4[3])));
        ra = r2d_wave_max(ra);
        const float rsc = ra > 0.0f ? ra * (1.0f / (i8 ? 127.0f : 448.0f)) : 1.0f;
        if (lane == 0) rs[(long)m * rsrow + g] = rsc;
        const float rinv = 1.0f / rsc;
        uint32_t rw = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e)
            rw |= (i8 ? (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(rw4[e] * rinv, -127.0f), 127.0f))
                      : r2d_fp8::f32_to_e4m3(fminf(fmaxf(rw4[e] * rinv, -448.0f), 448.0f)))
                  << (8 * e);
        *(uint32_t*)(rq + (long)m * rqrow + gc) = rw;
    }
}

/* One quarter of a group's W_up rows into registers: thread t takes sixteen-code chunks t,
 * t+256, ... (an index past the last is clamped, so every load is issued) and the scales of
 * staged rows t and t+256. Staged row R is W_up row (R/128)*n + g*128 + R%128. */
template <int LPT, int HC, int NTH = 256, bool NT = false>
__device__ __forceinline__ void hcf_up_load(r2d_u32x4 (&rc)[LPT], float (&rsv)[(HC * 128 + NTH - 1) / NTH],
                                            const uint8_t* __restrict__ up, long uld, int n, int g,
                                            int tid, int nur, int qch, int QB, int lr, int qq) {
    const int last = nur * qch - 1;
#pragma unroll
    for (int i = 0; i < LPT; ++i) {
        const int qd = min(tid + NTH * i, last), R = qd / qch;
        const r2d_u32x4* p = (const r2d_u32x4*)(up + ((long)(R >> 7) * n + (long)g * 128 + (R & 127)) * uld +
                                                qq * QB + (qd - R * qch) * 16);
        rc[i] = NT ? __builtin_nontemporal_load(p) : *p;
    }
#pragma unroll
    for (int i = 0; i < (HC * 128 + NTH - 1) / NTH; ++i) {
        const int R = min(tid + NTH * i, nur - 1);
        const float* sp = (const float*)(up + ((long)(R >> 7) * n + (long)g * 128 + (R & 127)) * uld + lr) + qq;
        rsv[i] = NT ? __builtin_nontemporal_load(sp) : *sp;
    }
}

template <int RT, int HC, int LR, bool PLANE, int NW = 8, bool DSUM = false,
          int FIXED_ROWS = 0, int PFD_OVR = 0>
__device__ __forceinline__ void hcf_upmix_kernel_body(
    const uint16_t* __restrict__ D, const float* __restrict__ P, long pslice, int pw, int ns,
    const uint8_t* __restrict__ up,
    long uld, const uint16_t* __restrict__ Up, const uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain,
    float wadd, const float* __restrict__ sc, uint16_t* __restrict__ x, long xrow,
    uint8_t* __restrict__ q, float* __restrict__ qs,
    long qrow, long srow, uint8_t* __restrict__ rq, float* __restrict__ rs, long rqrow,
    long rsrow, int rows, int n, int i8) {
    constexpr int BM = RT * 16, hc = HC, lr = LR, NTH = NW * 32;
    constexpr int QCH = LR / 4 / 16;                 /* sixteen-code chunks a quarter */
    constexpr int LPT = (HC * 128 * QCH + NTH - 1) / NTH; /* chunks a thread stages */
    constexpr int SPT = (HC * 128 + NTH - 1) / NTH;  /* scales a thread stages */
    constexpr int TPW = HC * 8 / NW;                 /* column tiles a wave (of HC * 8) */
    constexpr int PFD = PFD_OVR > 0 ? PFD_OVR : (PLANE ? 1 : (NW > 8 ? 2 : 1)); /* quarters in flight */
    constexpr int QU = PFD > 1 ? 4 : 1;              /* the quarter loop unrolled when it alternates */
    constexpr int ACC_N = FIXED_ROWS > 0 ? FIXED_ROWS : BM;
    constexpr int BM_STEP = (FIXED_ROWS > 0 && NW == 16) ? FIXED_ROWS : BM;
    static_assert(!(PLANE && (NW != 8 || DSUM)), "the prefill form is eight waves over a stored d");
    extern __shared__ __attribute__((aligned(16))) unsigned char hcf_lds[];
    const int m0 = blockIdx.x * BM_STEP, g = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, col = lane & 15;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    constexpr int dp = LR + 8, QB = LR / 4, qch = QCH, nur = HC * 128;
    uint16_t* dA = (uint16_t*)hcf_lds;
    uint8_t* cq = hcf_lds + (size_t)BM * dp * 2;          /* [nur][QB] codes of a quarter */
    float* sq = (float*)(cq + (size_t)nur * QB);         /* [nur] its scales, times 2^8 */

    r2d_u32x4 rc[PFD][LPT];
    float rsv[PFD][SPT];
    if constexpr (!PLANE) {
#pragma unroll
        for (int f = 0; f < PFD; ++f)
            hcf_up_load<LPT, HC, NTH, (!PLANE && NW == 16)>(rc[f], rsv[f], up, uld, n, g, tid, nur, qch, QB, lr, f);
    }

    if constexpr (DSUM) {
        /* d from the down product's partials, as hcf_dsum_kernel forms it (the slices summed in
         * order, then silu of the mean over the streams, rounded to bf16, held as f16): every
         * block sums them for its rows rather than a launch before it. Four columns a thread. */
        const float inv_hc = 1.0f / (float)HC;
        for (int idx = tid; idx < ACC_N * (lr / 4); idx += NTH) {
            const int ml = idx / (lr / 4), jj = (idx - ml * (lr / 4)) * 4, m = m0 + ml;
            uint32_t w0 = 0u, w1 = 0u;
            if (m < rows) {
                const float* pp = P + (long)m * pw + jj;
                float4 t[kHcfDecS];
#pragma unroll
                for (int s = 0; s < kHcfDecS; ++s)
                    t[s] = s < ns ? *(const float4*)(pp + (long)s * pslice) : make_float4(0.f, 0.f, 0.f, 0.f);
                float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
                for (int s = 0; s < kHcfDecS; ++s)
                    if (s < ns) { v[0] += t[s].x; v[1] += t[s].y; v[2] += t[s].z; v[3] += t[s].w; }
                uint32_t dv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float u = v[e] * inv_hc;
                    u = u * hcf_sigmoid(u);
                    dv[e] = hcf_pk16(bf16_to_f32(f32_to_bf16(u)), 0.0f) & 0xffffu;
                }
                w0 = dv[0] | (dv[1] << 16);
                w1 = dv[2] | (dv[3] << 16);
            }
            *(uint2*)(dA + ml * dp + jj) = make_uint2(w0, w1);
        }
    } else {
        /* d for the block's rows: eight values a chunk, rows past the last zero. */
        for (int idx = tid; idx < BM * (lr / 8); idx += NTH) {
            const int ml = idx / (lr / 8), jj = (idx - ml * (lr / 8)) * 8, m = m0 + ml;
            const uint4 v = m < rows ? *(const uint4*)(D + (long)m * lr + jj) : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(dA + ml * dp + jj) = v;
        }
    }

    v8f acc[RT][TPW];
    float acc_f[ACC_N];
    if constexpr (!PLANE && NW == 16) {
#pragma unroll
        for (int m = 0; m < ACC_N; ++m) acc_f[m] = 0.0f;
    } else {
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int i = 0; i < TPW; ++i) acc[rt][i] = (v8f)(0.0f);
    }
    if constexpr (PLANE) {
        /* The weights' fragments straight from the f16 plane (hcf_plane_kernel's), in L2: rows
         * of the group's tiles, sixteen k a load pair, the WMMAs chained with no scale. */
        __syncthreads();
        const uint16_t* urow[TPW];
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int R = (wave * TPW + i) * 16 + col;
            urow[i] = Up + ((long)(R >> 7) * n + (long)g * 128 + (R & 127)) * LR;
        }
#pragma unroll 4
        for (int kk = 0; kk < LR / 16; ++kk) {
            v16hf a[RT];
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                const uint16_t* ap = dA + (rt * 16 + col) * dp + kk * 16;
                union { uint4 w[2]; v16hf f; } u;
                u.w[0] = ((const uint4*)ap)[0];
                u.w[1] = ((const uint4*)ap)[1];
                a[rt] = u.f;
            }
#pragma unroll
            for (int i = 0; i < TPW; ++i) {
                union { r2d_u32x4 w[2]; v16hf f; } b;
                const r2d_u32x4* bp = (const r2d_u32x4*)(urow[i] + kk * 16);
                b.w[0] = bp[0];
                b.w[1] = bp[1];
#pragma unroll
                for (int rt = 0; rt < RT; ++rt) acc[rt][i] = r2d::mma(a[rt], b.f, acc[rt][i]);
            }
        }
    } else
#pragma unroll QU
    for (int qq = 0; qq < 4; ++qq) {
        /* PFD quarters in flight: quarter qq is staged from rc[qq % PFD], which then takes
         * quarter qq + PFD. */
        __syncthreads();                                   /* the previous quarter is consumed */
#pragma unroll
        for (int i = 0; i < LPT; ++i) {
            const int qd = min(tid + NTH * i, nur * qch - 1), R = qd / qch;
            *(r2d_u32x4*)(cq + R * QB + (qd - R * qch) * 16) = rc[qq % PFD][i];
        }
#pragma unroll
        for (int i = 0; i < SPT; ++i) sq[min(tid + NTH * i, nur - 1)] = rsv[qq % PFD][i] * 256.0f;
        __syncthreads();
        if (qq + PFD < 4)
            hcf_up_load<LPT, HC, NTH, (!PLANE && NW == 16)>(rc[qq % PFD], rsv[qq % PFD], up, uld, n, g, tid, nur, qch, QB, lr,
                                      qq + PFD);
        if constexpr (!PLANE && NW == 16) {
            const float ws = sq[tid];
            for (int kk = 0; kk < qch; ++kk) {
                uint32_t bd[8];
                hcf_codes16(*(const uint4*)(cq + tid * QB + kk * 16), bd);
                const int k = qq * QB + kk * 16;
                if constexpr (FIXED_ROWS > 0 || RT == 2) {
                    constexpr int MR = FIXED_ROWS > 0 ? FIXED_ROWS : BM;
#pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const uint4 d0 = *(const uint4*)(dA + m * dp + k);
                        const uint4 d1 = *(const uint4*)(dA + m * dp + k + 8);
                        const float t = r2d_hcf::fdot2(
                            d0.x, bd[0],
                            r2d_hcf::fdot2(
                                d0.y, bd[1],
                                r2d_hcf::fdot2(
                                    d0.z, bd[2],
                                    r2d_hcf::fdot2(
                                        d0.w, bd[3],
                                        r2d_hcf::fdot2(
                                            d1.x, bd[4],
                                            r2d_hcf::fdot2(
                                                d1.y, bd[5],
                                                r2d_hcf::fdot2(d1.z, bd[6],
                                                               r2d_hcf::fdot2_zero(d1.w, bd[7]))))))));
                        acc_f[m] = fmaf(ws, t, acc_f[m]);
                    }
                } else {
                    const int nloc = min(BM, rows - m0);
                    for (int m = 0; m < nloc; ++m) {
                        const uint4 d0 = *(const uint4*)(dA + m * dp + k);
                        const uint4 d1 = *(const uint4*)(dA + m * dp + k + 8);
                        const float t = r2d_hcf::fdot2(
                            d0.x, bd[0],
                            r2d_hcf::fdot2(
                                d0.y, bd[1],
                                r2d_hcf::fdot2(
                                    d0.z, bd[2],
                                    r2d_hcf::fdot2(
                                        d0.w, bd[3],
                                        r2d_hcf::fdot2(
                                            d1.x, bd[4],
                                            r2d_hcf::fdot2(
                                                d1.y, bd[5],
                                                r2d_hcf::fdot2(d1.z, bd[6],
                                                               r2d_hcf::fdot2_zero(d1.w, bd[7]))))))));
                        acc_f[m] = fmaf(ws, t, acc_f[m]);
                    }
                }
            }
        } else {
        for (int kk = 0; kk < qch; ++kk) {
            const int k = qq * QB + kk * 16;
            v16hf a[RT];
#pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                const uint16_t* ap = dA + (rt * 16 + col) * dp + k;
                union { uint4 w[2]; v16hf f; } u;
                u.w[0] = ((const uint4*)ap)[0];
                u.w[1] = ((const uint4*)ap)[1];
                a[rt] = u.f;
            }
#pragma unroll
            for (int i = 0; i < TPW; ++i) {
                {
                    const int R = (wave * TPW + i) * 16 + col;
                    uint32_t bd[8];
                    hcf_codes16(*(const uint4*)(cq + R * QB + kk * 16), bd);
                    const v16hf b = hcf_frag(bd);
                    const float ws = sq[R];
#pragma unroll
                    for (int rt = 0; rt < RT; ++rt) {
                        const v8f t = r2d::mma(a[rt], b, (v8f)(0.0f));
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[rt][i][e] = fmaf(ws, t[e], acc[rt][i][e]);
                    }
                }
            }
        }
        }
    }
    __syncthreads();                               /* every wave is done with d and the codes */

    constexpr int HC128 = HC * 128;
    constexpr float inv_hc = 1.0f / (float)HC;
    /* The gates in bf16 through LDS, RTE row tiles a pass: at prefill one tile a pass, so the
     * buffer (16 x hc*128 halves) is smaller than d's and more blocks fit a WGP. */
    constexpr int RTE = PLANE ? 1 : RT;
    uint16_t* sg = (uint16_t*)hcf_lds;             /* [RTE*16][hc*128] bf16 gates */
    const int i0 = lane * 4;
    const long gc = (long)g * 128 + i0;
#pragma unroll
    for (int rp = 0; rp < RT; rp += RTE) {
        if (rp) __syncthreads();                       /* the previous pass's gates are consumed */
        if constexpr (!PLANE && NW == 16) {
            if constexpr (FIXED_ROWS > 0 || RT == 2) {
                constexpr int MR = FIXED_ROWS > 0 ? FIXED_ROWS : BM;
#pragma unroll
                for (int m = 0; m < MR; ++m)
                    sg[m * HC128 + tid] = f32_to_bf16(hcf_sigmoid(acc_f[m]));
            } else {
                const int nloc = min(BM, rows - m0);
                for (int m = 0; m < nloc; ++m)
                    sg[m * HC128 + tid] = f32_to_bf16(hcf_sigmoid(acc_f[m]));
            }
        } else {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            const int t = wave * TPW + i, cbase = (t >> 3) * 128 + (t & 7) * 16 + col;
#pragma unroll
            for (int rt = 0; rt < RTE; ++rt)
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    sg[(rt * 16 + accRow(lane, e)) * HC128 + cbase] =
                        f32_to_bf16(hcf_sigmoid(acc[rp + rt][i][e]));
        }
        }
        __syncthreads();

        for (int ml = rp * 16 + wave; ml < (rp + RTE) * 16; ml += NW) {
            const int m = m0 + ml;
            if constexpr (FIXED_ROWS > 0) {
                if (ml >= FIXED_ROWS || m >= rows) break;
            } else {
                if (m >= rows) break;
            }
            float ax[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int c = 0; c < hc; ++c) {
                const float sm = sc[m * kHcfMaxHc + c];
                const long kb = (long)c * n + gc;
                const uint2 hv = *(const uint2*)(h + (long)m * hrow + kb);
                const float4 gv = *(const float4*)(gain + kb);
                const uint2 sv = *(const uint2*)(sg + (ml - rp * 16) * HC128 + c * 128 + i0);
                const uint32_t hw[2] = { hv.x, hv.y }, sw[2] = { sv.x, sv.y };
                const float gg[4] = { gv.x + wadd, gv.y + wadd, gv.z + wadd, gv.w + wadd };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t hb = (e & 1) ? hw[e >> 1] >> 16 : hw[e >> 1] & 0xffffu;
                    const uint32_t sb = (e & 1) ? sw[e >> 1] >> 16 : sw[e >> 1] & 0xffffu;
                    ax[e] += bf16_to_f32((uint16_t)sb) * hcf_n(hb, sm, gg[e]);
                }
            }
            float xf[4];
            uint16_t xb[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                xb[e] = f32_to_bf16(ax[e] * inv_hc);
                xf[e] = bf16_to_f32(xb[e]);
            }
            *(uint2*)(x + (long)m * xrow + gc) =
                make_uint2((uint32_t)xb[0] | ((uint32_t)xb[1] << 16),
                           (uint32_t)xb[2] | ((uint32_t)xb[3] << 16));
            if (!q && !rq) continue;
            if (q) {
                float am = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
                am = r2d_xor_max<32>(am);
                uint32_t qw = 0u;
                if (i8) {
                    const float s8 = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
                    if (lane == 0) qs[(long)m * srow + g] = s8;
                    const float inv = 1.0f / s8;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        qw |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(xf[e] * inv, -127.0f), 127.0f))
                              << (8 * e);
                } else {
                    const float s8 = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
                    if (lane == 0) qs[(long)m * srow + g] = s8;
                    const float inv = 1.0f / s8;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        qw |= r2d_fp8::f32_to_e4m3(fminf(fmaxf(xf[e] * inv, -448.0f), 448.0f)) << (8 * e);
                }
                *(uint32_t*)(q + (long)m * qrow + gc) = qw;
            }
            if (!rq) continue;
            float r[4] = { xf[0], xf[1], xf[2], xf[3] };
            {
                const float a0 = r[0], b0 = r[1], a1 = r[2], b1 = r[3];
                r[0] = a0 + b0; r[1] = a0 - b0; r[2] = a1 + b1; r[3] = a1 - b1;
            }
            {
                const float a0 = r[0], b0 = r[2], a1 = r[1], b1 = r[3];
                r[0] = a0 + b0; r[2] = a0 - b0; r[1] = a1 + b1; r[3] = a1 - b1;
            }
#define HC_HAD32_STEP(M_) do { \
    const float o0 = r2d_xor_lane<M_>(r[0]); r[0] = (lane & (M_)) ? o0 - r[0] : r[0] + o0; \
    const float o1 = r2d_xor_lane<M_>(r[1]); r[1] = (lane & (M_)) ? o1 - r[1] : r[1] + o1; \
    const float o2 = r2d_xor_lane<M_>(r[2]); r[2] = (lane & (M_)) ? o2 - r[2] : r[2] + o2; \
    const float o3 = r2d_xor_lane<M_>(r[3]); r[3] = (lane & (M_)) ? o3 - r[3] : r[3] + o3; \
} while (0)
            HC_HAD32_STEP(1);
            HC_HAD32_STEP(2);
            HC_HAD32_STEP(4);
            HC_HAD32_STEP(8);
            HC_HAD32_STEP(16);
#undef HC_HAD32_STEP
            float ra = fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3])));
            ra = r2d_xor_max<32>(ra);
            /* the plain twin's code: int8 (libr4d's hc_rot_group<true>) or E4M3 */
            const float rsc = ra > 0.0f ? ra * (1.0f / (i8 ? 127.0f : 448.0f)) : 1.0f;
            if (lane == 0) rs[(long)m * rsrow + g] = rsc;
            const float rinv = 1.0f / rsc;
            uint32_t rw = 0u;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                rw |= (i8 ? (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(r[e] * rinv, -127.0f), 127.0f))
                          : r2d_fp8::f32_to_e4m3(fminf(fmaxf(r[e] * rinv, -448.0f), 448.0f)))
                      << (8 * e);
            *(uint32_t*)(rq + (long)m * rqrow + gc) = rw;
        }
    }
}

/* hcf_upmix_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <int RT, int HC, int LR, bool PLANE, int NW = 8, bool DSUM = false, class CH = R2dUnchained,
          int FIXED_ROWS = 0, int PFD_OVR = 0>
__global__ __launch_bounds__(NW * 32)
void hcf_upmix_kernel(
    const uint16_t* __restrict__ D, const float* __restrict__ P, long pslice, int pw, int ns,
    const uint8_t* __restrict__ up,
    long uld, const uint16_t* __restrict__ Up, const uint16_t* __restrict__ h, long hrow, const float* __restrict__ gain,
    float wadd, const float* __restrict__ sc, uint16_t* __restrict__ x, long xrow,
    uint8_t* __restrict__ q, float* __restrict__ qs,
    long qrow, long srow, uint8_t* __restrict__ rq, float* __restrict__ rs, long rqrow,
    long rsrow, int rows, int n, int i8) {
    if (CH::on) r2d_chain_wait();
    hcf_upmix_kernel_body<RT, HC, LR, PLANE, NW, DSUM, FIXED_ROWS, PFD_OVR>(
        D, P, pslice, pw, ns, up, uld, Up, h, hrow, gain, wadd, sc, x, xrow, q, qs, qrow, srow,
        rq, rs, rqrow, rsrow, rows, n, i8);
    if (CH::on) r2d_chain_done();
}

/* Rock D3F: zero-LDS, zero-barrier, low-VGPR 3-kernel split for dec1 upmix (lr == 320, MR <= 8).
 * Replaces the 20-block LDS-staged hcf_upmix_kernel with:
 *   1) hcf_dsum_dec1_kernel:      MR blocks x 128 threads, P[ns, MR, 320] -> Dd[MR, 320] (f16)
 *   2) hcf_up_dec1_kernel:        HN/64 (160) blocks x 256 threads (4 lanes/row, coalesced) -> Nf
 *   3) hcf_mix_quant_dec1_kernel: (n/128, MR) blocks x 32 threads (1 wave/(g,m)) -> x, q/qs, rq/rs */
template <int MR, class CH = R2dUnchained>
__global__ __launch_bounds__(128)
void hcf_dsum_dec1_kernel(
    const float* __restrict__ P, long pslice, int pw, int ns, uint16_t* __restrict__ Dd) {
    if constexpr (CH::on) r2d_chain_wait();
    const int m = blockIdx.x, tid = threadIdx.x;
    if (tid < 80) {
        const int jj = tid * 4;
        const float* pp = P + (long)m * pw + jj;
        float4 t[kHcfDecS];
#pragma unroll
        for (int s = 0; s < kHcfDecS; ++s)
            t[s] = s < ns ? *(const float4*)(pp + (long)s * pslice) : make_float4(0.f, 0.f, 0.f, 0.f);
        float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
        for (int s = 0; s < kHcfDecS; ++s)
            if (s < ns) { v[0] += t[s].x; v[1] += t[s].y; v[2] += t[s].z; v[3] += t[s].w; }
        uint32_t dv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float u = v[e] * 0.25f;
            u = u * hcf_sigmoid(u);
            dv[e] = hcf_pk16(bf16_to_f32(f32_to_bf16(u)), 0.0f) & 0xffffu;
        }
        *(uint2*)(Dd + (long)m * 320 + jj) = make_uint2(dv[0] | (dv[1] << 16), dv[2] | (dv[3] << 16));
    }
    if constexpr (CH::on) r2d_chain_done();
}

template <int CTRL>
__device__ __forceinline__ float hcf_qperm(float v) {
    return __builtin_bit_cast(float,
        __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true));
}

template <int MR, class CH = R2dUnchained>
__global__ __launch_bounds__(128)
void hcf_up_dec1_kernel(
    const uint16_t* __restrict__ Dd, const uint8_t* __restrict__ up, long uld,
    uint16_t* __restrict__ out_sg, int HN) {
    if constexpr (CH::on) r2d_chain_wait();
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int row_in_wave = lane >> 2, sublane = lane & 3;
    const int R = blockIdx.x * 32 + wave * 8 + row_in_wave;
    const uint8_t* wrow = up + (long)R * uld;
    const float my_sc = __builtin_nontemporal_load((const float*)(wrow + 320) + sublane) * 256.0f;
    const float ws0 = hcf_qperm<0x00>(my_sc);
    const float ws1 = hcf_qperm<0x55>(my_sc);
    const float ws2 = hcf_qperm<0xAA>(my_sc);
    const float ws3 = hcf_qperm<0xFF>(my_sc);

    __shared__ __align__(16) uint16_t sDd[MR * 320];
    constexpr int kDdVecs = (MR * 320) / 8;
    for (int idx = tid; idx < kDdVecs; idx += 128)
        ((uint4*)sDd)[idx] = ((const uint4*)Dd)[idx];
    /* Overlap first W_up GDDR6 fetch with sDd LDS staging barrier (MR <= 8 stays <= 40 VGPR). */
    r2d_u32x4 cur_v{};
    if constexpr (MR <= 8)
        cur_v = __builtin_nontemporal_load((const r2d_u32x4*)(wrow + sublane * 16));
    __syncthreads();

    float acc[MR];
#pragma unroll
    for (int m = 0; m < MR; ++m) acc[m] = 0.0f;
    if constexpr (MR <= 8) {
        auto do_t = [&](int t, const float w0, const float w1, const float w2, const float w3) {
            const int u0 = t * 4;
            const int u = u0 + sublane;
            r2d_u32x4 nxt_v{};
            if (t < 4)
                nxt_v = __builtin_nontemporal_load((const r2d_u32x4*)(wrow + (u + 4) * 16));
            const uint4 cv = make_uint4(cur_v[0], cur_v[1], cur_v[2], cur_v[3]);
            uint32_t bd[8];
            hcf_codes16(cv, bd);
            const int k = u * 16;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const uint4 d0 = *(const uint4*)(sDd + (long)m * 320 + k);
                const uint4 d1 = *(const uint4*)(sDd + (long)m * 320 + k + 8);
                const float dt = r2d_hcf::fdot2(
                    d0.x, bd[0],
                    r2d_hcf::fdot2(
                        d0.y, bd[1],
                        r2d_hcf::fdot2(
                            d0.z, bd[2],
                            r2d_hcf::fdot2(
                                d0.w, bd[3],
                                r2d_hcf::fdot2(
                                    d1.x, bd[4],
                                    r2d_hcf::fdot2(
                                        d1.y, bd[5],
                                        r2d_hcf::fdot2(d1.z, bd[6],
                                                       r2d_hcf::fdot2_zero(d1.w, bd[7]))))))));
                const float p0 = dt;
                const float p1 = hcf_qperm<0x55>(dt);
                const float p2 = hcf_qperm<0xAA>(dt);
                const float p3 = hcf_qperm<0xFF>(dt);
                if (sublane == 0) {
                    acc[m] = fmaf(w0, p0, acc[m]);
                    acc[m] = fmaf(w1, p1, acc[m]);
                    acc[m] = fmaf(w2, p2, acc[m]);
                    acc[m] = fmaf(w3, p3, acc[m]);
                }
            }
            cur_v = nxt_v;
        };
        do_t(0, ws0, ws0, ws0, ws0);
        do_t(1, ws0, ws1, ws1, ws1);
        do_t(2, ws1, ws1, ws2, ws2);
        do_t(3, ws2, ws2, ws2, ws3);
        do_t(4, ws3, ws3, ws3, ws3);
    } else {
#pragma unroll 1
        for (int t = 0; t < 5; ++t) {
            const int u0 = t * 4;
            const int u = u0 + sublane;
            const r2d_u32x4 v = __builtin_nontemporal_load((const r2d_u32x4*)(wrow + u * 16));
            const uint4 cv = make_uint4(v[0], v[1], v[2], v[3]);
            const float w0 = (u0 + 0 < 5) ? ws0 : (u0 + 0 < 10) ? ws1 : (u0 + 0 < 15) ? ws2 : ws3;
            const float w1 = (u0 + 1 < 5) ? ws0 : (u0 + 1 < 10) ? ws1 : (u0 + 1 < 15) ? ws2 : ws3;
            const float w2 = (u0 + 2 < 5) ? ws0 : (u0 + 2 < 10) ? ws1 : (u0 + 2 < 15) ? ws2 : ws3;
            const float w3 = (u0 + 3 < 5) ? ws0 : (u0 + 3 < 10) ? ws1 : (u0 + 3 < 15) ? ws2 : ws3;
            uint32_t bd[8];
            hcf_codes16(cv, bd);
            const int k = u * 16;
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const uint4 d0 = *(const uint4*)(sDd + (long)m * 320 + k);
                const uint4 d1 = *(const uint4*)(sDd + (long)m * 320 + k + 8);
                const float dt = r2d_hcf::fdot2(
                    d0.x, bd[0],
                    r2d_hcf::fdot2(
                        d0.y, bd[1],
                        r2d_hcf::fdot2(
                            d0.z, bd[2],
                            r2d_hcf::fdot2(
                                d0.w, bd[3],
                                r2d_hcf::fdot2(
                                    d1.x, bd[4],
                                    r2d_hcf::fdot2(
                                        d1.y, bd[5],
                                        r2d_hcf::fdot2(d1.z, bd[6],
                                                       r2d_hcf::fdot2_zero(d1.w, bd[7]))))))));
                const float p0 = dt;
                const float p1 = hcf_qperm<0x55>(dt);
                const float p2 = hcf_qperm<0xAA>(dt);
                const float p3 = hcf_qperm<0xFF>(dt);
                if (sublane == 0) {
                    acc[m] = fmaf(w0, p0, acc[m]);
                    acc[m] = fmaf(w1, p1, acc[m]);
                    acc[m] = fmaf(w2, p2, acc[m]);
                    acc[m] = fmaf(w3, p3, acc[m]);
                }
            }
        }
    }
    if (sublane == 0) {
#pragma unroll
        for (int m = 0; m < MR; ++m)
            out_sg[(long)m * HN + R] = f32_to_bf16(hcf_sigmoid(acc[m]));
    }
    if constexpr (CH::on) r2d_chain_done();
}

/* S4C-2: zero-recompute mix+quant reading preserved f16 Nf directly (drops all h, gain, sc reads
 * and hcf_n math), 1 wave/block across (n/128, rows) for full CU spread at small M. */
template <class CH = R2dUnchained>
__global__ __launch_bounds__(32)
void hcf_mix_quant_dec1_kernel(
    const uint16_t* __restrict__ sg, const uint16_t* __restrict__ Nf,
    uint16_t* __restrict__ x, long xrow,
    uint8_t* __restrict__ q, float* __restrict__ qs, long qrow, long srow,
    uint8_t* __restrict__ rq, float* __restrict__ rs, long rqrow, long rsrow,
    int n, int HN, int i8) {
    if constexpr (CH::on) r2d_chain_wait();
    const int g = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    const int i0 = lane * 4;
    const long gc = (long)g * 128 + i0;
    float ax[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const long kb = (long)c * n + gc;
        const uint2 nv = *(const uint2*)(Nf + (long)m * HN + kb);
        const uint2 sv = *(const uint2*)(sg + (long)m * HN + kb);
        const uint32_t nw[2] = { nv.x, nv.y }, sw[2] = { sv.x, sv.y };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint16_t nh = (uint16_t)((e & 1) ? (nw[e >> 1] >> 16) : (nw[e >> 1] & 0xffffu));
            const uint16_t sb = (uint16_t)((e & 1) ? (sw[e >> 1] >> 16) : (sw[e >> 1] & 0xffffu));
            ax[e] += bf16_to_f32(sb) * __half2float(__ushort_as_half(nh));
        }
    }
    float xf[4];
    uint16_t xb[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        xb[e] = f32_to_bf16(ax[e] * 0.25f);
        xf[e] = bf16_to_f32(xb[e]);
    }
    *(uint2*)(x + (long)m * xrow + gc) =
        make_uint2((uint32_t)xb[0] | ((uint32_t)xb[1] << 16),
                   (uint32_t)xb[2] | ((uint32_t)xb[3] << 16));
    if (q) {
        float am = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
        am = r2d_xor_max<32>(am);
        uint32_t qw = 0u;
        if (i8) {
            const float s8 = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) qs[(long)m * srow + g] = s8;
            const float inv = 1.0f / s8;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                qw |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(xf[e] * inv, -127.0f), 127.0f))
                      << (8 * e);
        } else {
            const float s8 = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
            if (lane == 0) qs[(long)m * srow + g] = s8;
            const float inv = 1.0f / s8;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                qw |= r2d_fp8::f32_to_e4m3(fminf(fmaxf(xf[e] * inv, -448.0f), 448.0f)) << (8 * e);
        }
        *(uint32_t*)(q + (long)m * qrow + gc) = qw;
    }
    if (rq) {
        float r[4] = { xf[0], xf[1], xf[2], xf[3] };
        {
            const float a0 = r[0], b0 = r[1], a1 = r[2], b1 = r[3];
            r[0] = a0 + b0; r[1] = a0 - b0; r[2] = a1 + b1; r[3] = a1 - b1;
        }
        {
            const float a0 = r[0], b0 = r[2], a1 = r[1], b1 = r[3];
            r[0] = a0 + b0; r[2] = a0 - b0; r[1] = a1 + b1; r[3] = a1 - b1;
        }
#define HC_HAD32_STEP(M_) do { \
    const float o0 = r2d_xor_lane<M_>(r[0]); r[0] = (lane & (M_)) ? o0 - r[0] : r[0] + o0; \
    const float o1 = r2d_xor_lane<M_>(r[1]); r[1] = (lane & (M_)) ? o1 - r[1] : r[1] + o1; \
    const float o2 = r2d_xor_lane<M_>(r[2]); r[2] = (lane & (M_)) ? o2 - r[2] : r[2] + o2; \
    const float o3 = r2d_xor_lane<M_>(r[3]); r[3] = (lane & (M_)) ? o3 - r[3] : r[3] + o3; \
} while (0)
        HC_HAD32_STEP(1);
        HC_HAD32_STEP(2);
        HC_HAD32_STEP(4);
        HC_HAD32_STEP(8);
        HC_HAD32_STEP(16);
#undef HC_HAD32_STEP
        float ra = fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3])));
        ra = r2d_xor_max<32>(ra);
        const float rsc = ra > 0.0f ? ra * (1.0f / (i8 ? 127.0f : 448.0f)) : 1.0f;
        if (lane == 0) rs[(long)m * rsrow + g] = rsc;
        const float rinv = 1.0f / rsc;
        uint32_t rw = 0u;
#pragma unroll
        for (int e = 0; e < 4; ++e)
            rw |= (i8 ? (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(r[e] * rinv, -127.0f), 127.0f))
                      : r2d_fp8::f32_to_e4m3(fminf(fmaxf(r[e] * rinv, -448.0f), 448.0f)))
                  << (8 * e);
        *(uint32_t*)(rq + (long)m * rqrow + gc) = rw;
    }
    if constexpr (CH::on) r2d_chain_done();
}

/* Scratch of the fast path at band M: the scale table, then the partials of whichever form a
 * launch at up to M rows takes (16 slices up to kHcfDecRows rows, hc slices past it). */
long long hcf_pw(long long lr) { return lr + kHcfMaxHc; }
long long hcf_plane_off(long long M, long long hc, long long lr) {
    const long long slices_rows = std::max((long long)kHcfDecS * std::min(M, (long long)kHcfDecRows),
                                           hc * M);
    return (((M * kHcfMaxHc * 4 + 255) & ~255LL) + slices_rows * hcf_pw(lr) * 4 + M * lr * 2 + 255) &
           ~255LL;
}
/* The one-tile decode form's N (sixteen rows of hc*n halves), in the plane's place: a launch takes
 * one form or the other. */
constexpr long long kHcfDec1Rows = 16;
long long hcf_dec1_bytes(long long hc, long long n) { return kHcfDecRows * hc * n * 2; }
/* Prefill full-rate fdot2 / i8 sdot4 scratch layout (kHcfPfSlice = 2048 fits V620's 128 MB Infinity Cache). */
long long hcf_pf_bytes(long long band, long long hc, long long lr, long long n) {
    auto up = [](long long v) { return (v + 255LL) & ~255LL; };
    const long long sr = std::min(band, kHcfPfSlice), HN = hc * n;
    long long off = 0;
    off = up(HN * lr * 2);                 /* Wup [HN, lr] f16 */
    off = up(off + lr * HN * 2);           /* Wdn [lr, HN] f16 */
    off = up(off + sr * HN * 2);           /* Nf  [sr, HN] f16 */
    off = up(off + (long long)kHcfPfS * sr * lr * 4); /* P [kHcfPfS, sr, lr] f32 */
    off = up(off + sr * lr * 2);           /* Dd  [sr, lr] f16 */

    long long off_i8 = 0;
    off_i8 = up(HN * lr);                          /* Wup_q [HN, lr] i8 */
    off_i8 = up(off_i8 + HN * 4);                  /* Wup_s [HN] f32 (per-row) */
    off_i8 = up(off_i8 + lr * HN);                 /* Wdn_q [lr, HN] i8 */
    off_i8 = up(off_i8 + (HN >> 7) * lr * 4);      /* Wdn_s [HN/128, lr] f32 */
    off_i8 = up(off_i8 + sr * HN * 2);             /* Nf    [sr, HN] f16 */
    off_i8 = up(off_i8 + sr * HN);                 /* Nf_q  [sr, HN] i8 */
    off_i8 = up(off_i8 + sr * (HN >> 7) * 4);      /* Nf_s  [sr, HN/128] f32 */
    off_i8 = up(off_i8 + (long long)kHcfPfS * sr * lr * 4); /* P [kHcfPfS, sr, lr] f32 */
    off_i8 = up(off_i8 + sr * lr);                 /* Dd_q  [sr, lr] i8 */
    off_i8 = up(off_i8 + sr * 4);                  /* Dd_s  [sr] f32 (per-row) */
    return std::max(off, off_i8);
}
/* ... and past kHcfDecRows W_up's f16 plane (hc*n x lr halves), or the prefill fdot2 scratch. */
long long hcf_bytes(long long M, long long hc, long long lr, long long n) {
    const long long legacy = hcf_plane_off(M, hc, lr) +
           std::max(M > kHcfDecRows ? 2LL * lr * hc * n : 0LL, hcf_dec1_bytes(hc, n));
    return std::max(legacy, M > kHcfDecRows ? hcf_pf_bytes(M, hc, lr, n) : 0LL);
}
enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS };

struct HcPlan {
    long long rows, n, hc, lr, HN;
    bool f8;
    size_t off_d, off_u, off_wd, bytes;
};

int hc_plan(const RadArgs* a, const RadTensor* down, HcPlan* p) {
    p->rows = r2d_geti_or(a, "M", 0);
    p->n = r2d_geti_or(a, "n", 0);
    p->hc = r2d_geti_or(a, "hc", 0);
    p->lr = r2d_geti_or(a, "lowrank", 0);
    if (p->rows <= 0 || p->n <= 0 || p->hc <= 0 || p->lr <= 0) return RAD_E_SHAPE;
    p->HN = p->hc * p->n;
    /* The builder sizes scratch with no tensors, so the row's `mix` parameter names the format
     * when the operand is absent. */
    const char* mix = r2d_gets(a, "mix");
    const bool known = down && (down->dtype == RAD_F8E4M3 || down->dtype == RAD_BF16);
    p->f8 = known ? down->dtype == RAD_F8E4M3 : (mix && !std::strcmp(mix, "e4m3"));
    const size_t align = 256;
    auto up = [&](size_t v) { return (v + align - 1) & ~(align - 1); };
    size_t off = 0;
    off = up(off + (size_t)p->rows * p->HN * 2);          /* N */
    p->off_d = off; off = up(off + (size_t)p->rows * p->lr * 2);
    p->off_u = off; off = up(off + (size_t)p->rows * p->HN * 2);
    p->off_wd = off;
    if (p->f8) off = up(off + (size_t)2 * p->lr * p->HN * 2);
    p->bytes = off;
    return RAD_OK;
}

}  // namespace

extern "C" int64_t r2d_rad_hc_read_scratch(const RadArgs* a) {
    if (!a) return 0;
    const RadTensor* down = a->n_t > HCR_DOWN ? &a->t[HCR_DOWN] : nullptr;
    HcPlan p;
    if (hc_plan(a, down, &p) != RAD_OK) return 0;
    /* Either path may take a launch, so the larger of the two. */
    return (int64_t)std::max((long long)p.bytes, hcf_bytes(p.rows, p.hc, p.lr, p.n));
}

/* The form pin: every form runs this same path, so the pin changes nothing. */
static int g_hc_prefill_form = 0;
extern "C" void r2d_hc_read_pin_prefill(int form) { g_hc_prefill_form = form; }

/* The E4M3 fast path's launcher: 1 when the call is not its shape or alignment (the general path
 * takes it), else the launches' result. */

static int hcf_launch(const RadArgs* a, RadStream s, const HcPlan& p, float eps, float wadd,
                      const uint16_t* injpp = nullptr, long iprow = 0, void* ar_inst = nullptr,
                      const R2dArGather* g_in = nullptr) {
    const RadTensor* h    = r2d_opt(a, HCR_H);
    const RadTensor* w    = r2d_opt(a, HCR_W);
    const RadTensor* down = r2d_opt(a, HCR_DOWN);
    const RadTensor* up   = r2d_opt(a, HCR_UP);
    const RadTensor* injw = r2d_opt(a, HCR_INJW);
    const RadTensor* x    = r2d_opt(a, HCR_X);
    const RadTensor* inj  = r2d_opt(a, HCR_INJ);
    const RadTensor* q    = r2d_opt(a, HCR_Q);
    const RadTensor* qs   = r2d_opt(a, HCR_S);
    const RadTensor* rq   = r2d_opt(a, HCR_RQ);
    const RadTensor* rs   = r2d_opt(a, HCR_RS);
    const long long n = p.n, hc = p.hc, lr = p.lr, HN = p.HN, band = p.rows;
    /* The instantiated shapes: Qwen3.8-Flash-Next (hc=4, lr=320) and Qwen4-35B-A3B (hc=4, lr=256). */
    if (hc != 4 || (lr != 320 && lr != 256) || n % 128) return 1;
    /* The decode form's K slices: as many as kHcfDecS, each a whole number of staged groups and
     * at most kHcfSubMax of them. */
    const long long nsub = HN / kHcfSub;
    int S = 0;
    for (int c = kHcfDecS; c >= 1 && !S; --c)
        if (nsub % c == 0 && nsub / c <= kHcfSubMax) S = c;
    if (!S) return 1;
    if (down->rank != 2 || down->shape[0] != lr || down->shape[1] != HN || up->rank != 2 ||
        up->shape[0] != HN || up->shape[1] != lr)
        return 1;
    long long rows = 0;
    const long long hrow = r2d_rows_pitch(h, HN, &rows);
    if (hrow < 0 || rows <= 0 || rows > band || hrow % 8) return 1;
    auto al = [](const void* ptr, uintptr_t b) { return ((uintptr_t)ptr & (b - 1)) == 0; };
    if (!al(h->data, 16) || !al(w->data, 16) || !al(down->data, 16) || !al(up->data, 16) ||
        !r2d_contig(w))
        return 1;
    if (injw && (!al(injw->data, 16) || r2d_numel(injw) < hc * HN)) return 1;
    long long xr = 0, xrow = r2d_rows_pitch(x, n, &xr);
    if (xrow < 0 || xr < rows || xrow % 4 || !al(x->data, 8)) return 1;
    long long irow = hc;
    if (inj) {
        long long ir = 0;
        irow = r2d_rows_pitch(inj, hc, &ir);
        if (irow < 0 || ir < rows) return 1;
    }
    long long qrow = 0, srow = 0, rqrow = 0, rsrow = 0;
    if ((q || rq) && r2d_geti_or(a, "group", 128) != 128) return 1;
    if (q) {
        long long r1 = 0, r2 = 0;
        qrow = r2d_rows_pitch(q, n, &r1);
        srow = r2d_rows_pitch(qs, n / 128, &r2);
        if (qrow < 0 || srow < 0 || r1 < rows || r2 < rows || qrow % 4 || !al(q->data, 4)) return 1;
    }
    if (rq) {
        long long r1 = 0, r2 = 0;
        rqrow = r2d_rows_pitch(rq, n, &r1);
        rsrow = r2d_rows_pitch(rs, n / 128, &r2);
        if (rqrow < 0 || rsrow < 0 || r1 < rows || r2 < rows || rqrow % 4 || !al(rq->data, 4))
            return 1;
    }
    const bool dec = rows <= kHcfDecRows;
    const long long need_scr = dec ? hcf_bytes(band, hc, lr, n) : hcf_pf_bytes(band, hc, lr, n);
    if (!a->scratch || a->scratch_bytes < need_scr) return 1;

    hipStream_t st = (hipStream_t)s;
    float* scs = (float*)a->scratch;
    float* P = (float*)((unsigned char*)a->scratch + ((band * kHcfMaxHc * 4 + 255) & ~255LL));
    const int pw = (int)hcf_pw(lr);
    const long dld = r2d_hc8::row_bytes(HN, r2d_hc8::down_group(HN));
    const long uld = r2d_hc8::row_bytes(lr, r2d_hc8::up_group(lr));
    const uint16_t* hp = (const uint16_t*)r2d_p(h);
    const float* wp = (const float*)r2d_p(w);
    const uint8_t* dp = (const uint8_t*)r2d_p(down);
    const uint8_t* upp = (const uint8_t*)r2d_p(up);
    const uint16_t* ip = injw ? (const uint16_t*)r2d_p(injw) : nullptr;
    const long pslice = (long)(dec ? std::min(band, (long long)kHcfDecRows) : band) * pw;
    /* The prefill form's f16 planes sit after D (hcf_bytes). */
    uint16_t* Wup = (uint16_t*)((unsigned char*)a->scratch + hcf_plane_off(band, hc, lr));

    uint16_t* xp = (uint16_t*)r2d_p(x);
    uint16_t* injp = inj ? (uint16_t*)r2d_p(inj) : nullptr;
    uint8_t* qp = q ? (uint8_t*)r2d_p(q) : nullptr;
    float* qsp = q ? (float*)r2d_p(qs) : nullptr;
    uint8_t* rqp = rq ? (uint8_t*)r2d_p(rq) : nullptr;
    float* rsp = rq ? (float*)r2d_p(rs) : nullptr;
    const int i8 = ((q ? q->dtype : (rq ? rq->dtype : 0)) == RAD_I8) ? 1 : 0;
    uint16_t* Dd = (uint16_t*)(P + (long)(dec ? S : hc) * pslice);

    if (!dec) {
        auto up256 = [](size_t v) { return (v + 255) & ~(size_t)255; };
        const long long sr_max = std::min(band, kHcfPfSlice);
        unsigned char* scr = (unsigned char*)a->scratch;
        const long pu = (long)HN * (lr / 16);
        const long pd = (long)lr * (HN / 16);

        if (hcf_pf_i8_on()) {
            int8_t*   pf_Wup_q = nullptr;
            float*    pf_Wup_s = nullptr;
            int8_t*   pf_Wdn_q = nullptr;
            float*    pf_Wdn_s = nullptr;
            uint32_t* done_flag = nullptr;

            HcWCacheInst* cache_inst = nullptr;
            HcWCacheKey cache_key{};
            HcWCacheEntry pending_ent{};
            bool cache_miss = false;
            std::unique_lock<std::mutex> cache_lk;

            if (a->instance && hc_wcache_enabled()) {
                cache_inst = static_cast<HcWCacheInst*>(a->instance);
                cache_key = HcWCacheKey{ upp, dp, (int)HN, (int)lr };
                cache_lk = std::unique_lock<std::mutex>(cache_inst->mu);
                auto it = cache_inst->map.find(cache_key);
                if (it != cache_inst->map.end()) {
                    bool sync_ok = true;
                    if (!it->second.host_synced && it->second.first_stream != (void*)st) {
                        /* Sync under inst->mu so concurrent streams wait until the first
                         * writer finishes, and avoid dereferencing a possibly destroyed
                         * stream handle (or skipping nullptr default stream). */
                        if (hipDeviceSynchronize() == hipSuccess)
                            it->second.host_synced = true;
                        else
                            sync_ok = false;
                    }
                    if (sync_ok) {
                        pf_Wup_q  = it->second.wup_q;
                        pf_Wup_s  = it->second.wup_s;
                        pf_Wdn_q  = it->second.wdn_q;
                        pf_Wdn_s  = it->second.wdn_s;
                        done_flag = it->second.done_flag;
                    }
                    cache_lk.unlock();
                } else {
                    size_t woff = 0;
                    const size_t o_wup_q = woff; woff = up256(woff + (size_t)HN * lr);
                    const size_t o_wup_s = woff; woff = up256(woff + (size_t)HN * 4);
                    const size_t o_wdn_q = woff; woff = up256(woff + (size_t)lr * HN);
                    const size_t o_wdn_s = woff; woff = up256(woff + (size_t)(HN >> 7) * lr * 4);
                    const size_t alloc_bytes = woff + 256;
                    int cur_dev = 0;
                    if (hipGetDevice(&cur_dev) == hipSuccess) {
                        size_t free_b = 0, tot_b = 0;
                        if (hipMemGetInfo(&free_b, &tot_b) == hipSuccess &&
                            free_b >= alloc_bytes + (128ull << 20)) {
                            uint8_t* ptr = nullptr;
                            if (hipMalloc((void**)&ptr, alloc_bytes) == hipSuccess && ptr) {
                                uint32_t* dflag = (uint32_t*)(ptr + woff);
                                /* Init on the null stream + sync so it is ordered before `st`
                                 * without inserting a one-time memset into `st`'s AQL tape. */
                                if (hipMemset(dflag, 0, 8) == hipSuccess &&
                                    hipDeviceSynchronize() == hipSuccess) {
                                    pending_ent.dev          = cur_dev;
                                    pending_ent.base         = ptr;
                                    pending_ent.wup_q        = (int8_t*)(ptr + o_wup_q);
                                    pending_ent.wup_s        = (float*)(ptr + o_wup_s);
                                    pending_ent.wdn_q        = (int8_t*)(ptr + o_wdn_q);
                                    pending_ent.wdn_s        = (float*)(ptr + o_wdn_s);
                                    pending_ent.done_flag    = dflag;
                                    pending_ent.bytes        = alloc_bytes;
                                    pending_ent.first_stream = (void*)st;
                                    pending_ent.host_synced  = false;
                                    pf_Wup_q   = pending_ent.wup_q;
                                    pf_Wup_s   = pending_ent.wup_s;
                                    pf_Wdn_q   = pending_ent.wdn_q;
                                    pf_Wdn_s   = pending_ent.wdn_s;
                                    done_flag  = pending_ent.done_flag;
                                    cache_miss = true;
                                } else {
                                    (void)hipFree(ptr);
                                }
                            }
                        } else {
                            static bool warned = false;
                            if (!__atomic_exchange_n(&warned, true, __ATOMIC_RELAXED))
                                std::fprintf(stderr, "r2d_hc_read: HcWCache starved on dev %d (free=%.1f MiB, need=%.1f MiB)\n",
                                             cur_dev, (double)free_b / (1024*1024),
                                             (double)(alloc_bytes + (128ull << 20)) / (1024*1024));
                        }
                    }
                    if (!cache_miss) cache_lk.unlock();
                }
            }

            size_t off = 0;
            if (!pf_Wup_q) {
                pf_Wup_q = (int8_t*)(scr + off);   off = up256(off + (size_t)HN * lr);
                pf_Wup_s = (float*)(scr + off);    off = up256(off + (size_t)HN * 4);
                pf_Wdn_q = (int8_t*)(scr + off);   off = up256(off + (size_t)lr * HN);
                pf_Wdn_s = (float*)(scr + off);    off = up256(off + (size_t)(HN >> 7) * lr * 4);
            }
            float*    pf_sm    = (float*)(scr + off);    off = up256(off + (size_t)sr_max * 4 * 4);
            int8_t*   pf_Nf_q  = (int8_t*)(scr + off);   off = up256(off + (size_t)sr_max * HN);
            float*    pf_Nf_s  = (float*)(scr + off);    off = up256(off + (size_t)sr_max * (HN >> 7) * 4);
            float*    pf_P     = (float*)(scr + off);    off = up256(off + (size_t)kHcfPfS * sr_max * lr * 4);
            int8_t*   pf_Dd_q  = (int8_t*)(scr + off);   off = up256(off + (size_t)sr_max * lr);
            float*    pf_Dd_s  = (float*)(scr + off);

            const int nup_blk = (int)((HN + 7) / 8);
            const int ndn_blk = (int)((pd + 255) / 256);
            hcf_plane_pair_i8_kernel<<<dim3((unsigned)(nup_blk + ndn_blk)), 256, 0, st>>>(
                upp, uld, pf_Wup_q, pf_Wup_s, (int)r2d_hc8::up_group(lr),
                dp, dld, pf_Wdn_q, pf_Wdn_s, (int)r2d_hc8::down_group(HN),
                (int)HN, (int)lr, pd, nup_blk, done_flag);
            if (cache_miss) {
                if (hipGetLastError() == hipSuccess) {
                    cache_inst->map.emplace(cache_key, pending_ent);
                } else {
                    (void)hipFree(pending_ent.base);
                    cache_lk.unlock();
                    return R2D_NO(RAD_E_DEVICE);
                }
                cache_lk.unlock();
            }

            for (long long r0 = 0; r0 < rows; r0 += kHcfPfSlice) {
                const int sr = (int)std::min(kHcfPfSlice, rows - r0);
                uint16_t* hs = (uint16_t*)hp + r0 * hrow;
                const long pslice_pf = (long)sr * lr;
                if (injpp) {
                    hcf_norm_inj_pf_i8_kernel<true><<<dim3((unsigned)sr), 256, 0, st>>>(
                        hs, hrow, wp, wadd, ip, pf_sm, pf_Nf_q, pf_Nf_s,
                        injp ? injp + r0 * irow : nullptr, irow, (int)n, eps,
                        xp + r0 * xrow, xrow, injpp + r0 * iprow, iprow);
                } else {
                    hcf_norm_inj_pf_i8_kernel<false><<<dim3((unsigned)sr), 256, 0, st>>>(
                        hs, hrow, wp, wadd, ip, pf_sm, pf_Nf_q, pf_Nf_s,
                        injp ? injp + r0 * irow : nullptr, irow, (int)n, eps);
                }
                if ((lr % 64) != 0) return R2D_NO(RAD_E_UNSUPPORTED);
                hcf_down_i8_64_kernel<kHcfPfS><<<dim3((unsigned)(lr / 64), (unsigned)((sr + 63) / 64), (unsigned)kHcfPfS), 128, 0, st>>>(
                    pf_Nf_q, pf_Nf_s, pf_Wdn_q, pf_Wdn_s, pf_P, pslice_pf, sr, (int)HN, (int)lr);
                hcf_dsum_i8_kernel<kHcfPfS><<<dim3((unsigned)((sr + 7) / 8)), 256, 0, st>>>(
                    pf_P, pslice_pf, pf_Dd_q, pf_Dd_s, sr, (int)lr);
                const dim3 ugrid((unsigned)((sr + 63) / 64), (unsigned)(n / 128));
                uint8_t* qp_s = qp ? qp + r0 * qrow : nullptr;
                float* qsp_s = qsp ? qsp + r0 * srow : nullptr;
                uint8_t* rqp_s = rqp ? rqp + r0 * rqrow : nullptr;
                float* rsp_s = rsp ? rsp + r0 * rsrow : nullptr;
#define HCF_UP_I8(LR_, HQ_, HRQ_)                                                                  \
                hcf_upmix_i8_kernel<LR_, HQ_, HRQ_><<<ugrid, 256, 0, st>>>(                        \
                    pf_Dd_q, pf_Dd_s, pf_Wup_q, pf_Wup_s, hs, hrow, wp, wadd, pf_sm,               \
                    xp + r0 * xrow, xrow, qp_s, qsp_s, qrow, srow, rqp_s, rsp_s, rqrow, rsrow,     \
                    sr, (int)n, i8)
#define HCF_UP_I8_LR(LR_)                                                                          \
                do {                                                                               \
                    if (qp_s && rqp_s)      HCF_UP_I8(LR_, true,  true);                           \
                    else if (qp_s)          HCF_UP_I8(LR_, true,  false);                          \
                    else if (rqp_s)         HCF_UP_I8(LR_, false, true);                           \
                    else                    HCF_UP_I8(LR_, false, false);                          \
                } while (0)
                if (lr == 320) HCF_UP_I8_LR(320);
                else           HCF_UP_I8_LR(256);
#undef HCF_UP_I8_LR
#undef HCF_UP_I8
            }
            return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
        }

        /* Full-rate V620 (gfx1030) v_dot2c_f32_f16 prefill pipeline with 2048-row slices
         * inside V620's 128 MB Infinity Cache: decode W_up and W_down once to f16 planes,
         * materialize normalized Nf (f16) + inj in one fused norm pass (with optional hc_write
         * folded directly in), run double-buffered 64x64 fdot2 down GEMM, vectorized dsum, and
         * register-only 32x512 upmix. */
        size_t off = 0;
        uint16_t* pf_Wup = (uint16_t*)(scr + off); off = up256(off + (size_t)HN * lr * 2);
        uint16_t* pf_Wdn = (uint16_t*)(scr + off); off = up256(off + (size_t)lr * HN * 2);
        uint16_t* pf_Nf  = (uint16_t*)(scr + off); off = up256(off + (size_t)sr_max * HN * 2);
        float*    pf_P   = (float*)(scr + off);    off = up256(off + (size_t)kHcfPfS * sr_max * lr * 4);
        uint16_t* pf_Dd  = (uint16_t*)(scr + off);

        hcf_plane_pair_kernel<<<dim3((unsigned)((pu + pd + 255) / 256)), 256, 0, st>>>(
            upp, uld, pf_Wup, (int)HN, (int)lr, (int)r2d_hc8::up_group(lr),
            dp, dld, pf_Wdn, (int)r2d_hc8::down_group(HN), pu, pd);

        for (long long r0 = 0; r0 < rows; r0 += kHcfPfSlice) {
            const int sr = (int)std::min(kHcfPfSlice, rows - r0);
            uint16_t* hs = (uint16_t*)hp + r0 * hrow;
            const long pslice_pf = (long)sr * lr;
            if (injpp) {
                hcf_norm_inj_pf_kernel<true><<<dim3((unsigned)sr), 256, 0, st>>>(
                    hs, hrow, wp, wadd, ip, pf_Nf, injp ? injp + r0 * irow : nullptr,
                    irow, (int)n, eps, xp + r0 * xrow, xrow, injpp + r0 * iprow, iprow);
            } else {
                hcf_norm_inj_pf_kernel<false><<<dim3((unsigned)sr), 256, 0, st>>>(
                    hs, hrow, wp, wadd, ip, pf_Nf, injp ? injp + r0 * irow : nullptr,
                    irow, (int)n, eps);
            }
            hcf_down_f16_kernel<kHcfPfS><<<dim3((unsigned)((lr + 127) / 128), (unsigned)((sr + 127) / 128), (unsigned)kHcfPfS), 256, 0, st>>>(
                pf_Nf, pf_Wdn, pf_P, pslice_pf, sr, (int)n, (int)HN, (int)lr);
            const long nd = (long)sr * (lr / 4);
            hcf_dsum_f16_kernel<kHcfPfS><<<dim3((unsigned)((nd + 255) / 256)), 256, 0, st>>>(
                pf_P, pslice_pf, pf_Dd, sr, (int)lr);
            if (lr == 320) {
                hcf_upmix_f16_kernel<320><<<dim3((unsigned)((sr + 31) / 32), (unsigned)(n / 128)), 256, 0, st>>>(
                    pf_Dd, pf_Wup, pf_Nf, xp + r0 * xrow, xrow,
                    qp ? qp + r0 * qrow : nullptr, qsp ? qsp + r0 * srow : nullptr, qrow, srow,
                    rqp ? rqp + r0 * rqrow : nullptr, rsp ? rsp + r0 * rsrow : nullptr, rqrow, rsrow,
                    sr, (int)n, i8);
            } else {
                hcf_upmix_f16_kernel<256><<<dim3((unsigned)((sr + 31) / 32), (unsigned)(n / 128)), 256, 0, st>>>(
                    pf_Dd, pf_Wup, pf_Nf, xp + r0 * xrow, xrow,
                    qp ? qp + r0 * qrow : nullptr, qsp ? qsp + r0 * srow : nullptr, qrow, srow,
                    rqp ? rqp + r0 * rqrow : nullptr, rsp ? rsp + r0 * rsrow : nullptr, rqrow, rsrow,
                    sr, (int)n, i8);
            }
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
    }

    /* Up to sixteen rows: N once (hcf_normdec_kernel), then the staging-free down product. */
    const int sps = (int)(HN / kHcfSub / S);
    const bool dec1 = rows <= kHcfDec1Rows && (sps == 5 || sps == 4) && n / 8 <= 512 &&
                      (ip != nullptr) == (injp != nullptr);
    const bool dec2 = !dec1 && rows <= kHcfDecRows && (sps == 5 || sps == 4) && n / 8 <= 512 &&
                      (ip != nullptr) == (injp != nullptr);
    uint16_t* Nf = (uint16_t*)Wup;
    /* The decode form's three launches have chained forms (r2d_chain.h), where the row resolved
     * with `chain`. */
    const bool chain = r2d_geti_or(a, "chain", 0) != 0;
    if (ar_inst && !dec1) return R2D_NO(RAD_E_SHAPE);
    if (dec1) {
        R2dArHcWideInfo ari{};
        R2dArWidePeers<int4, 3> peers{};
        long long *gate = nullptr, use_host = 0, slot16 = 0;
        long peer_sc[3] = {0, 0, 0}, peer_fl[3] = {0, 0, 0};
        long my_sc = 0, my_fl = 0, my_sq = 0, gctr = 0;
        if (ar_inst) {
            if (r2d_ar_hc_wide_info(ar_inst, &ari) != RAD_OK) return R2D_NO(RAD_E_INVAL);
            if (!al(x->data, 16) || xrow != n || rows < 1 || rows > 16 || !injpp ||
                (ip != nullptr) != (injp != nullptr))
                return R2D_NO(RAD_E_SHAPE);
            use_host = !ari.host && ari.my_scratch_host != 0 &&
                       (long long)(rows * n * 2) <= ari.host_slot_bytes;
            for (int i = 0; i < 3; ++i) {
                peer_sc[i] = use_host ? ari.peer_scratch_host[i] : ari.peer_scratch[i];
                peer_fl[i] = use_host ? ari.peer_flags_host[i] : ari.peer_flags[i];
                if (!peer_sc[i] || !peer_fl[i]) return R2D_NO(RAD_E_STATE);
                peers.scratch[i] = (int4*)(uintptr_t)peer_sc[i];
                peers.flags[i] = (unsigned int*)(uintptr_t)peer_fl[i];
                peers.rank[i] = (i < ari.rank) ? i : i + 1;
            }
            my_sc = use_host ? ari.my_scratch_host : ari.my_scratch;
            my_fl = use_host ? ari.my_flags_host : ari.my_flags;
            my_sq = use_host ? ari.my_seq_host : ari.my_seq;
            slot16 = use_host ? ari.host_slot16 : ari.slot16;
            if (!my_sc || !my_fl || !my_sq || rows * (n >> 3) > slot16)
                return R2D_NO(RAD_E_STATE);
            long long gv = 0;
            if (!use_host && rad_args_geti(a, "link_gate", &gv))
                gate = (long long*)(uintptr_t)gv;
            gctr = gate ? ari.gate_ctr : 0;
        }
        auto launch_dec1 = [&](auto ch_tag) {
            using CH = decltype(ch_tag);
            if (ar_inst) {
                R2dArCfg cfgv;
                r2d_cfg_ar(a, &cfgv);
                r2d_ar_aql_next_fence(st, chain ? kR2dArFenceAcqSys : kR2dArFenceBothSys);
                {
                    R2dChainScope cs(chain);
                    const int ar_acq = use_host ? 2 : cfgv.acq;
                    if (g_in)
                        hcf_ar_gather_normdec_kernel<CH><<<dim3((unsigned)rows), 1024, 0, st>>>(
                            (int4*)xp, peers, (const int4*)(uintptr_t)my_sc,
                            (unsigned int*)(uintptr_t)my_fl, (unsigned int*)(uintptr_t)my_sq,
                            injpp, iprow, (uint16_t*)hp, hrow, wp, wadd, ip, scs, Nf, injp, irow,
                            (int)n, eps, (int)slot16, ari.rank, cfgv.drain, ar_acq, 1, *g_in,
                            gate, (unsigned int*)(uintptr_t)gctr);
                    else
                        hcf_ar_normdec_kernel<CH><<<dim3((unsigned)rows), 1024, 0, st>>>(
                            (int4*)xp, peers, (const int4*)(uintptr_t)my_sc,
                            (unsigned int*)(uintptr_t)my_fl, (unsigned int*)(uintptr_t)my_sq,
                            injpp, iprow, (uint16_t*)hp, hrow, wp, wadd, ip, scs, Nf, injp, irow,
                            (int)n, eps, (int)slot16, ari.rank, cfgv.drain, ar_acq, 1, gate,
                            (unsigned int*)(uintptr_t)gctr);
                }
            } else if (injpp)
                hcf_normdec_kernel<4, CH, true><<<dim3((unsigned)rows), 4 * 256, 0, st>>>(
                    (uint16_t*)hp, hrow, wp, wadd, ip, scs, Nf, injp, irow, (int)n, eps,
                    xp, xrow, injpp, iprow);
            else
                hcf_normdec_kernel<4, CH, false><<<dim3((unsigned)rows), 4 * 256, 0, st>>>(
                    (uint16_t*)hp, hrow, wp, wadd, ip, scs, Nf, injp, irow, (int)n, eps);
            if (ar_inst) r2d_ar_aql_next_fence(st, kR2dArFenceAgent);
#define HCF_DN1(MR_, SPS_, EX_) \
            hcf_down_dec1_kernel<MR_, SPS_, CH, EX_><<<dim3((unsigned)(lr / 16), (unsigned)S), 256, 0, st>>>( \
                Nf, dp, dld, P, pslice, pw, (int)rows, (int)HN)
#define HCF_DN1_MR(MR_, EX_) do { if (sps == 5) HCF_DN1(MR_, 5, EX_); else HCF_DN1(MR_, 4, EX_); } while (0)
            if (rows == 1)       HCF_DN1_MR(1, true);
            else if (rows == 2)  HCF_DN1_MR(2, true);
            else if (rows == 3)  HCF_DN1_MR(3, true);
            else if (rows == 4)  HCF_DN1_MR(4, true);
            else if (rows == 5)  HCF_DN1_MR(5, true);
            else if (rows == 6)  HCF_DN1_MR(6, true);
            else if (rows == 7)  HCF_DN1_MR(7, true);
            else if (rows == 8)  HCF_DN1_MR(8, true);
            else if (rows == 9)  HCF_DN1_MR(9, true);
            else if (rows == 10) HCF_DN1_MR(10, true);
            else if (rows == 11) HCF_DN1_MR(11, true);
            else if (rows == 12) HCF_DN1_MR(12, true);
            else if (rows == 13) HCF_DN1_MR(13, true);
            else if (rows == 14) HCF_DN1_MR(14, true);
            else if (rows == 15) HCF_DN1_MR(15, true);
            else if (rows == 16) HCF_DN1_MR(16, true);
            else                 HCF_DN1_MR(16, false);
#undef HCF_DN1_MR
#undef HCF_DN1
        };
        if (chain) launch_dec1(r4dchain{});
        else       launch_dec1(R2dUnchained{});
    } else if (dec2) {
        const int bm_dn = rows > 32 ? 64 : 32;
        const dim3 dgrid((unsigned)(lr / 16), (unsigned)S, (unsigned)((rows + bm_dn - 1) / bm_dn));
        auto launch_dec2 = [&](auto ch_tag) {
            using CH = decltype(ch_tag);
            if (injpp)
                hcf_normdec_kernel<4, CH, true><<<dim3((unsigned)rows), 4 * 256, 0, st>>>(
                    (uint16_t*)hp, hrow, wp, wadd, ip, scs, Nf, injp, irow, (int)n, eps,
                    xp, xrow, injpp, iprow);
            else
                hcf_normdec_kernel<4, CH, false><<<dim3((unsigned)rows), 4 * 256, 0, st>>>(
                    (uint16_t*)hp, hrow, wp, wadd, ip, scs, Nf, injp, irow, (int)n, eps);
            if (bm_dn == 64) {
                if (sps == 5)
                    hcf_down_dec_f16_kernel<64, 5, CH><<<dgrid, 256, 0, st>>>(
                        Nf, dp, dld, P, pslice, pw, (int)rows, (int)HN);
                else
                    hcf_down_dec_f16_kernel<64, 4, CH><<<dgrid, 256, 0, st>>>(
                        Nf, dp, dld, P, pslice, pw, (int)rows, (int)HN);
            } else {
                if (sps == 5)
                    hcf_down_dec_f16_kernel<32, 5, CH><<<dgrid, 256, 0, st>>>(
                        Nf, dp, dld, P, pslice, pw, (int)rows, (int)HN);
                else
                    hcf_down_dec_f16_kernel<32, 4, CH><<<dgrid, 256, 0, st>>>(
                        Nf, dp, dld, P, pslice, pw, (int)rows, (int)HN);
            }
        };
        if (chain) launch_dec2(r4dchain{});
        else       launch_dec2(R2dUnchained{});
    } else {
    if (injpp) {
        const long total = rows * hc * n;
        hc_write_inplace_kernel<<<dim3((unsigned)((total + 255) / 256)), 256, 0, st>>>(
            (uint16_t*)hp, hrow, xp, xrow, injpp, iprow, n, (int)hc, rows);
    }
    hcf_stats_kernel<<<dim3((unsigned)hc, (unsigned)rows), 256, 0, st>>>(hp, hrow, scs, (int)n, eps);
    {
        const dim3 grid((unsigned)(lr / 16), (unsigned)S);
#define HCF_DEC(RT) hcf_down_dec_kernel<RT><<<grid, 256, 0, st>>>(hp, hrow, wp, wadd, scs, dp, dld, \
            ip, P, pslice, pw, (int)rows, (int)n, (int)hc, (int)HN, (int)lr)
        switch ((rows + 15) / 16) {
            case 1: HCF_DEC(1); break;
            case 2: HCF_DEC(2); break;
            case 3: HCF_DEC(3); break;
            default: HCF_DEC(4); break;
        }
#undef HCF_DEC
    }
    }
    if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);

    const int RTu = (dec1 || dec2 || rows <= 16) ? 1 : 2, BM = 16 * RTu;
    const size_t stage = (size_t)BM * (lr + 8) * 2 + (size_t)hc * 128 * (lr / 4 + 4);
    const size_t smem = std::max(stage, (size_t)(BM * hc * 128 * 2));
    const dim3 ugrid((unsigned)((rows + BM - 1) / BM), (unsigned)(n / 128));
    if (dec1 || dec2) {
        /* Sixteen waves, two quarters of W_up in flight, d summed from the partials in the
         * kernel: twenty blocks a call, one a WGP, so each block's loads in flight set the pace. */
#define HCF_UP_DEC_EX(RT, LR, CH, FR, PF)                                                          \
        hcf_upmix_kernel<RT, 4, LR, false, 16, true, CH, FR, PF><<<ugrid, 512, smem, st>>>(        \
            nullptr, P, pslice, pw, S, upp, uld, Wup, hp, hrow, wp, wadd, scs, xp, xrow, qp, qsp,  \
            qrow, srow, rqp, rsp, rqrow, rsrow, (int)rows, (int)n, i8)
#define HCF_UP_DEC(RT, LR, CH) HCF_UP_DEC_EX(RT, LR, CH, 0, 0)
        if (dec1) {
            if (lr == 320 && rows <= 16 && (HN % 64) == 0) {
                auto launch_d3f = [&](auto ch_tag) {
                    using CH = decltype(ch_tag);
#define HCF_D3F(MR_) do {                                                                          \
    uint16_t* Sg = Nf + (long)kHcfDec1Rows * HN;                                                   \
    if (ar_inst) r2d_ar_aql_next_fence(st, kR2dArFenceAgent);                                      \
    hcf_dsum_dec1_kernel<MR_, CH><<<dim3((unsigned)rows), 128, 0, st>>>(P, pslice, pw, S, Dd);     \
    if (ar_inst) r2d_ar_aql_next_fence(st, kR2dArFenceAgent);                                      \
    hcf_up_dec1_kernel<MR_, CH><<<dim3((unsigned)(HN / 32)), 128, 0, st>>>(                        \
        Dd, upp, uld, Sg, (int)HN);                                                                \
    if (ar_inst) r2d_ar_aql_next_fence(st, kR2dArFenceAgent);                                      \
    hcf_mix_quant_dec1_kernel<CH><<<dim3((unsigned)(n / 128), (unsigned)rows), 32, 0, st>>>(       \
        Sg, Nf, xp, xrow, qp, qsp, qrow, srow, rqp, rsp, rqrow, rsrow,                             \
        (int)n, (int)HN, i8);                                                                      \
} while (0)
                    switch ((int)rows) {
                        case 1: HCF_D3F(1); break;
                        case 2: HCF_D3F(2); break;
                        case 3: HCF_D3F(3); break;
                        case 4: HCF_D3F(4); break;
                        case 5: HCF_D3F(5); break;
                        case 6: HCF_D3F(6); break;
                        case 7: HCF_D3F(7); break;
                        case 8: HCF_D3F(8); break;
                        case 9: HCF_D3F(9); break;
                        case 10: HCF_D3F(10); break;
                        case 11: HCF_D3F(11); break;
                        case 12: HCF_D3F(12); break;
                        case 13: HCF_D3F(13); break;
                        case 14: HCF_D3F(14); break;
                        case 15: HCF_D3F(15); break;
                        default: HCF_D3F(16); break;
                    }
#undef HCF_D3F
                };
                if (chain) launch_d3f(r4dchain{});
                else       launch_d3f(R2dUnchained{});
            } else if (lr == 320) {
                if (ar_inst) r2d_ar_aql_next_fence(st, kR2dArFenceAgent);
                if (chain) HCF_UP_DEC_EX(1, 320, r4dchain, 16, 1);
                else       HCF_UP_DEC_EX(1, 320, R2dUnchained, 16, 1);
            } else {
                if (ar_inst) r2d_ar_aql_next_fence(st, kR2dArFenceAgent);
                if (chain) HCF_UP_DEC(1, 256, r4dchain);
                else       HCF_UP_DEC(1, 256, R2dUnchained);
            }
        } else {
            if (lr == 320 && rows <= 32) {
                const dim3 ug2((unsigned)((rows + 7) / 8), (unsigned)(n / 128));
                if (chain) hcf_upmix_kernel<1, 4, 320, false, 16, true, r4dchain, 8, 1><<<ug2, 512, smem, st>>>(nullptr, P, pslice, pw, S, upp, uld, Wup, hp, hrow, wp, wadd, scs, xp, xrow, qp, qsp, qrow, srow, rqp, rsp, rqrow, rsrow, (int)rows, (int)n, i8);
                else       hcf_upmix_kernel<1, 4, 320, false, 16, true, R2dUnchained, 8, 1><<<ug2, 512, smem, st>>>(nullptr, P, pslice, pw, S, upp, uld, Wup, hp, hrow, wp, wadd, scs, xp, xrow, qp, qsp, qrow, srow, rqp, rsp, rqrow, rsrow, (int)rows, (int)n, i8);
            } else if (lr == 320) {
                if (chain) HCF_UP_DEC_EX(1, 320, r4dchain, 0, 1);
                else       HCF_UP_DEC_EX(1, 320, R2dUnchained, 0, 1);
            } else {
                if (chain) HCF_UP_DEC_EX(1, 256, r4dchain, 0, 1);
                else       HCF_UP_DEC_EX(1, 256, R2dUnchained, 0, 1);
            }
        }
#undef HCF_UP_DEC
#undef HCF_UP_DEC_EX
        return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
    }
    const long nout = rows * (lr + (injp ? hc : 0));
    hcf_dsum_kernel<<<dim3((unsigned)((nout + 255) / 256)), 256, 0, st>>>(P, pslice, pw, S, Dd, injp,
                                                                         irow, (int)rows, (int)hc,
                                                                         (int)lr);
#define HCF_UP(RT, LR) hcf_upmix_kernel<RT, 4, LR, false><<<ugrid, 256, smem, st>>>(Dd, nullptr, 0, 0, 0, \
        upp, uld, Wup, hp, hrow, wp, wadd, scs, xp, xrow, qp, qsp, qrow, srow, rqp, rsp, rqrow, \
        rsrow, (int)rows, (int)n, i8)
    if (lr == 320) {
        if (RTu == 1) HCF_UP(1, 320); else HCF_UP(2, 320);
    } else {
        if (RTu == 1) HCF_UP(1, 256); else HCF_UP(2, 256);
    }
#undef HCF_UP
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

/* ==== the BF16 fast path ====================================================================
 *
 * Decode (rows <= kHcfDecRows): reuses hcf_normdec_kernel (writing BF16 N), then split-K
 * FP32 FMA down product (hcb_down_dec_kernel), fused dsum + W_up @ d + sigmoid + mix -> x
 * (hcb_up_dec_kernel), and optional quantized/rotated twins (hcb_quant_kernel).
 * Prefill (rows > kHcfDecRows): converts BF16 W_up/W_down to F16 planes once and reuses the
 * full-rate fdot2 prefill pipeline. */

template <int BM>
__device__ __forceinline__ void hcb_down_dec_kernel_body(
    const uint16_t* __restrict__ Nf, const uint16_t* __restrict__ down,
    float* __restrict__ P, long pslice, int pw, int rows, int HN, int sps) {
    const int ct = blockIdx.x, s = blockIdx.y, m0 = blockIdx.z * BM;
    const int nloc = min(BM, rows - m0);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int col0 = ct * 16 + 2 * wave, col1 = col0 + 1;
    const uint16_t* wrow0 = down + (long)col0 * HN;
    const uint16_t* wrow1 = down + (long)col1 * HN;

    float acc0[BM], acc1[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const long k_base = (long)s * sps * kHcfSub;
    for (int i = 0; i + 1 < sps; i += 2) {
        const long k = k_base + (long)i * kHcfSub + lane * 8;
        const r2d_u32x4 w0 = *(const r2d_u32x4*)(wrow0 + k);
        const r2d_u32x4 w1 = *(const r2d_u32x4*)(wrow1 + k);
        const float w0f[8] = {
            bf16w_lo(w0.x), bf16w_hi(w0.x), bf16w_lo(w0.y), bf16w_hi(w0.y),
            bf16w_lo(w0.z), bf16w_hi(w0.z), bf16w_lo(w0.w), bf16w_hi(w0.w)
        };
        const float w1f[8] = {
            bf16w_lo(w1.x), bf16w_hi(w1.x), bf16w_lo(w1.y), bf16w_hi(w1.y),
            bf16w_lo(w1.z), bf16w_hi(w1.z), bf16w_lo(w1.w), bf16w_hi(w1.w)
        };
        for (int m = 0; m < nloc; ++m) {
            const r2d_u32x4 a = *(const r2d_u32x4*)(Nf + (long)(m0 + m) * HN + k);
            const float af[8] = {
                bf16w_lo(a.x), bf16w_hi(a.x), bf16w_lo(a.y), bf16w_hi(a.y),
                bf16w_lo(a.z), bf16w_hi(a.z), bf16w_lo(a.w), bf16w_hi(a.w)
            };
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc0[m] = fmaf(af[e], w0f[e], acc0[m]);
                acc1[m] = fmaf(af[e], w1f[e], acc1[m]);
            }
        }
    }
    if (sps & 1) {
        const long k = k_base + (long)(sps - 1) * kHcfSub + lane * 4;
        const uint2 w0 = *(const uint2*)(wrow0 + k);
        const uint2 w1 = *(const uint2*)(wrow1 + k);
        const float w0f[4] = { bf16w_lo(w0.x), bf16w_hi(w0.x), bf16w_lo(w0.y), bf16w_hi(w0.y) };
        const float w1f[4] = { bf16w_lo(w1.x), bf16w_hi(w1.x), bf16w_lo(w1.y), bf16w_hi(w1.y) };
        for (int m = 0; m < nloc; ++m) {
            const uint2 a = *(const uint2*)(Nf + (long)(m0 + m) * HN + k);
            const float af[4] = { bf16w_lo(a.x), bf16w_hi(a.x), bf16w_lo(a.y), bf16w_hi(a.y) };
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc0[m] = fmaf(af[e], w0f[e], acc0[m]);
                acc1[m] = fmaf(af[e], w1f[e], acc1[m]);
            }
        }
    }
    float* Ps = P + (long)s * pslice;
    for (int m = 0; m < nloc; ++m) {
        const float v0 = r2d_wave_sum(acc0[m]);
        const float v1 = r2d_wave_sum(acc1[m]);
        if (lane == 0) {
            Ps[(long)(m0 + m) * pw + col0] = v0;
            Ps[(long)(m0 + m) * pw + col1] = v1;
        }
    }
}

template <int BM, class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void hcb_down_dec_kernel(
    const uint16_t* __restrict__ Nf, const uint16_t* __restrict__ down,
    float* __restrict__ P, long pslice, int pw, int rows, int HN, int sps) {
    if (CH::on) r2d_chain_wait();
    hcb_down_dec_kernel_body<BM>(Nf, down, P, pslice, pw, rows, HN, sps);
    if (CH::on) r2d_chain_done();
}

template <int BM, int LR>
__device__ __forceinline__ void hcb_up_dec_kernel_body(
    const float* __restrict__ P, long pslice, int pw, int ns,
    const uint16_t* __restrict__ up, const uint16_t* __restrict__ Nf,
    uint16_t* __restrict__ x, long xrow, int rows, int n) {
    static_assert(LR == 256 || LR == 320, "hcb_up_dec_kernel supports LR 256 or 320");
    constexpr int K_GRP = LR / 32;
    __shared__ float sD[BM][K_GRP][32];
    __shared__ __attribute__((aligned(8))) uint16_t sx[BM][16];

    const long ch_base = (long)blockIdx.x * 16;
    const int m0 = blockIdx.y * BM;
    const int nloc = min(BM, rows - m0);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const long HN = 4L * n;

    for (int idx4 = tid; idx4 < nloc * (LR / 4); idx4 += 256) {
        const int ml = idx4 / (LR / 4);
        const int k0 = (idx4 - ml * (LR / 4)) * 4;
        const float* pp = P + (long)(m0 + ml) * pw + k0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int s = 0; s < ns; ++s) {
            const float4 t = *(const float4*)(pp + (long)s * pslice);
            s0 += t.x; s1 += t.y; s2 += t.z; s3 += t.w;
        }
        const float vs[4] = { s0 * 0.25f, s1 * 0.25f, s2 * 0.25f, s3 * 0.25f };
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float sv = vs[e] * hcf_sigmoid(vs[e]);
            const float dv = bf16_to_f32(f32_to_bf16(sv));
            const int k = k0 + e;
            if (k < 256) {
                sD[ml][k & 7][k >> 3] = dv;
            } else {
                const int kt = k - 256;
                sD[ml][8 + (kt & 1)][kt >> 1] = dv;
            }
        }
    }
    lds_barrier();

    for (int t = 0; t < 2; ++t) {
        const long j = ch_base + wave * 2 + t;
        r2d_u32x4 w4[4];
        uint32_t w1[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint16_t* wr = up + ((long)c * n + j) * LR;
            w4[c] = *(const r2d_u32x4*)(wr + lane * 8);
            if constexpr (LR == 320) w1[c] = *(const uint32_t*)(wr + 256 + lane * 2);
        }
        float ax[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) ax[m] = 0.0f;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float wf[8] = {
                bf16w_lo(w4[c].x), bf16w_hi(w4[c].x), bf16w_lo(w4[c].y), bf16w_hi(w4[c].y),
                bf16w_lo(w4[c].z), bf16w_hi(w4[c].z), bf16w_lo(w4[c].w), bf16w_hi(w4[c].w)
            };
            const float wf8 = (LR == 320) ? bf16w_lo(w1[c]) : 0.0f;
            const float wf9 = (LR == 320) ? bf16w_hi(w1[c]) : 0.0f;
            float acc[BM];
            for (int m = 0; m < nloc; ++m) {
                float v = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) v = fmaf(sD[m][e][lane], wf[e], v);
                if constexpr (LR == 320) {
                    v = fmaf(sD[m][8][lane], wf8, v);
                    v = fmaf(sD[m][9][lane], wf9, v);
                }
                acc[m] = v;
            }
            for (int m = 0; m < nloc; ++m) {
                const float u = r2d_wave_sum(acc[m]);
                if (lane == 0) {
                    const float sig = bf16_to_f32(f32_to_bf16(hcf_sigmoid(u)));
                    const float nv = bf16_to_f32(Nf[(long)(m0 + m) * HN + (long)c * n + j]);
                    ax[m] = fmaf(sig, nv, ax[m]);
                }
            }
        }
        if (lane == 0) {
            for (int m = 0; m < nloc; ++m)
                sx[m][wave * 2 + t] = f32_to_bf16(ax[m] * 0.25f);
        }
    }
    lds_barrier();

    for (int idx = tid; idx < nloc * 4; idx += 256) {
        const int ml = idx >> 2, c4 = idx & 3;
        *(uint2*)(x + (long)(m0 + ml) * xrow + ch_base + c4 * 4) = *(const uint2*)(&sx[ml][c4 * 4]);
    }
}

template <int BM, int LR, class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void hcb_up_dec_kernel(
    const float* __restrict__ P, long pslice, int pw, int ns,
    const uint16_t* __restrict__ up, const uint16_t* __restrict__ Nf,
    uint16_t* __restrict__ x, long xrow, int rows, int n) {
    if (CH::on) r2d_chain_wait();
    hcb_up_dec_kernel_body<BM, LR>(P, pslice, pw, ns, up, Nf, x, xrow, rows, n);
    if (CH::on) r2d_chain_done();
}

__device__ __forceinline__ void hcb_quant_kernel_body(
    const uint16_t* __restrict__ x, long xrow,
    uint8_t* __restrict__ q, float* __restrict__ qs, long qrow, long srow,
    uint8_t* __restrict__ rq, float* __restrict__ rs, long rqrow, long rsrow, int i8) {
    const long g = blockIdx.x, m = blockIdx.y;
    const int lane = threadIdx.x;
    const long gc = g * 128 + lane * 4;
    const uint2 xv = *(const uint2*)(x + m * xrow + gc);
    const float xf[4] = { bf16w_lo(xv.x), bf16w_hi(xv.x), bf16w_lo(xv.y), bf16w_hi(xv.y) };

    if (q) {
        float am = fmaxf(fmaxf(fabsf(xf[0]), fabsf(xf[1])), fmaxf(fabsf(xf[2]), fabsf(xf[3])));
        am = r2d_wave_max(am);
        uint32_t qw = 0u;
        if (i8) {
            const float s8 = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
            if (lane == 0) qs[m * srow + g] = s8;
            const float inv = 1.0f / s8;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                qw |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(xf[e] * inv, -127.0f), 127.0f))
                      << (8 * e);
        } else {
            const float s8 = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
            if (lane == 0) qs[m * srow + g] = s8;
            const float inv = 1.0f / s8;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                qw |= r2d_fp8::f32_to_e4m3(fminf(fmaxf(xf[e] * inv, -448.0f), 448.0f)) << (8 * e);
        }
        *(uint32_t*)(q + m * qrow + gc) = qw;
    }
    if (!rq) return;

    float r0 = xf[0], r1 = xf[1], r2 = xf[2], r3 = xf[3];
    {
        const float a0 = r0, b0 = r1, a1 = r2, b1 = r3;
        r0 = a0 + b0; r1 = a0 - b0; r2 = a1 + b1; r3 = a1 - b1;
    }
    {
        const float a0 = r0, b0 = r2, a1 = r1, b1 = r3;
        r0 = a0 + b0; r2 = a0 - b0; r1 = a1 + b1; r3 = a1 - b1;
    }
    float rw4[4] = { r0, r1, r2, r3 };
    auto fwht_step = [&](int mask) {
        if (mask == 1) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float o = r2d_xor_lane<1>(rw4[e]);
                rw4[e] = (lane & 1) ? o - rw4[e] : rw4[e] + o;
            }
        } else if (mask == 2) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float o = r2d_xor_lane<2>(rw4[e]);
                rw4[e] = (lane & 2) ? o - rw4[e] : rw4[e] + o;
            }
        } else if (mask == 4) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float o = r2d_xor_lane<4>(rw4[e]);
                rw4[e] = (lane & 4) ? o - rw4[e] : rw4[e] + o;
            }
        } else if (mask == 8) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float o = r2d_xor_lane<8>(rw4[e]);
                rw4[e] = (lane & 8) ? o - rw4[e] : rw4[e] + o;
            }
        } else {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float o = r2d_xor_lane<16>(rw4[e]);
                rw4[e] = (lane & 16) ? o - rw4[e] : rw4[e] + o;
            }
        }
    };
    fwht_step(1); fwht_step(2); fwht_step(4); fwht_step(8); fwht_step(16);
    float ra = fmaxf(fmaxf(fabsf(rw4[0]), fabsf(rw4[1])), fmaxf(fabsf(rw4[2]), fabsf(rw4[3])));
    ra = r2d_wave_max(ra);
    const float rsc = ra > 0.0f ? ra * (1.0f / (i8 ? 127.0f : 448.0f)) : 1.0f;
    if (lane == 0) rs[m * rsrow + g] = rsc;
    const float rinv = 1.0f / rsc;
    uint32_t rw = 0u;
#pragma unroll
    for (int e = 0; e < 4; ++e)
        rw |= (i8 ? (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(rw4[e] * rinv, -127.0f), 127.0f))
                  : r2d_fp8::f32_to_e4m3(fminf(fmaxf(rw4[e] * rinv, -448.0f), 448.0f)))
              << (8 * e);
    *(uint32_t*)(rq + m * rqrow + gc) = rw;
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(32)
void hcb_quant_kernel(
    const uint16_t* __restrict__ x, long xrow,
    uint8_t* __restrict__ q, float* __restrict__ qs, long qrow, long srow,
    uint8_t* __restrict__ rq, float* __restrict__ rs, long rqrow, long rsrow, int i8) {
    if (CH::on) r2d_chain_wait();
    hcb_quant_kernel_body(x, xrow, q, qs, qrow, srow, rq, rs, rqrow, rsrow, i8);
    if (CH::on) r2d_chain_done();
}

__global__ __launch_bounds__(256)
void hcb_plane_pair_f16_kernel(
    const uint16_t* __restrict__ upp, uint16_t* __restrict__ pf_Wup, long n8_up,
    const uint16_t* __restrict__ dnp, uint16_t* __restrict__ pf_Wdn, long n8_dn) {
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= n8_up + n8_dn) return;
    const bool is_up = idx < n8_up;
    const long off8 = is_up ? idx : (idx - n8_up);
    const uint16_t* src = is_up ? upp : dnp;
    uint16_t* dst = is_up ? pf_Wup : pf_Wdn;
    const r2d_u32x4 v = *(const r2d_u32x4*)(src + off8 * 8);
    const r2d_u32x4 out = {
        hcf_pk16(bf16w_lo(v.x), bf16w_hi(v.x)),
        hcf_pk16(bf16w_lo(v.y), bf16w_hi(v.y)),
        hcf_pk16(bf16w_lo(v.z), bf16w_hi(v.z)),
        hcf_pk16(bf16w_lo(v.w), bf16w_hi(v.w))
    };
    *(r2d_u32x4*)(dst + off8 * 8) = out;
}

static int hcb_launch(const RadArgs* a, RadStream s, const HcPlan& p, float eps, float wadd,
                      const uint16_t* injpp = nullptr, long iprow = 0) {
    const RadTensor* h    = r2d_opt(a, HCR_H);
    const RadTensor* w    = r2d_opt(a, HCR_W);
    const RadTensor* down = r2d_opt(a, HCR_DOWN);
    const RadTensor* up   = r2d_opt(a, HCR_UP);
    const RadTensor* injw = r2d_opt(a, HCR_INJW);
    const RadTensor* x    = r2d_opt(a, HCR_X);
    const RadTensor* inj  = r2d_opt(a, HCR_INJ);
    const RadTensor* q    = r2d_opt(a, HCR_Q);
    const RadTensor* qs   = r2d_opt(a, HCR_S);
    const RadTensor* rq   = r2d_opt(a, HCR_RQ);
    const RadTensor* rs   = r2d_opt(a, HCR_RS);
    const long long n = p.n, hc = p.hc, lr = p.lr, HN = p.HN, band = p.rows;
    if (hc != 4 || (lr != 320 && lr != 256) || n % 128) return 1;
    const long long nsub = HN / kHcfSub;
    int S = 0;
    for (int c = kHcfDecS; c >= 1 && !S; --c)
        if (nsub % c == 0 && nsub / c <= kHcfSubMax) S = c;
    if (!S) return 1;
    if (down->rank != 2 || down->shape[0] != lr || down->shape[1] != HN || !r2d_contig(down) ||
        up->rank != 2 || up->shape[0] != HN || up->shape[1] != lr || !r2d_contig(up))
        return 1;
    long long rows = 0;
    const long long hrow = r2d_rows_pitch(h, HN, &rows);
    if (hrow < 0 || rows <= 0 || rows > band || hrow % 8) return 1;
    auto al = [](const void* ptr, uintptr_t b) { return ((uintptr_t)ptr & (b - 1)) == 0; };
    if (!al(h->data, 16) || !al(w->data, 16) || !al(down->data, 16) || !al(up->data, 16) ||
        !r2d_contig(w))
        return 1;
    if (injw && (!al(injw->data, 16) || r2d_numel(injw) < hc * HN)) return 1;
    long long xr = 0, xrow = r2d_rows_pitch(x, n, &xr);
    if (xrow < 0 || xr < rows || xrow % 4 || !al(x->data, 8)) return 1;
    long long irow = hc;
    if (inj) {
        long long ir = 0;
        irow = r2d_rows_pitch(inj, hc, &ir);
        if (irow < 0 || ir < rows) return 1;
    }
    long long qrow = 0, srow = 0, rqrow = 0, rsrow = 0;
    if ((q || rq) && r2d_geti_or(a, "group", 128) != 128) return 1;
    if (q) {
        long long r1 = 0, r2 = 0;
        qrow = r2d_rows_pitch(q, n, &r1);
        srow = r2d_rows_pitch(qs, n / 128, &r2);
        if (qrow < 0 || srow < 0 || r1 < rows || r2 < rows || qrow % 4 || !al(q->data, 4)) return 1;
    }
    if (rq) {
        long long r1 = 0, r2 = 0;
        rqrow = r2d_rows_pitch(rq, n, &r1);
        rsrow = r2d_rows_pitch(rs, n / 128, &r2);
        if (rqrow < 0 || rsrow < 0 || r1 < rows || r2 < rows || rqrow % 4 || !al(rq->data, 4))
            return 1;
    }
    const bool dec = rows <= kHcfDecRows;
    if (dec && n / 8 > 512) return 1;
    const long long need_scr = dec ? hcf_bytes(band, hc, lr, n) : hcf_pf_bytes(band, hc, lr, n);
    if (!a->scratch || a->scratch_bytes < need_scr) return 1;

    hipStream_t st = (hipStream_t)s;
    const uint16_t* hp = (const uint16_t*)r2d_p(h);
    const float* wp = (const float*)r2d_p(w);
    const uint16_t* dp = (const uint16_t*)r2d_p(down);
    const uint16_t* upp = (const uint16_t*)r2d_p(up);
    const uint16_t* ip = injw ? (const uint16_t*)r2d_p(injw) : nullptr;
    uint16_t* xp = (uint16_t*)r2d_p(x);
    uint16_t* injp = inj ? (uint16_t*)r2d_p(inj) : nullptr;
    uint8_t* qp = q ? (uint8_t*)r2d_p(q) : nullptr;
    float* qsp = q ? (float*)r2d_p(qs) : nullptr;
    uint8_t* rqp = rq ? (uint8_t*)r2d_p(rq) : nullptr;
    float* rsp = rq ? (float*)r2d_p(rs) : nullptr;
    const int i8 = ((q ? q->dtype : (rq ? rq->dtype : 0)) == RAD_I8) ? 1 : 0;

    if (!dec) {
        auto up256 = [](size_t v) { return (v + 255) & ~(size_t)255; };
        const long long sr_max = std::min(band, kHcfPfSlice);
        unsigned char* scr = (unsigned char*)a->scratch;
        size_t off = 0;
        uint16_t* pf_Wup = (uint16_t*)(scr + off); off = up256(off + (size_t)HN * lr * 2);
        uint16_t* pf_Wdn = (uint16_t*)(scr + off); off = up256(off + (size_t)lr * HN * 2);
        uint16_t* pf_Nf  = (uint16_t*)(scr + off); off = up256(off + (size_t)sr_max * HN * 2);
        float*    pf_P   = (float*)(scr + off);    off = up256(off + (size_t)kHcfPfS * sr_max * lr * 4);
        uint16_t* pf_Dd  = (uint16_t*)(scr + off);

        const long n8_up = (long)HN * (lr / 8);
        const long n8_dn = (long)lr * (HN / 8);
        hcb_plane_pair_f16_kernel<<<dim3((unsigned)((n8_up + n8_dn + 255) / 256)), 256, 0, st>>>(
            upp, pf_Wup, n8_up, dp, pf_Wdn, n8_dn);

        for (long long r0 = 0; r0 < rows; r0 += kHcfPfSlice) {
            const int sr = (int)std::min(kHcfPfSlice, rows - r0);
            uint16_t* hs = (uint16_t*)hp + r0 * hrow;
            const long pslice_pf = (long)sr * lr;
            if (injpp) {
                hcf_norm_inj_pf_kernel<true><<<dim3((unsigned)sr), 256, 0, st>>>(
                    hs, hrow, wp, wadd, ip, pf_Nf, injp ? injp + r0 * irow : nullptr,
                    irow, (int)n, eps, xp + r0 * xrow, xrow, injpp + r0 * iprow, iprow);
            } else {
                hcf_norm_inj_pf_kernel<false><<<dim3((unsigned)sr), 256, 0, st>>>(
                    hs, hrow, wp, wadd, ip, pf_Nf, injp ? injp + r0 * irow : nullptr,
                    irow, (int)n, eps);
            }
            hcf_down_f16_kernel<kHcfPfS><<<dim3((unsigned)((lr + 127) / 128), (unsigned)((sr + 127) / 128), (unsigned)kHcfPfS), 256, 0, st>>>(
                pf_Nf, pf_Wdn, pf_P, pslice_pf, sr, (int)n, (int)HN, (int)lr);
            const long nd = (long)sr * (lr / 4);
            hcf_dsum_f16_kernel<kHcfPfS><<<dim3((unsigned)((nd + 255) / 256)), 256, 0, st>>>(
                pf_P, pslice_pf, pf_Dd, sr, (int)lr);
            if (lr == 320) {
                hcf_upmix_f16_kernel<320><<<dim3((unsigned)((sr + 31) / 32), (unsigned)(n / 128)), 256, 0, st>>>(
                    pf_Dd, pf_Wup, pf_Nf, xp + r0 * xrow, xrow,
                    qp ? qp + r0 * qrow : nullptr, qsp ? qsp + r0 * srow : nullptr, qrow, srow,
                    rqp ? rqp + r0 * rqrow : nullptr, rsp ? rsp + r0 * rsrow : nullptr, rqrow, rsrow,
                    sr, (int)n, i8);
            } else {
                hcf_upmix_f16_kernel<256><<<dim3((unsigned)((sr + 31) / 32), (unsigned)(n / 128)), 256, 0, st>>>(
                    pf_Dd, pf_Wup, pf_Nf, xp + r0 * xrow, xrow,
                    qp ? qp + r0 * qrow : nullptr, qsp ? qsp + r0 * srow : nullptr, qrow, srow,
                    rqp ? rqp + r0 * rqrow : nullptr, rsp ? rsp + r0 * rsrow : nullptr, rqrow, rsrow,
                    sr, (int)n, i8);
            }
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
    }

    float* scs = (float*)a->scratch;
    float* P = (float*)((unsigned char*)a->scratch + ((band * kHcfMaxHc * 4 + 255) & ~255LL));
    const int pw = (int)hcf_pw(lr);
    const long pslice = (long)std::min(band, (long long)kHcfDecRows) * pw;
    uint16_t* Nf = (uint16_t*)((unsigned char*)a->scratch + hcf_plane_off(band, hc, lr));
    const bool chain = r2d_geti_or(a, "chain", 0) != 0;
    const int sps = (int)(HN / kHcfSub / S);

    auto launch_dec = [&](auto ch_tag) {
        using CH = decltype(ch_tag);
        if (injpp)
            hcf_normdec_kernel<4, CH, true, true><<<dim3((unsigned)rows), 4 * 256, 0, st>>>(
                (uint16_t*)hp, hrow, wp, wadd, ip, scs, Nf, injp, irow, (int)n, eps,
                xp, xrow, injpp, iprow);
        else
            hcf_normdec_kernel<4, CH, false, true><<<dim3((unsigned)rows), 4 * 256, 0, st>>>(
                (uint16_t*)hp, hrow, wp, wadd, ip, scs, Nf, injp, irow, (int)n, eps);

        if (rows <= 8) {
            constexpr int BM = 8;
            hcb_down_dec_kernel<BM, CH><<<dim3((unsigned)(lr / 16), (unsigned)S, (unsigned)((rows + BM - 1) / BM)), 256, 0, st>>>(
                Nf, dp, P, pslice, pw, (int)rows, (int)HN, sps);
            if (lr == 320)
                hcb_up_dec_kernel<BM, 320, CH><<<dim3((unsigned)(n / 16), (unsigned)((rows + BM - 1) / BM)), 256, 0, st>>>(
                    P, pslice, pw, S, upp, Nf, xp, xrow, (int)rows, (int)n);
            else
                hcb_up_dec_kernel<BM, 256, CH><<<dim3((unsigned)(n / 16), (unsigned)((rows + BM - 1) / BM)), 256, 0, st>>>(
                    P, pslice, pw, S, upp, Nf, xp, xrow, (int)rows, (int)n);
        } else {
            constexpr int BM = 16;
            hcb_down_dec_kernel<BM, CH><<<dim3((unsigned)(lr / 16), (unsigned)S, (unsigned)((rows + BM - 1) / BM)), 256, 0, st>>>(
                Nf, dp, P, pslice, pw, (int)rows, (int)HN, sps);
            if (lr == 320)
                hcb_up_dec_kernel<BM, 320, CH><<<dim3((unsigned)(n / 16), (unsigned)((rows + BM - 1) / BM)), 256, 0, st>>>(
                    P, pslice, pw, S, upp, Nf, xp, xrow, (int)rows, (int)n);
            else
                hcb_up_dec_kernel<BM, 256, CH><<<dim3((unsigned)(n / 16), (unsigned)((rows + BM - 1) / BM)), 256, 0, st>>>(
                    P, pslice, pw, S, upp, Nf, xp, xrow, (int)rows, (int)n);
        }

        if (qp || rqp)
            hcb_quant_kernel<CH><<<dim3((unsigned)(n / 128), (unsigned)rows), 32, 0, st>>>(
                xp, xrow, qp, qsp, qrow, srow, rqp, rsp, rqrow, rsrow, i8);
    };

    if (chain) launch_dec(r4dchain{});
    else       launch_dec(R2dUnchained{});
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

static int hc_read_impl(const RadArgs* a, RadStream s, const RadTensor* injp_t,
                        void* ar_inst = nullptr, const R2dArGather* g_in = nullptr) {
    (void)g_hc_prefill_form;
    const RadTensor* h    = r2d_opt(a, HCR_H);
    const RadTensor* w    = r2d_opt(a, HCR_W);
    const RadTensor* down = r2d_opt(a, HCR_DOWN);
    const RadTensor* up   = r2d_opt(a, HCR_UP);
    const RadTensor* injw = r2d_opt(a, HCR_INJW);
    const RadTensor* x    = r2d_opt(a, HCR_X);
    const RadTensor* inj  = r2d_opt(a, HCR_INJ);
    const RadTensor* q    = r2d_opt(a, HCR_Q);
    const RadTensor* qs   = r2d_opt(a, HCR_S);
    const RadTensor* rq   = r2d_opt(a, HCR_RQ);
    const RadTensor* rs   = r2d_opt(a, HCR_RS);
    if (!h || !w || !down || !up || !x) return R2D_NO(RAD_E_INVAL);
    if (h->dtype != RAD_BF16 || w->dtype != RAD_F32 || x->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    const bool f8 = down->dtype == RAD_F8E4M3;
    if (f8) { if (up->dtype != RAD_F8E4M3) return R2D_NO(RAD_E_DTYPE); }
    else if (down->dtype != RAD_BF16 || up->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if ((injw != nullptr) != (inj != nullptr)) return R2D_NO(RAD_E_INVAL);
    if (injw && (injw->dtype != RAD_BF16 || inj->dtype != RAD_BF16)) return R2D_NO(RAD_E_DTYPE);
    if ((q != nullptr) != (qs != nullptr)) return R2D_NO(RAD_E_INVAL);
    if (q && q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    if (q && qs->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if ((rq != nullptr) != (rs != nullptr)) return R2D_NO(RAD_E_INVAL);
    if (rq && rq->dtype != RAD_F8E4M3 && rq->dtype != RAD_I8) return R2D_NO(RAD_E_DTYPE);
    /* When both plain and rotated twins are present, they share the same code dtype. */
    if (rq && ((q && rq->dtype != q->dtype) || rs->dtype != RAD_F32)) return R2D_NO(RAD_E_DTYPE);

    HcPlan p;
    int rc = hc_plan(a, down, &p);
    if (rc != RAD_OK) return R2D_NO(rc);
    const long long n = p.n, hc = p.hc, lr = p.lr, HN = p.HN;
    if (hc < 1 || hc > 8) return R2D_NO(RAD_E_SHAPE);
    if (n % 128) return R2D_NO(RAD_E_SHAPE);
    /* The rows are h's; `M` is the band the scratch was sized for (as libr4d's hc_common reads
     * them). A step at fewer rows than its band is the engine's normal case. */
    long long rows = 0;
    const long long hrow = r2d_rows_pitch(h, HN, &rows);
    if (hrow < 0 || rows <= 0) return R2D_NO(RAD_E_STRIDE);
    if (rows > p.rows || r2d_numel(w) < HN) return R2D_NO(RAD_E_SHAPE);

    const float eps  = (float)r2d_getf(a, "eps", 1e-6);
    const float wadd = (float)r2d_getf(a, "wadd", 0.0);
    const char* dt = r2d_gets(a, "dtype");
    if (dt && *dt && std::strcmp(dt, "bf16")) return R2D_NO(RAD_E_DTYPE);

    const uint16_t* injpp = nullptr;
    long iprow = hc;
    if (injp_t) {
        if (injp_t->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
        long long ipr = 0;
        iprow = r2d_rows_pitch(injp_t, hc, &ipr);
        if (iprow < 0 || ipr < rows) return R2D_NO(RAD_E_STRIDE);
        injpp = (const uint16_t*)r2d_p(injp_t);
    }

    if (ar_inst) {
        if (!f8 || rows < 1 || rows > 16 || hc != 4 || !injp_t ||
            (injw != nullptr) != (inj != nullptr))
            return R2D_NO(RAD_E_SHAPE);
        long long xr = 0;
        const long long xrow = r2d_rows_pitch(x, n, &xr);
        if (xrow != n || xr < rows || ((uintptr_t)r2d_p(x) & 15)) return R2D_NO(RAD_E_STRIDE);
    }
    if (f8) {
        const int frc = hcf_launch(a, s, p, eps, wadd, injpp, iprow, ar_inst, g_in);
        if (ar_inst && frc == 1) return R2D_NO(RAD_E_SHAPE);
        if (frc != 1) return frc;
    } else {
        if (ar_inst) return R2D_NO(RAD_E_SHAPE);
        const int brc = hcb_launch(a, s, p, eps, wadd, injpp, iprow);
        if (brc != 1) return brc;
    }
    /* The general path below reads h as contiguous rows, in its own scratch layout. */
    if (hrow != HN) return R2D_NO(RAD_E_STRIDE);
    if (!a->scratch || (size_t)a->scratch_bytes < p.bytes) return R2D_NO(RAD_E_SCRATCH);

    hipStream_t st = (hipStream_t)s;
    if (injpp) {
        long long xr = 0;
        const long long xrow = r2d_rows_pitch(x, n, &xr);
        if (xrow < 0 || xr < rows) return R2D_NO(RAD_E_STRIDE);
        const long total = rows * hc * n;
        hc_write_inplace_kernel<<<dim3((unsigned)((total + 255) / 256)), 256, 0, st>>>(
            (uint16_t*)r2d_p(h), hrow, (const uint16_t*)r2d_p(x), xrow, injpp, iprow, n, (int)hc, rows);
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
    }
    unsigned char* scr = (unsigned char*)a->scratch;
    uint16_t* Nbuf = (uint16_t*)(scr);
    uint16_t* dbuf = (uint16_t*)(scr + p.off_d);
    uint16_t* ubuf = (uint16_t*)(scr + p.off_u);
    const uint16_t* Wd = (const uint16_t*)r2d_p(down);
    const uint16_t* Wu = (const uint16_t*)r2d_p(up);
    if (f8) {
        uint16_t* Wdb = (uint16_t*)(scr + p.off_wd);
        uint16_t* Wub = Wdb + (size_t)lr * HN;
        const long dld = r2d_hc8::row_bytes(HN, r2d_hc8::down_group(HN));
        const long uld = r2d_hc8::row_bytes(lr, r2d_hc8::up_group(lr));
        auto dec = [&](const uint8_t* srcp, uint16_t* dstp, long rws, long K, long G, long ld) {
            const long chunks = rws * (K / 16);
            hc_decode_f8_kernel<<<dim3((unsigned)((chunks + 255) / 256)), 256, 0, st>>>(
                srcp, dstp, rws, K, G, ld);
        };
        dec((const uint8_t*)r2d_p(down), Wdb, lr, HN, r2d_hc8::down_group(HN), dld);
        dec((const uint8_t*)r2d_p(up), Wub, HN, lr, r2d_hc8::up_group(lr), uld);
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
        Wd = Wdb;
        Wu = Wub;
    }

    hc_norm_kernel<<<dim3((unsigned)hc, (unsigned)rows), 256, 0, st>>>(
        (const uint16_t*)r2d_p(h), (const float*)r2d_p(w), Nbuf, n, HN, eps, wadd);
    if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);

    const float inv_hc = 1.0f / (float)hc;
    if (hc_gemm_launch(Nbuf, Wd, (__hip_bfloat16*)dbuf, (int)rows, (int)HN, (int)lr,
                       (int)HN, (int)HN, (int)lr, 1, inv_hc, st) != 0)
        return R2D_NO(RAD_E_DEVICE);
    if (hc_gemm_launch(dbuf, Wu, (__hip_bfloat16*)ubuf, (int)rows, (int)lr, (int)HN,
                       (int)lr, (int)lr, (int)HN, 0, inv_hc, st) != 0)
        return R2D_NO(RAD_E_DEVICE);

    if (injw) {
        long long irows_ = 0;
        const long long irow = r2d_rows_pitch(inj, hc, &irows_);
        if (irow < 0) return R2D_NO(RAD_E_STRIDE);
        hc_inj_kernel<<<dim3((unsigned)hc, (unsigned)rows), 128, 0, st>>>(
            Nbuf, (const uint16_t*)r2d_p(injw), (uint16_t*)r2d_p(inj), HN, (int)hc, irow);
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
    }

    long long xrows_ = 0, qrows_ = 0, srows_ = 0;
    const long long xrow = r2d_rows_pitch(x, n, &xrows_);
    if (xrow < 0 || xrows_ < rows) return R2D_NO(RAD_E_STRIDE);
    const long long qrow = q  ? r2d_rows_pitch(q, n, &qrows_)
                         : rq ? r2d_rows_pitch(rq, n, &qrows_) : n;
    const long long srow = q  ? r2d_rows_pitch(qs, n / 128, &srows_)
                         : rq ? r2d_rows_pitch(rs, n / 128, &srows_) : n / 128;
    if ((q || rq) && (qrow < 0 || srow < 0 || qrows_ < rows || srows_ < rows))
        return R2D_NO(RAD_E_STRIDE);
    if (q && rq) {
        long long rq_r = 0, rs_r = 0;
        if (r2d_rows_pitch(rq, n, &rq_r) != qrow || r2d_rows_pitch(rs, n / 128, &rs_r) != srow ||
            rq_r < rows || rs_r < rows)
            return R2D_NO(RAD_E_STRIDE);
    }
    const int i8 = ((q ? q->dtype : (rq ? rq->dtype : 0)) == RAD_I8) ? 1 : 0;
    hc_mix_kernel<<<dim3((unsigned)(n / 128), (unsigned)rows), 128, 0, st>>>(
        Nbuf, ubuf, (uint16_t*)r2d_p(x),
        q ? (uint8_t*)r2d_p(q) : nullptr, q ? (float*)r2d_p(qs) : nullptr,
        rq ? (uint8_t*)r2d_p(rq) : nullptr, rs ? (float*)r2d_p(rs) : nullptr,
        n, HN, (int)hc, xrow, qrow, srow, i8);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r2d_rad_hc_read_init(const RadParam*, int, int rank, int, void** out_inst) {
    if (!out_inst) return RAD_E_INVAL;
    auto* inst = new (std::nothrow) HcWCacheInst();
    if (!inst) return RAD_E_NOMEM;
    inst->rank = rank;
    *out_inst = inst;
    return RAD_OK;
}

extern "C" void r2d_rad_hc_read_fini(void* ptr) {
    if (!ptr) return;
    auto* inst = static_cast<HcWCacheInst*>(ptr);
    int prev_dev = 0;
    const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
    int cur_dev = have_prev ? prev_dev : -1;
    for (auto& kv : inst->map) {
        if (kv.second.base) {
            if (kv.second.dev != cur_dev) {
                if (hipSetDevice(kv.second.dev) != hipSuccess) continue;
                cur_dev = kv.second.dev;
            }
            (void)hipFree(kv.second.base);
        }
    }
    if (have_prev && cur_dev != prev_dev) (void)hipSetDevice(prev_dev);
    delete inst;
}

extern "C" int r2d_rad_hc_read(const RadArgs* a, RadStream s) { return hc_read_impl(a, s, nullptr); }

enum { HCR_INJP = HCR_RS + 1 };
extern "C" int r2d_rad_hc_write_read(const RadArgs* a, RadStream s) {
    const RadTensor* injp = r2d_opt(a, HCR_INJP);
    if (!injp) return R2D_NO(RAD_E_INVAL);
    return hc_read_impl(a, s, injp);
}

extern "C" int r2d_rad_hc_wread_ar(const RadArgs* a, RadStream s) {
    const RadTensor* injp = r2d_opt(a, HCR_INJP);
    if (!injp || !a->instance) return R2D_NO(RAD_E_INVAL);
    void* ar = static_cast<HcWCacheInst*>(a->instance)->ar_inst;
    if (!ar) return R2D_NO(RAD_E_STATE);
    R2dArHcWideInfo ari{};
    const int rc = r2d_ar_hc_wide_info(ar, &ari);
    if (rc != RAD_OK) return R2D_NO(RAD_E_STATE);
    if (a->n_t <= 0) return R2D_NO(RAD_E_SHAPE);
    const long long n = r2d_geti_or(a, "n", 0);
    const long long hc = r2d_geti_or(a, "hc", 0);
    long long rows = 0;
    if (n <= 0 || hc <= 0 || r2d_rows_pitch(&a->t[0], hc * n, &rows) < 0)
        return R2D_NO(RAD_E_SHAPE);
    const bool use_host = !ari.host && ari.my_scratch_host != 0 &&
                          (long long)(rows * n * 2) <= ari.host_slot_bytes;
    long long gv = 0;
    const bool has_gate = !use_host && rad_args_geti(a, "link_gate", &gv) && gv;
    const int drc = hc_read_impl(a, s, injp, ar);
    return drc == RAD_OK && has_gate ? RAD_LINK_ENDED : drc;
}

extern "C" int r2d_rad_hc_gwread_ar(const RadArgs* a, RadStream s) {
    const RadTensor* injp = r2d_opt(a, HCR_INJP);
    const RadTensor* ye   = r2d_opt(a, HCR_INJP + 1);
    const RadTensor* ew   = r2d_opt(a, HCR_INJP + 2);
    const RadTensor* srt  = r2d_opt(a, HCR_INJP + 3);
    const RadTensor* sh   = r2d_opt(a, HCR_INJP + 4);
    const RadTensor* sg   = r2d_opt(a, HCR_INJP + 5);
    if (!injp || !ye || !ew || !srt || !a->instance) return R2D_NO(RAD_E_INVAL);
    if ((sh != nullptr) != (sg != nullptr)) return R2D_NO(RAD_E_INVAL);
    void* ar = static_cast<HcWCacheInst*>(a->instance)->ar_inst;
    if (!ar) return R2D_NO(RAD_E_STATE);
    R2dArHcWideInfo ari{};
    if (r2d_ar_hc_wide_info(ar, &ari) != RAD_OK) return R2D_NO(RAD_E_STATE);
    if (a->n_t <= 0) return R2D_NO(RAD_E_SHAPE);
    const long long n = r2d_geti_or(a, "n", 0);
    const long long hc = r2d_geti_or(a, "hc", 0);
    const long long top_k = r2d_geti_or(a, "top_k", 0);
    long long rows = 0;
    if (n <= 0 || hc <= 0 || r2d_rows_pitch(&a->t[0], hc * n, &rows) < 0)
        return R2D_NO(RAD_E_SHAPE);
    if (top_k < 1 || top_k > R2D_ARG_SLOTS || rows < 1 || rows > 16) return R2D_NO(RAD_E_SHAPE);
    const long long T = rows * top_k;
    long long Te = 0, Mw = 0, shrows = 0, sgrows = 0;
    const long long ye_ld = r2d_rows_pitch(ye, n, &Te);
    const long long ew_ld = r2d_rows_pitch(ew, top_k, &Mw);
    const long long sh_ld = sh ? r2d_rows_pitch(sh, n, &shrows) : 0;
    const long long sg_ld = sg ? r2d_rows_pitch(sg, 1, &sgrows) : 0;
    if (ye_ld < n || (ye_ld % 8) || ew_ld < top_k || (sh && sh_ld < n) || (sg && sg_ld < 1))
        return R2D_NO(RAD_E_STRIDE);
    if (Te < T || Mw < rows || (sh && shrows < rows) || (sg && sgrows < rows))
        return R2D_NO(RAD_E_SHAPE);
    if (!r2d_contig(srt) || r2d_numel(srt) < T) return R2D_NO(RAD_E_STRIDE);
    if (!r2d_aligned(ye->data, 16)) return R2D_NO(RAD_E_ALIGN);
    if (ye->dtype != RAD_BF16 || ew->dtype != RAD_BF16 || srt->dtype != RAD_I32 ||
        (sh && sh->dtype != RAD_BF16) || (sg && sg->dtype != RAD_BF16))
        return R2D_NO(RAD_E_DTYPE);
    const char* act = r2d_gets(a, "act");
    bool sig = true;
    if (!act || !*act || !std::strcmp(act, "sigmoid")) sig = true;
    else if (!std::strcmp(act, "none")) sig = false;
    else return R2D_NO(RAD_E_UNSUPPORTED);
    R2dArGather G;
    std::memset(&G, 0, sizeof G);
    G.ye = (const unsigned short*)r2d_p(ye);
    G.ew = (const unsigned short*)r2d_p(ew);
    G.sorted = (const int*)r2d_p(srt);
    G.sh = sh ? (const unsigned short*)r2d_p(sh) : nullptr;
    G.sg = sg ? (const unsigned short*)r2d_p(sg) : nullptr;
    G.ye_ld = ye_ld; G.ew_ld = ew_ld; G.sh_ld = sh_ld; G.sg_ld = sg_ld;
    G.top_k = (int)top_k; G.T = (int)T; G.sig = sig ? 1 : 0;
    const bool use_host = !ari.host && ari.my_scratch_host != 0 &&
                          (long long)(rows * n * 2) <= ari.host_slot_bytes;
    long long gv = 0;
    const bool has_gate = !use_host && rad_args_geti(a, "link_gate", &gv) && gv;
    const int drc = hc_read_impl(a, s, injp, ar, &G);
    return drc == RAD_OK && has_gate ? RAD_LINK_ENDED : drc;
}

static int hc_param_val(const RadParam* p, int n_p, const char* key, int dflt) {
    if (!p) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (!p[i].key || std::strcmp(p[i].key, key) != 0) continue;
        if (p[i].kind == RAD_P_INT) return (int)p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return (int)p[i].ihi;
    }
    return dflt;
}

extern "C" int r2d_rad_hc_wread_init(const RadParam* p, int n_p, int rank, int world,
                                     void** out_inst) {
    const int rc = r2d_rad_hc_read_init(nullptr, 0, rank, world, out_inst);
    if (rc != RAD_OK) return rc;
    if (world == 4 && hc_param_val(p, n_p, "world_size", 0) == 4 &&
        hc_param_val(p, n_p, "wire", 0) == 0) {
        std::vector<RadParam> pv(p, p + n_p);
        bool has_m = false;
        for (auto& q : pv)
            if (q.key && !std::strcmp(q.key, "M")) {
                q.kind = RAD_P_INT;
                q.ival = 128;
                has_m = true;
            }
        if (!has_m) {
            RadParam q = RAD_INT("M", 128);
            pv.push_back(q);
        }
        void* ar = nullptr;
        const int arc = r2d_rad_ar_hc_wide_init(pv.data(), (int)pv.size(), rank, world, &ar);
        if (arc != RAD_OK) {
            r2d_rad_hc_read_fini(*out_inst);
            *out_inst = nullptr;
            return arc;
        }
        static_cast<HcWCacheInst*>(*out_inst)->ar_inst = ar;
    }
    return RAD_OK;
}

extern "C" void r2d_rad_hc_wread_fini(void* ptr) {
    if (!ptr) return;
    void* ar = static_cast<HcWCacheInst*>(ptr)->ar_inst;
    r2d_rad_hc_read_fini(ptr);
    if (ar) r2d_rad_ar_fini(ar);
}
