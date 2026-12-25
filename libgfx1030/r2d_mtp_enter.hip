/* Derived from libr4d/r4d_hc_bf16.hip by the libr2d rename transform (2026-10-26),
 * then ported to gfx1151; see libr2d/README.md. */
// r2d_mtp_enter.hip -- mtp_enter_bf16 / mtp_enter_e4m3: the MTP head's entry.
//
//     ne[j]    = e[j] * rsqrt(mean(e^2) + eps) * (w_e[j] + wadd)
//     fe[i]    = fc_e[i] . ne
//     nh[k][j] = h[k*n+j] * rs[k] * (w_h[k*n+j] + wadd)     rs[k] per sub-stream, or one
//                                                           flat rsqrt over the wide row
//                                                           when `ngroup` == 1
//     x[k*n+i] = fc_h[i] . nh[k] + fe[i]
//
// Up to kMtfRows stream rows (a decode step) with E4M3 matrices: the norm passes, both
// products as one split-K launch over the stored codes (r2d_hc_f16.h), and a finisher that
// adds the halves in f32. Otherwise: a norm-scale pass, a norm-apply pass, two tiled WMMA
// products over the norms (the fc_e product first, so its result can broadcast-add in
// the finisher), and the broadcast add, the E4M3 matrices decoded to bf16 scratch planes
// first (stored rows carry f32 group scales in the tail, r2d_hc_fp8.h).
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_chain.h"
#include "r2d_gdn_wmma.h"
#include "r2d_fp8_wmma.h"
#include "r2d_hc_fp8.h"
#include "r2d_hc_f16.h"
#include "r2d_wmma.h"
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>

namespace {

/* ---- per-(row, stream) sums of squares; stream hc is the embedding ----------------------- */
__device__ __forceinline__ void mtp_ss_kernel_body(const uint16_t* __restrict__ h,
                                                     const uint16_t* __restrict__ e,
                                                     float* __restrict__ ss,
                                                     long n, int hc, long hrow, long erow) {
    __shared__ float red[8];
    const long r = blockIdx.y;
    const int c = blockIdx.x;
    const uint16_t* src = c < hc ? h + r * hrow + (long)c * n : e + r * erow;
    const int tid = threadIdx.x;
    float acc = 0.0f;
    for (long i = tid; i < n; i += 256) {
        const float v = bf16_to_f32(src[i]);
        acc += v * v;
    }
    const int lane = tid & 31, wave = tid >> 5;
    acc = r2d_wave_sum(acc);
    if (lane == 0) red[wave] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        ss[r * (hc + 1) + c] = t;
    }
}

/* mtp_ss_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void mtp_ss_kernel(const uint16_t* __restrict__ h,
                                                     const uint16_t* __restrict__ e,
                                                     float* __restrict__ ss,
                                                     long n, int hc, long hrow, long erow) {
    if (CH::on) r2d_chain_wait();
    mtp_ss_kernel_body(h, e, ss, n, hc, hrow, erow);
    if (CH::on) r2d_chain_done();
}

/* ---- apply the norm: one block a (row, stream) ------------------------------------------ */
__device__ __forceinline__ void mtp_norm_kernel_body(const uint16_t* __restrict__ h,
                                                       const uint16_t* __restrict__ e,
                                                       const float* __restrict__ wh,
                                                       const float* __restrict__ we,
                                                       const float* __restrict__ ss,
                                                       uint16_t* __restrict__ nh,
                                                       uint16_t* __restrict__ ne,
                                                       long n, int hc, int flat,
                                                       long hrow, long erow, float eps,
                                                       float wadd) {
    __shared__ float sc_sh;
    const long r = blockIdx.y;
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid == 0) {
        float sc;
        if (c == hc) {
            sc = 1.0f / sqrtf(ss[r * (hc + 1) + hc] / (float)n + eps);
        } else if (flat) {
            float tot = 0.0f;
            for (int k = 0; k < hc; ++k) tot += ss[r * (hc + 1) + k];
            sc = 1.0f / sqrtf(tot / (float)(n * hc) + eps);
        } else {
            sc = 1.0f / sqrtf(ss[r * (hc + 1) + c] / (float)n + eps);
        }
        sc_sh = sc;
    }
    __syncthreads();
    const float sc = sc_sh;
    if (c == hc) {
        const uint16_t* src = e + r * erow;
        uint16_t* dst = ne + r * n;
        for (long i = tid; i < n; i += 256)
            dst[i] = f32_to_bf16(bf16_to_f32(src[i]) * sc * (we[i] + wadd));
    } else {
        const uint16_t* src = h + r * hrow + (long)c * n;
        uint16_t* dst = nh + (r * hc + c) * n;
        for (long i = tid; i < n; i += 256)
            dst[i] = f32_to_bf16(bf16_to_f32(src[i]) * sc * (wh[c * n + i] + wadd));
    }
}

/* mtp_norm_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void mtp_norm_kernel(const uint16_t* __restrict__ h,
                                                       const uint16_t* __restrict__ e,
                                                       const float* __restrict__ wh,
                                                       const float* __restrict__ we,
                                                       const float* __restrict__ ss,
                                                       uint16_t* __restrict__ nh,
                                                       uint16_t* __restrict__ ne,
                                                       long n, int hc, int flat,
                                                       long hrow, long erow, float eps,
                                                       float wadd) {
    if (CH::on) r2d_chain_wait();
    mtp_norm_kernel_body(h, e, wh, we, ss, nh, ne, n, hc, flat, hrow, erow, eps, wadd);
    if (CH::on) r2d_chain_done();
}

/* Fused sum-of-squares + RMSNorm for hc <= 7 and 16-byte aligned rows: 4 waves (128 threads)
 * per stream c (0..hc-1 for h, hc for e) in a single block per row. */
template <class CH = R2dUnchained, bool F16 = false>
__global__ __launch_bounds__(1024)
void mtp_ss_norm_kernel(const uint16_t* __restrict__ h,
                        const uint16_t* __restrict__ e,
                        const float* __restrict__ wh,
                        const float* __restrict__ we,
                        uint16_t* __restrict__ nh,
                        uint16_t* __restrict__ ne,
                        long n, int hc, int flat,
                        long hrow, long erow, float eps, float wadd) {
    if (CH::on) r2d_chain_wait();
    __shared__ float red_s[8][4];
    __shared__ float sc_sh[8];
    const long r = blockIdx.x;
    const int tid = threadIdx.x, c = tid >> 7, v = tid & 127, wv = v >> 5, ln = v & 31;
    const uint16_t* src = (c < hc) ? (h + r * hrow + (long)c * n) : (e + r * erow);
    float acc = 0.0f;
    for (long i = (long)v * 8; i < n; i += 128L * 8) {
        const uint4 sv = *(const uint4*)(src + i);
        const uint32_t w[4] = { sv.x, sv.y, sv.z, sv.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = bf16_to_f32((uint16_t)w[j]);
            const float b = bf16_to_f32((uint16_t)(w[j] >> 16));
            acc += a * a;
            acc += b * b;
        }
    }
    acc = r2d_wave_sum(acc);
    if (ln == 0) red_s[c][wv] = acc;
    __syncthreads();
    if (tid <= hc) {
        if (tid == hc) {
            float t = red_s[hc][0] + red_s[hc][1] + red_s[hc][2] + red_s[hc][3];
            sc_sh[hc] = rsqrtf(t / (float)n + eps);
        } else if (flat) {
            if (tid == 0) {
                float tot = 0.0f;
                for (int k = 0; k < hc; ++k)
                    tot += red_s[k][0] + red_s[k][1] + red_s[k][2] + red_s[k][3];
                const float scf = rsqrtf(tot / (float)(n * hc) + eps);
                for (int k = 0; k < hc; ++k) sc_sh[k] = scf;
            }
        } else {
            float t = red_s[tid][0] + red_s[tid][1] + red_s[tid][2] + red_s[tid][3];
            sc_sh[tid] = rsqrtf(t / (float)n + eps);
        }
    }
    __syncthreads();
    const float sc = sc_sh[c];
    const float* wptr = (c < hc) ? (wh + (long)c * n) : we;
    uint16_t* dst = (c < hc) ? (nh + (r * hc + c) * n) : (ne + r * n);
    for (long i = (long)v * 8; i < n; i += 128L * 8) {
        const uint4 sv = *(const uint4*)(src + i);
        const float4 w0 = *(const float4*)(wptr + i);
        const float4 w1 = *(const float4*)(wptr + i + 4);
        const uint32_t sw[4] = { sv.x, sv.y, sv.z, sv.w };
        const float wg[8] = { w0.x + wadd, w0.y + wadd, w0.z + wadd, w0.w + wadd,
                              w1.x + wadd, w1.y + wadd, w1.z + wadd, w1.w + wadd };
        uint32_t out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint16_t b0 = f32_to_bf16(bf16_to_f32((uint16_t)sw[j]) * sc * wg[2 * j]);
            const uint16_t b1 = f32_to_bf16(bf16_to_f32((uint16_t)(sw[j] >> 16)) * sc * wg[2 * j + 1]);
            out[j] = F16 ? r2d_hcf::pk16(bf16_to_f32(b0), bf16_to_f32(b1))
                         : ((uint32_t)b0 | ((uint32_t)b1 << 16));
        }
        *(uint4*)(dst + i) = make_uint4(out[0], out[1], out[2], out[3]);
    }
    if (CH::on) r2d_chain_done();
}

/* ---- decode one stored E4M3 plane to bf16: out[r][k] = e4m3(code) * scale[k / G] -------- */
__global__ __launch_bounds__(256) void mtp_decode_f8_kernel(const uint8_t* __restrict__ src,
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

/* ---- x[r][k*n+i] = tmp[r][k*n+i] + fe[r][i] ---------------------------------------------- */
__global__ __launch_bounds__(256) void mtp_add_kernel(const uint16_t* __restrict__ tmp,
                                                      const uint16_t* __restrict__ fe,
                                                      uint16_t* __restrict__ x,
                                                      long rows, long n, int hc, long xrow) {
    const long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * hc * n) return;
    const long r = idx / (hc * n), rem = idx % (hc * n), i = rem % n;
    x[r * xrow + rem] = f32_to_bf16(bf16_to_f32(tmp[idx]) + bf16_to_f32(fe[r * n + i]));
}

/* ==== the decode path (at most kMtfRows stream rows) =========================================
 * Both products as one split-K launch over the E4M3 rows as stored (r2d_hc_f16.h): a block a
 * (16-column tile, K slice, matrix), the slice walked a scale group at a time, one k step a wave,
 * every wave's codes issued first, the group's normalised rows (mtp_norm_kernel's, bf16) staged
 * in LDS as f16. The finisher sums the slices in order and adds the embedding half in f32,
 * rounding x once as the reference does. */
constexpr int kMtfRows = 64;       /* stream rows (rows * hc) the decode path takes */
constexpr int kMtfS = 4;           /* its K slices */
constexpr int kMtfSubMax = 8;      /* scale groups a slice at most */

template <int RT>
__device__ __forceinline__ void mtf_gemv_kernel_body(const uint16_t* __restrict__ ne,
                                                       const uint16_t* __restrict__ nh,
                                                       const uint8_t* __restrict__ fce,
                                                       const uint8_t* __restrict__ fch, long ld,
                                                       float* __restrict__ P, long pslice,
                                                       int re, int rh, int n) {
    constexpr int NP = 128 + 8, NB = RT * 16 * NP;
    constexpr int LB = (2 * NB * 2 > 8 * RT * 8 * 32 * 4) ? 2 * NB * 2 : 8 * RT * 8 * 32 * 4;
    __shared__ __attribute__((aligned(16))) unsigned char lds[LB];
    uint16_t* Nb = (uint16_t*)lds;
    const int ct = blockIdx.x, s = blockIdx.y, mat = blockIdx.z;
    const uint16_t* A = mat ? nh : ne;
    const int R = mat ? rh : re;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15;
    const int sps = n / 128 / (int)gridDim.y, sub0 = s * sps;
    const uint8_t* wrow = (mat ? fch : fce) + (long)(ct * 16 + col) * ld;
    const float* wsc = (const float*)(wrow + n);

    uint4 cw[kMtfSubMax];
    float cs[kMtfSubMax];
#pragma unroll
    for (int i = 0; i < kMtfSubMax; ++i)
        if (i < sps) {
            cw[i] = *(const uint4*)(wrow + (long)(sub0 + i) * 128 + wave * 16);
            cs[i] = wsc[sub0 + i] * 256.0f;
        }
    v8f acc[RT];
#pragma unroll
    for (int p = 0; p < RT; ++p) acc[p] = (v8f)(0.0f);

    const int sr = tid >> 4, sk = (tid & 15) * 8;
#pragma unroll
    for (int i = 0; i < kMtfSubMax; ++i) {
        if (i >= sps) break;
        uint16_t* nb = Nb + (i & 1) * NB;
        const long k0 = (long)(sub0 + i) * 128 + sk;
#pragma unroll
        for (int p = 0; p < RT; ++p) {
            const int r = sr + 16 * p;
            uint32_t ad[4] = { 0u, 0u, 0u, 0u };
            if (r < R) {
                const uint4 v = *(const uint4*)(A + (long)r * n + k0);
                const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    ad[e] = r2d_hcf::pk16(bf16_to_f32((uint16_t)w[e]), bf16_to_f32((uint16_t)(w[e] >> 16)));
            }
            *(uint4*)(nb + r * NP + sk) = make_uint4(ad[0], ad[1], ad[2], ad[3]);
        }
        __syncthreads();
        uint32_t bd[8];
        r2d_hcf::codes16(cw[i], bd);
        const v16hf b = r2d_hcf::frag(bd);
#pragma unroll
        for (int p = 0; p < RT; ++p) {
            if (p * 16 >= R) break;
            const uint16_t* ap = nb + (p * 16 + col) * NP + wave * 16;
            union { uint4 w[2]; v16hf f; } a;
            a.w[0] = ((const uint4*)ap)[0];
            a.w[1] = ((const uint4*)ap)[1];
            const v8f t = r2d::mma(a.f, b, (v8f)(0.0f));
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[p][e] = fmaf(cs[i], t[e], acc[p][e]);
        }
    }

    __syncthreads();
    float* red = (float*)lds;                      /* [8][RT][8][32], over the staged rows */
#pragma unroll
    for (int p = 0; p < RT; ++p)
#pragma unroll
        for (int e = 0; e < 8; ++e) red[((wave * RT + p) * 8 + e) * 32 + lane] = acc[p][e];
    __syncthreads();
    float* Ps = P + (long)(mat * gridDim.y + s) * pslice;
    for (int o = tid; o < RT * 8 * 32; o += 256) {
        const int p = o / 256, e = (o / 32) & 7, ln = o & 31;
        float v = red[((0 * RT + p) * 8 + e) * 32 + ln];
#pragma unroll
        for (int w = 1; w < 8; ++w) v += red[((w * RT + p) * 8 + e) * 32 + ln];
        const int r = p * 16 + 2 * e + (ln >> 4);
        if (r < R) Ps[(long)r * n + ct * 16 + (ln & 15)] = v;
    }
}

/* Native v_dot2c_f32_f16 (r2d_hcf::fdot2) decode path for rows * hc <= 8: zero LDS transpose,
 * zero emulated DPP WMMA. Each wave holds two 8-element halves (half 0: k+0..7, half 1: k+8..15)
 * across the 128-K group, reduced via __shfl_xor(16) and summed across the 8 waves in LDS. */
template <int RMAX, class CH = R2dUnchained, bool F16 = false, int SPS_FIXED = 0>
__global__ __launch_bounds__(256)
void mtf_gemv_fdot2_kernel(const uint16_t* __restrict__ ne,
                           const uint16_t* __restrict__ nh,
                           const uint8_t* __restrict__ fce,
                           const uint8_t* __restrict__ fch, long ld,
                           float* __restrict__ P, long pslice,
                           int re, int rh, int n) {
    if (CH::on) r2d_chain_wait();
    __shared__ float red[8][RMAX][16];
    const int ct = blockIdx.x, s = blockIdx.y, mat = blockIdx.z;
    const uint16_t* A = mat ? nh : ne;
    const int R = mat ? rh : re;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, col = lane & 15, half = lane >> 4;
    const int sps = SPS_FIXED > 0 ? SPS_FIXED : (n / 128 / (int)gridDim.y), sub0 = s * sps;
    constexpr int SUB_CAP = SPS_FIXED > 0 ? SPS_FIXED : kMtfSubMax;
    const uint8_t* wrow = (mat ? fch : fce) + (long)(ct * 16 + col) * ld;
    const float* wsc = (const float*)(wrow + n);

    uint32_t bd[SUB_CAP][4];
    float cs[SUB_CAP];
#pragma unroll
    for (int i = 0; i < SUB_CAP; ++i)
        if (i < sps) {
            const uint2 cw = *(const uint2*)(wrow + (long)(sub0 + i) * 128 + wave * 16 + half * 8);
            r2d_hcf::e4m3x4(cw.x, bd[i][0], bd[i][1]);
            r2d_hcf::e4m3x4(cw.y, bd[i][2], bd[i][3]);
            cs[i] = wsc[sub0 + i] * 256.0f;
        }
    for (int r0 = 0; r0 < R; r0 += RMAX) {
        const int rlim = R - r0 < RMAX ? R - r0 : RMAX;
        if (r0 > 0) __syncthreads();
        float acc[RMAX];
#pragma unroll
        for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;

#pragma unroll
        for (int i = 0; i < SUB_CAP; ++i) {
            if (i >= sps) break;
            const long k0 = (long)(sub0 + i) * 128 + wave * 16 + half * 8;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                if (r >= rlim) break;
                const uint4 av = *(const uint4*)(A + (long)(r0 + r) * n + k0);
                const uint32_t w[4] = { av.x, av.y, av.z, av.w };
                float t = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t ad = F16 ? w[e]
                        : r2d_hcf::pk16(bf16_to_f32((uint16_t)w[e]),
                                        bf16_to_f32((uint16_t)(w[e] >> 16)));
                    t = r2d_hcf::fdot2(ad, bd[i][e], t);
                }
                acc[r] = fmaf(cs[i], t, acc[r]);
            }
        }

#pragma unroll
        for (int r = 0; r < RMAX; ++r) {
            if (r < rlim) {
                acc[r] += r2d_xor_lane<16>(acc[r]);
                if (half == 0) red[wave][r][col] = acc[r];
            }
        }
        __syncthreads();
        if (wave == 0 && half == 0) {
            float* Ps = P + (long)(mat * gridDim.y + s) * pslice;
#pragma unroll
            for (int r = 0; r < RMAX; ++r) {
                if (r >= rlim) break;
                float v = red[0][r][col];
#pragma unroll
                for (int w = 1; w < 8; ++w) v += red[w][r][col];
                Ps[(long)(r0 + r) * n + ct * 16 + col] = v;
            }
        }
    }
    if (CH::on) r2d_chain_done();
}

/* Single-pass fused fc_h*nh + fc_e*ne GEMV for decode (hc == 4, n == 2560, sps == 5):
 * Zero LDS, zero barriers (25 KiB ne/nh fits L1/MALL across all waves).
 * 1 wave per output column i, 4 waves/block (640 blocks at n=2560 across 72 CUs).
 * Lane mapping mirrors mtf_gemv_fdot2_kernel's 4-slice x 8-wave x 2-half decomposition
 * (lanes 0..15 handle slice s, lanes 16..31 handle slice s+1; 128 B cache-line coalesced uint2
 * loads per half-wave), using a pairwise XOR-tree reduction across each half-wave (xor 1, 2, 4, 8)
 * rather than mtf_gemv_fdot2_kernel's sequential red[0] + ... + red[7] sum. */
template <int HC, int WPB, class CH = R2dUnchained>
__global__ __launch_bounds__(WPB * 32)
void mtf_gemv_fused_fdot2_kernel(const uint16_t* __restrict__ ne,
                                 const uint16_t* __restrict__ nh,
                                 const uint8_t* __restrict__ fce,
                                 const uint8_t* __restrict__ fch, long ld,
                                 uint16_t* __restrict__ x, long xrow,
                                 int n) {
    if (CH::on) r2d_chain_wait();
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int r = blockIdx.y;
    const int out_i = (int)blockIdx.x * WPB + wave;
    const uint8_t* we_row = fce + (long)out_i * ld;
    const uint8_t* wh_row = fch + (long)out_i * ld;
    const float* we_sc = (const float*)(we_row + n);
    const float* wh_sc = (const float*)(wh_row + n);
    const int half = lane & 1, wv = (lane >> 1) & 7, sp = lane >> 4;
    const int lane_k = wv * 16 + half * 8;
    const uint16_t* ne_r = ne + (long)r * n;
    const uint16_t* nh_r = nh + (long)r * HC * n;

    auto wave_sum_halves = [](float a, float& vs0, float& vs1) {
        a = r2d_dpp_xor_add<0x161>(a);
        a = r2d_dpp_xor_add<0x162>(a);
        a = r2d_dpp_xor_add<0x164>(a);
        a = r2d_dpp_xor_add<0x168>(a);
        vs0 = a;
        vs1 = r2d_xor_lane<16>(a);
    };

    /* Pass 1: fc_e * ne, slices (0,1) then (2,3) — 1-ahead prefetch for low VGPR + high MLP */
    float ve = 0.0f;
#pragma unroll 1
    for (int s0 = 0; s0 < 4; s0 += 2) {
        const int sub0 = (s0 + sp) * 5;
        float acc = 0.0f;
        uint2 cur_w = *(const uint2*)(we_row + (long)sub0 * 128 + lane_k);
        float cur_s = we_sc[sub0] * 256.0f;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            uint2 nxt_w{};
            float nxt_s = 0.0f;
            if (i + 1 < 5) {
                nxt_w = *(const uint2*)(we_row + (long)(sub0 + i + 1) * 128 + lane_k);
                nxt_s = we_sc[sub0 + i + 1] * 256.0f;
            }
            const uint4 av = *(const uint4*)(ne_r + (long)(sub0 + i) * 128 + lane_k);
            uint32_t bd[4];
            r2d_hcf::e4m3x4(cur_w.x, bd[0], bd[1]);
            r2d_hcf::e4m3x4(cur_w.y, bd[2], bd[3]);
            const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
            float t = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) t = r2d_hcf::fdot2(aw[e], bd[e], t);
            acc = fmaf(cur_s, t, acc);
            cur_w = nxt_w;
            cur_s = nxt_s;
        }
        float vs0, vs1;
        wave_sum_halves(acc, vs0, vs1);
        ve = (s0 == 0) ? (vs0 + vs1) : ((ve + vs0) + vs1);
    }

    /* Pass 2: fc_h * nh[0..HC-1], slices (0,1) then (2,3) — 1-ahead prefetch */
    float vh[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) vh[c] = 0.0f;
#pragma unroll 1
    for (int s0 = 0; s0 < 4; s0 += 2) {
        const int sub0 = (s0 + sp) * 5;
        float acc[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) acc[c] = 0.0f;
        uint2 cur_w = *(const uint2*)(wh_row + (long)sub0 * 128 + lane_k);
        float cur_s = wh_sc[sub0] * 256.0f;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            uint2 nxt_w{};
            float nxt_s = 0.0f;
            if (i + 1 < 5) {
                nxt_w = *(const uint2*)(wh_row + (long)(sub0 + i + 1) * 128 + lane_k);
                nxt_s = wh_sc[sub0 + i + 1] * 256.0f;
            }
            const long k0 = (long)(sub0 + i) * 128 + lane_k;
            uint32_t bd[4];
            r2d_hcf::e4m3x4(cur_w.x, bd[0], bd[1]);
            r2d_hcf::e4m3x4(cur_w.y, bd[2], bd[3]);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const uint4 av = *(const uint4*)(nh_r + (long)c * n + k0);
                const uint32_t aw[4] = { av.x, av.y, av.z, av.w };
                float t = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) t = r2d_hcf::fdot2(aw[e], bd[e], t);
                acc[c] = fmaf(cur_s, t, acc[c]);
            }
            cur_w = nxt_w;
            cur_s = nxt_s;
        }
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float vs0, vs1;
            wave_sum_halves(acc[c], vs0, vs1);
            vh[c] = (s0 == 0) ? (vs0 + vs1) : ((vh[c] + vs0) + vs1);
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < HC; ++c)
            x[(long)r * xrow + (long)c * n + out_i] = f32_to_bf16(vh[c] + ve);
    }
    if (CH::on) r2d_chain_done();
}

/* mtf_gemv_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <int RT, class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void mtf_gemv_kernel(const uint16_t* __restrict__ ne,
                                                       const uint16_t* __restrict__ nh,
                                                       const uint8_t* __restrict__ fce,
                                                       const uint8_t* __restrict__ fch, long ld,
                                                       float* __restrict__ P, long pslice,
                                                       int re, int rh, int n) {
    if (CH::on) r2d_chain_wait();
    mtf_gemv_kernel_body<RT>(ne, nh, fce, fch, ld, P, pslice, re, rh, n);
    if (CH::on) r2d_chain_done();
}

/* x[r][k*n+i] = fc_h . nh[r][k] + fc_e . ne[r], each a sum of its slices in order. */
__device__ __forceinline__ void mtf_finish_kernel_body(const float* __restrict__ P, long pslice,
                                                         int S, uint16_t* __restrict__ x, long xrow,
                                                         int rows, int n, int hc) {
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= (long)rows * hc * n) return;
    const long r = idx / ((long)hc * n), rem = idx - r * hc * n, k = rem / n, i = rem - k * n;
    float vh = 0.0f, ve = 0.0f;
    for (int s = 0; s < S; ++s) {
        vh += P[(long)(S + s) * pslice + (r * hc + k) * n + i];
        ve += P[(long)s * pslice + r * n + i];
    }
    x[r * xrow + rem] = f32_to_bf16(vh + ve);
}

template <class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void mtf_finish_vec4_kernel(const float* __restrict__ P, long pslice,
                            int S, uint16_t* __restrict__ x, long xrow,
                            int rows, int n, int hc) {
    if (CH::on) r2d_chain_wait();
    const long n4 = n >> 2;
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx < (long)rows * hc * n4) {
        const long r = idx / ((long)hc * n4), rem4 = idx - r * (long)hc * n4;
        const long k = rem4 / n4, i4 = (rem4 - k * n4) * 4;
        float4 vh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 ve = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < S; ++s) {
            const float4 ph = *(const float4*)(P + (long)(S + s) * pslice + (r * hc + k) * n + i4);
            const float4 pe = *(const float4*)(P + (long)s * pslice + r * n + i4);
            vh.x += ph.x; vh.y += ph.y; vh.z += ph.z; vh.w += ph.w;
            ve.x += pe.x; ve.y += pe.y; ve.z += pe.z; ve.w += pe.w;
        }
        const uint32_t lo = (uint32_t)f32_to_bf16(vh.x + ve.x) |
                            ((uint32_t)f32_to_bf16(vh.y + ve.y) << 16);
        const uint32_t hi = (uint32_t)f32_to_bf16(vh.z + ve.z) |
                            ((uint32_t)f32_to_bf16(vh.w + ve.w) << 16);
        *(uint2*)(x + r * xrow + k * n + i4) = make_uint2(lo, hi);
    }
    if (CH::on) r2d_chain_done();
}

/* mtf_finish_kernel's chained form (r2d_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = R2dUnchained>
__global__ __launch_bounds__(256)
void mtf_finish_kernel(const float* __restrict__ P, long pslice,
                                                         int S, uint16_t* __restrict__ x, long xrow,
                                                         int rows, int n, int hc) {
    if (CH::on) r2d_chain_wait();
    mtf_finish_kernel_body(P, pslice, S, x, xrow, rows, n, hc);
    if (CH::on) r2d_chain_done();
}

/* ---- the tiled product (clone of r2d_hc_read's tile, plain epilogue) -------------------- */
#define MTP_BK 64
#define MTP_PITCH (MTP_BK + 8)
#define MTP_WM 2
#define MTP_WN 4

template <int TM, int TN>
__global__ __launch_bounds__(256) void mtp_gemm_kernel(
    const unsigned short* __restrict__ A, const unsigned short* __restrict__ W,
    __hip_bfloat16* __restrict__ C, int M, int K, int N,
    int lda, int ldw, int ldc) {
    constexpr int BM = MTP_WM * TM * 16, BN = MTP_WN * TN * 16;
    constexpr int CPR = MTP_BK / 8;
    constexpr int AL = BM * CPR / 256, WL = BN * CPR / 256;
    __shared__ __attribute__((aligned(16))) unsigned short sA[BM * MTP_PITCH];
    __shared__ __attribute__((aligned(16))) unsigned short sW[BN * MTP_PITCH];

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int wm = wave / MTP_WN, wn = wave % MTP_WN;
    const int m0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;

    unsigned aoff[AL], woff[WL];
    unsigned short* adst[AL];
    unsigned short* wdst[WL];
#pragma unroll
    for (int i = 0; i < AL; ++i) {
        const int c_ = tid + 256 * i, rr = c_ / CPR, e = (c_ % CPR) * 8;
        const int gr = m0 + rr < M ? m0 + rr : M - 1;
        aoff[i] = (unsigned)gr * (unsigned)lda + (unsigned)e;
        adst[i] = sA + rr * MTP_PITCH + e;
    }
#pragma unroll
    for (int i = 0; i < WL; ++i) {
        const int c_ = tid + 256 * i, rr = c_ / CPR, e = (c_ % CPR) * 8;
        const int gr = n0 + rr < N ? n0 + rr : N - 1;
        woff[i] = (unsigned)gr * (unsigned)ldw + (unsigned)e;
        wdst[i] = sW + rr * MTP_PITCH + e;
    }

    const unsigned short* fa = sA + (wm * TM * 16 + (lane & 15)) * MTP_PITCH;
    const unsigned short* fw = sW + (wn * TN * 16 + (lane & 15)) * MTP_PITCH;

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (v8f)(0.f);

    const int nk = (K + MTP_BK - 1) / MTP_BK;
    auto load_tile = [&](int kt, r2d_u32x4* ra, r2d_u32x4* rw) {
        const unsigned k0 = (unsigned)kt * MTP_BK;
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
        for (int s = 0; s < MTP_BK / 16; ++s) {
            v16bf af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) af[i] = fragP(fa + i * 16 * MTP_PITCH + s * 16);
#pragma unroll
            for (int j = 0; j < TN; ++j) bf[j] = fragP(fw + j * 16 * MTP_PITCH + s * 16);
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
                if (n_ < N && m < M)
                    C[(size_t)m * ldc + n_] = (__hip_bfloat16)acc[i][j][e];
            }
        }
}

int mtp_gemm_launch(const unsigned short* A, const unsigned short* W, __hip_bfloat16* C,
                    int M, int K, int N, int lda, int ldw, int ldc, hipStream_t st) {
    const long long g = (long long)((N + 127) / 128) * ((M + 127) / 128);
    const int bt = g >= 32 ? 128 : 64;
    dim3 grid((N + bt - 1) / bt, (M + bt - 1) / bt), block(256);
#define MTP_LAUNCH(TM, TN) hipLaunchKernelGGL((mtp_gemm_kernel<TM, TN>), grid, block, 0, st, \
    A, W, C, M, K, N, lda, ldw, ldc)
    if (bt == 128) MTP_LAUNCH(4, 2); else MTP_LAUNCH(2, 1);
#undef MTP_LAUNCH
    return (int)hipGetLastError();
}

/* ---- Prefill full-rate v_dot2c_f32_f16 path for mtp_enter --------------------------------- */
__global__ __launch_bounds__(256) void mtp_plane_f16_kernel(
    const uint8_t* __restrict__ src, long ld, uint16_t* __restrict__ dst, int rows, int K, int G) {
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    if (idx >= (long)rows * (K / 16)) return;
    const long r = idx / (K / 16);
    const int k0 = (int)(idx - r * (K / 16)) * 16;
    const uint8_t* row = src + r * ld;
    const float s = ((const float*)(row + K))[k0 / G] * 256.0f;
    uint32_t d[8];
    r2d_hcf::codes16(*(const uint4*)(row + k0), d);
    uint32_t o[8];
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const h2 v = __builtin_bit_cast(h2, d[i]);
        o[i] = __builtin_bit_cast(uint32_t, (h2){ (_Float16)((float)v[0] * s), (_Float16)((float)v[1] * s) });
    }
    uint4* out = (uint4*)(dst + r * K + k0);
    out[0] = make_uint4(o[0], o[1], o[2], o[3]);
    out[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

__global__ __launch_bounds__(256) void mtp_ss_vec_kernel(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ e, float* __restrict__ ss,
    long n, int hc, long hrow, long erow) {
    __shared__ float red[8];
    const long r = blockIdx.y;
    const int c = blockIdx.x, tid = threadIdx.x;
    const uint16_t* src = c < hc ? h + r * hrow + (long)c * n : e + r * erow;
    const long n8 = n >> 3;
    float acc = 0.0f;
    for (long i = tid; i < n8; i += 256) {
        const r2d_u32x4 v = *(const r2d_u32x4*)(src + i * 8);
        const uint32_t d[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float a = bf16_to_f32((uint16_t)d[k]);
            const float b = bf16_to_f32((uint16_t)(d[k] >> 16));
            acc += a * a;
            acc += b * b;
        }
    }
    acc = r2d_wave_sum(acc);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += red[i];
        ss[r * (hc + 1) + c] = t;
    }
}

__global__ __launch_bounds__(256) void mtp_norm_f16_kernel(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ e,
    const float* __restrict__ wh, const float* __restrict__ we,
    const float* __restrict__ ss, uint16_t* __restrict__ nh, uint16_t* __restrict__ ne,
    long n, int hc, int flat, long hrow, long erow, float eps, float wadd, bool vec) {
    __shared__ float sc_sh;
    const long r = blockIdx.y;
    const int c = blockIdx.x, tid = threadIdx.x;
    if (tid == 0) {
        float sc;
        if (c == hc) {
            sc = 1.0f / sqrtf(ss[r * (hc + 1) + hc] / (float)n + eps);
        } else if (flat) {
            float tot = 0.0f;
            for (int k = 0; k < hc; ++k) tot += ss[r * (hc + 1) + k];
            sc = 1.0f / sqrtf(tot / (float)(n * hc) + eps);
        } else {
            sc = 1.0f / sqrtf(ss[r * (hc + 1) + c] / (float)n + eps);
        }
        sc_sh = sc;
    }
    __syncthreads();
    const float sc = sc_sh;
    const uint16_t* src = c == hc ? (e + r * erow) : (h + r * hrow + (long)c * n);
    const float* wp     = c == hc ? we : (wh + (long)c * n);
    uint16_t* dst       = c == hc ? (ne + r * n) : (nh + (r * hc + c) * n);
    if (vec) {
        const long n8 = n >> 3;
        for (long i = tid; i < n8; i += 256) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(src + i * 8);
            const float4 g0 = *(const float4*)(wp + i * 8);
            const float4 g1 = *(const float4*)(wp + i * 8 + 4);
            const uint32_t d[4] = { v.x, v.y, v.z, v.w };
            const float gg[8] = { g0.x + wadd, g0.y + wadd, g0.z + wadd, g0.w + wadd,
                                  g1.x + wadd, g1.y + wadd, g1.z + wadd, g1.w + wadd };
            uint32_t out[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v0 = bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)d[k]) * sc * gg[2 * k]));
                const float v1 = bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)(d[k] >> 16)) * sc * gg[2 * k + 1]));
                out[k] = r2d_hcf::pk16(v0, v1);
            }
            *(r2d_u32x4*)(dst + i * 8) = (r2d_u32x4){ out[0], out[1], out[2], out[3] };
        }
    } else {
        for (long i = tid; i < n; i += 256) {
            const float v = bf16_to_f32(f32_to_bf16(bf16_to_f32(src[i]) * sc * (wp[i] + wadd)));
            dst[i] = (uint16_t)r2d_hcf::pk16(v, 0.0f);
        }
    }
}

template <bool FUSE_ADD, bool W_BF16>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void mtp_gemm_f16_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    float* __restrict__ fe_f32, uint16_t* __restrict__ x,
    int M, int K, int N, int hc, long xrow) {
    __shared__ __attribute__((aligned(16))) uint32_t sA[16][128];
    __shared__ __attribute__((aligned(16))) uint32_t sB[16][128];

    const int m0 = (int)blockIdx.y * 128;
    const int n0 = (int)blockIdx.x * 128;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int lr_i = tid >> 2, lk_i = tid & 3;
    const int wm = wave >> 1, wn = wave & 1;
    const int ty = wm * 4 + (lane >> 3);
    const int tx = wn * 8 + (lane & 7);

    const uint16_t* ap0 = A + (long)min(m0 + lr_i + 0,  M - 1) * K + lk_i * 8;
    const uint16_t* ap1 = A + (long)min(m0 + lr_i + 64, M - 1) * K + lk_i * 8;
    const uint16_t* bp0 = W + (long)min(n0 + lr_i + 0,  N - 1) * K + lk_i * 8;
    const uint16_t* bp1 = W + (long)min(n0 + lr_i + 64, N - 1) * K + lk_i * 8;

    float acc[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    auto bf_pk = [](uint32_t w) -> uint32_t {
        return r2d_hcf::pk16(bf16w_lo(w), bf16w_hi(w));
    };

    r2d_u32x4 ra0 = *(const r2d_u32x4*)ap0;
    r2d_u32x4 ra1 = *(const r2d_u32x4*)ap1;
    r2d_u32x4 rb0 = *(const r2d_u32x4*)bp0;
    r2d_u32x4 rb1 = *(const r2d_u32x4*)bp1;

    const int x0 = (lr_i + 0) ^ ((lk_i & 1) << 4);
    const int x1 = (lr_i + 64) ^ ((lk_i & 1) << 4);
    const int kb = lk_i << 2;
    const int nk = K >> 5;
    for (int kt = 0; kt < nk; ++kt) {
        if (kt) __syncthreads();
        sA[kb + 0][x0] = ra0.x; sA[kb + 1][x0] = ra0.y; sA[kb + 2][x0] = ra0.z; sA[kb + 3][x0] = ra0.w;
        sA[kb + 0][x1] = ra1.x; sA[kb + 1][x1] = ra1.y; sA[kb + 2][x1] = ra1.z; sA[kb + 3][x1] = ra1.w;
        sB[kb + 0][x0] = W_BF16 ? bf_pk(rb0.x) : rb0.x;
        sB[kb + 1][x0] = W_BF16 ? bf_pk(rb0.y) : rb0.y;
        sB[kb + 2][x0] = W_BF16 ? bf_pk(rb0.z) : rb0.z;
        sB[kb + 3][x0] = W_BF16 ? bf_pk(rb0.w) : rb0.w;
        sB[kb + 0][x1] = W_BF16 ? bf_pk(rb1.x) : rb1.x;
        sB[kb + 1][x1] = W_BF16 ? bf_pk(rb1.y) : rb1.y;
        sB[kb + 2][x1] = W_BF16 ? bf_pk(rb1.z) : rb1.z;
        sB[kb + 3][x1] = W_BF16 ? bf_pk(rb1.w) : rb1.w;
        __syncthreads();
        if (kt + 1 < nk) {
            const int koff = (kt + 1) * 32;
            ra0 = *(const r2d_u32x4*)(ap0 + koff);
            ra1 = *(const r2d_u32x4*)(ap1 + koff);
            rb0 = *(const r2d_u32x4*)(bp0 + koff);
            rb1 = *(const r2d_u32x4*)(bp1 + koff);
        }
#pragma unroll 2
        for (int kp = 0; kp < 16; ++kp) {
            const int xorm = (kp & 4) << 2;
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

    const int col0 = n0 + tx * 4;
    const int col1 = col0 + 64;
    auto emit_row = [&](int m, int r_idx) {
        if (m >= M) return;
        if constexpr (!FUSE_ADD) {
            if (col0 + 3 < N)
                *(float4*)(fe_f32 + (long)m * N + col0) =
                    make_float4(acc[r_idx][0], acc[r_idx][1], acc[r_idx][2], acc[r_idx][3]);
            if (col1 + 3 < N)
                *(float4*)(fe_f32 + (long)m * N + col1) =
                    make_float4(acc[r_idx][4], acc[r_idx][5], acc[r_idx][6], acc[r_idx][7]);
        } else {
            const int orig_r = m / hc;
            const int sc = m - orig_r * hc;
            uint16_t* dst = x + (long)orig_r * xrow + (long)sc * N;
            if (col0 + 3 < N) {
                const float4 fv = *(const float4*)(fe_f32 + (long)orig_r * N + col0);
                *(uint2*)(dst + col0) = make_uint2(
                    bf16x2_rne(acc[r_idx][0] + fv.x, acc[r_idx][1] + fv.y),
                    bf16x2_rne(acc[r_idx][2] + fv.z, acc[r_idx][3] + fv.w));
            }
            if (col1 + 3 < N) {
                const float4 fv = *(const float4*)(fe_f32 + (long)orig_r * N + col1);
                *(uint2*)(dst + col1) = make_uint2(
                    bf16x2_rne(acc[r_idx][4] + fv.x, acc[r_idx][5] + fv.y),
                    bf16x2_rne(acc[r_idx][6] + fv.z, acc[r_idx][7] + fv.w));
            }
        }
    };
#pragma unroll
    for (int r = 0; r < 4; ++r) emit_row(m0 + ty * 4 + r, r);
#pragma unroll
    for (int r = 0; r < 4; ++r) emit_row(m0 + ty * 4 + 64 + r, 4 + r);
}

enum { MTE_H = 0, MTE_E, MTE_WH, MTE_WE, MTE_FCH, MTE_FCE, MTE_X };

/* ---- Prefill full-rate v_dot4c_i32_i8 path for mtp_enter_e4m3 (n % 128 == 0) --------------- */
__global__ __launch_bounds__(256) void mtp_plane_pair_i8_kernel(
    const uint8_t* __restrict__ fch, long ld_h, int8_t* __restrict__ Wh_q, float* __restrict__ Wh_s,
    const uint8_t* __restrict__ fce, long ld_e, int8_t* __restrict__ We_q, float* __restrict__ We_s,
    int n, int G) {
    const long idx = (long)blockIdx.x * 256 + threadIdx.x;
    const int n16 = n >> 4;
    if (idx >= (long)n * n16) return;
    const bool is_e = (blockIdx.y != 0);
    const uint8_t* src = is_e ? fce : fch;
    const long ld = is_e ? ld_e : ld_h;
    int8_t* dst_q = is_e ? We_q : Wh_q;
    float* dst_s = is_e ? We_s : Wh_s;

    const long r = idx / n16;
    const int k0 = (int)(idx - r * n16) * 16;
    const uint8_t* row = src + r * ld;
    const float s = ((const float*)(row + n))[k0 / G] * 256.0f;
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
    am = r2d_xor_max<8>(am);
    const float sw = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
    const int grp = k0 >> 7;
    const int sub = (k0 >> 4) & 7;
    if (sub == 0) dst_s[(long)grp * n + r] = sw;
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
    *(uint4*)(dst_q + r * n + k0) = make_uint4(q[0], q[1], q[2], q[3]);
}

__global__ __launch_bounds__(256) void mtp_norm_i8_kernel(
    const uint16_t* __restrict__ h, const uint16_t* __restrict__ e,
    const float* __restrict__ wh, const float* __restrict__ we,
    const float* __restrict__ ss,
    int8_t* __restrict__ nh_q, float* __restrict__ nh_s,
    int8_t* __restrict__ ne_q, float* __restrict__ ne_s,
    long n, int hc, int flat, long hrow, long erow, float eps, float wadd, bool vec) {
    __shared__ float sc_sh;
    const long r = blockIdx.y;
    const int c = blockIdx.x, tid = threadIdx.x;
    if (tid == 0) {
        float sc;
        if (c == hc) {
            sc = 1.0f / sqrtf(ss[r * (hc + 1) + hc] / (float)n + eps);
        } else if (flat) {
            float tot = 0.0f;
            for (int k = 0; k < hc; ++k) tot += ss[r * (hc + 1) + k];
            sc = 1.0f / sqrtf(tot / (float)(n * hc) + eps);
        } else {
            sc = 1.0f / sqrtf(ss[r * (hc + 1) + c] / (float)n + eps);
        }
        sc_sh = sc;
    }
    __syncthreads();
    const float sc = sc_sh;
    const uint16_t* src = (c == hc) ? (e + r * erow) : (h + r * hrow + (long)c * n);
    const float* wp     = (c == hc) ? we : (wh + (long)c * n);
    const long row_idx  = (c == hc) ? r : (r * hc + c);
    int8_t* dst_q       = ((c == hc) ? ne_q : nh_q) + row_idx * n;
    float* dst_s        = ((c == hc) ? ne_s : nh_s) + row_idx * (n >> 7);

    const int l16 = tid & 15;
    const long ngrp = n >> 7;
    for (long grp = (tid >> 4); grp < ngrp; grp += 16) {
        const long idx = grp * 16 + l16;
        const long k0 = idx * 8;
        float nv[8];
        float am = 0.0f;
        if (vec) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(src + k0);
            const float4 g0 = *(const float4*)(wp + k0);
            const float4 g1 = *(const float4*)(wp + k0 + 4);
            const uint32_t d[4] = { v.x, v.y, v.z, v.w };
            const float gg[8] = { g0.x + wadd, g0.y + wadd, g0.z + wadd, g0.w + wadd,
                                  g1.x + wadd, g1.y + wadd, g1.z + wadd, g1.w + wadd };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                nv[2 * k + 0] = bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)d[k]) * sc * gg[2 * k + 0]));
                nv[2 * k + 1] = bf16_to_f32(f32_to_bf16(bf16_to_f32((uint16_t)(d[k] >> 16)) * sc * gg[2 * k + 1]));
                am = fmaxf(am, fmaxf(fabsf(nv[2 * k + 0]), fabsf(nv[2 * k + 1])));
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                nv[k] = bf16_to_f32(f32_to_bf16(bf16_to_f32(src[k0 + k]) * sc * (wp[k0 + k] + wadd)));
                am = fmaxf(am, fabsf(nv[k]));
            }
        }
        am = r2d_xor_max<16>(am);
        const float sa = am > 0.0f ? am * (1.0f / 127.0f) : 1.0f;
        if (l16 == 0) dst_s[grp] = sa;
        const float inv = 1.0f / sa;
        uint32_t q0 = 0u, q1 = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q0 |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(nv[k] * inv, -127.0f), 127.0f)) << (8 * k);
            q1 |= (uint32_t)(uint8_t)(int8_t)(int)rintf(fminf(fmaxf(nv[4 + k] * inv, -127.0f), 127.0f)) << (8 * k);
        }
        *(uint2*)(dst_q + k0) = make_uint2(q0, q1);
    }
}

template <bool FUSE_ADD>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(4, 8)))
void mtp_gemm_i8_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ A_s,
    const int8_t* __restrict__ W, const float* __restrict__ W_s,
    float* __restrict__ fe_f32, uint16_t* __restrict__ x,
    int M, int K, int N, int hc, long xrow) {
    __shared__ __attribute__((aligned(16))) uint32_t sA[16][64];
    __shared__ __attribute__((aligned(16))) uint32_t sB[16][128];
    __shared__ __attribute__((aligned(16))) float sSA[64];
    __shared__ __attribute__((aligned(16))) float sSB[128];

    const int n0 = (int)blockIdx.x * 128;
    const int m0 = (int)blockIdx.y * 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int lm = lane >> 2, ln = lane & 3;
    const int a_col0 = wm * 32 + lm * 4;
    const int b_col0 = wn * 32 + ln * 4;
    const int b_col1 = b_col0 + 16;
    const bool w_live = (n0 + wn * 32 < N);

    const int lr_i = tid >> 2, lk_i = tid & 3;
    const long kc = lk_i * 16;
    const int8_t* ap0 = A + (long)min(m0 + lr_i, M - 1) * K + kc;
    const bool b0_ok = (n0 + lr_i < N);
    const bool b1_ok = (n0 + lr_i + 64 < N);
    const int8_t* bp0 = W + (long)min(n0 + lr_i, N - 1) * K + kc;
    const int8_t* bp1 = W + (long)min(n0 + lr_i + 64, N - 1) * K + kc;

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
    const int nk  = K >> 6;
    for (int kt = 0; kt < nk; ++kt) {
        if (kt) lds_barrier();
        sA[kb + 0][xa0] = ra0.x; sA[kb + 1][xa0] = ra0.y; sA[kb + 2][xa0] = ra0.z; sA[kb + 3][xa0] = ra0.w;
        sB[kb + 0][xb0] = rb0.x; sB[kb + 1][xb0] = rb0.y; sB[kb + 2][xb0] = rb0.z; sB[kb + 3][xb0] = rb0.w;
        sB[kb + 0][xb1] = rb1.x; sB[kb + 1][xb1] = rb1.y; sB[kb + 2][xb1] = rb1.z; sB[kb + 3][xb1] = rb1.w;
        if ((kt & 1) == 0) {
            const int g_k = kt >> 1;
            if (tid < 64) sSA[tid] = A_s[(long)min(m0 + tid, M - 1) * (K >> 7) + g_k];
            else if (tid < 192) {
                const int c = tid - 64;
                sSB[c] = (n0 + c < N) ? W_s[(long)g_k * N + n0 + c] : 0.0f;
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
        const int col0 = n0 + b_col0;
        const int col1 = n0 + b_col1;
#pragma unroll
        for (int im = 0; im < 4; ++im) {
            const int m = m0 + a_col0 + im;
            if (m < M) {
                if constexpr (!FUSE_ADD) {
                    if (col0 + 3 < N)
                        *(float4*)(fe_f32 + (long)m * N + col0) =
                            make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                    if (col1 + 3 < N)
                        *(float4*)(fe_f32 + (long)m * N + col1) =
                            make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
                } else {
                    const int orig_r = m / hc;
                    const int sc = m - orig_r * hc;
                    uint16_t* dst = x + (long)orig_r * xrow + (long)sc * N;
                    if (col0 + 3 < N) {
                        const float4 fv = *(const float4*)(fe_f32 + (long)orig_r * N + col0);
                        *(uint2*)(dst + col0) = make_uint2(
                            bf16x2_rne(acc[im][0] + fv.x, acc[im][1] + fv.y),
                            bf16x2_rne(acc[im][2] + fv.z, acc[im][3] + fv.w));
                    }
                    if (col1 + 3 < N) {
                        const float4 fv = *(const float4*)(fe_f32 + (long)orig_r * N + col1);
                        *(uint2*)(dst + col1) = make_uint2(
                            bf16x2_rne(acc[im][4] + fv.x, acc[im][5] + fv.y),
                            bf16x2_rne(acc[im][6] + fv.z, acc[im][7] + fv.w));
                    }
                }
            }
        }
    }
}

struct MtpPlan {
    long long rows, n, hc, HN;
    bool f8;
    size_t off_nh, off_ne, off_fe, off_tmp, off_w, off_p, bytes;
};

int mtp_plan(const RadArgs* a, const RadTensor* h, const RadTensor* fch, MtpPlan* p) {
    p->n = r2d_geti_or(a, "n", 0);
    p->hc = r2d_geti_or(a, "hc", 0);
    if (p->n <= 0 || p->hc <= 1 || p->hc > 8) return RAD_E_SHAPE;
    p->HN = p->hc * p->n;
    p->rows = 0;
    if (h && p->HN > 0) p->rows = r2d_numel(h) / p->HN;
    const long long band = r2d_geti_or(a, "M", 0);
    if (band > p->rows) p->rows = band;
    if (p->rows <= 0) return RAD_E_SHAPE;
    /* The builder sizes scratch with no tensors: the row's `fc` parameter names the format then. */
    const char* fc = r2d_gets(a, "fc");
    const bool known = fch && (fch->dtype == RAD_F8E4M3 || fch->dtype == RAD_BF16);
    p->f8 = known ? fch->dtype == RAD_F8E4M3 : (fc && !std::strcmp(fc, "e4m3"));
    const size_t align = 256;
    auto up = [&](size_t v) { return (v + align - 1) & ~(align - 1); };
    size_t off = 0;
    off = up(off + (size_t)p->rows * (p->hc + 1) * 4);            /* ss */
    p->off_nh = off; off = up(off + (size_t)p->rows * p->HN * 2);
    p->off_ne = off; off = up(off + (size_t)p->rows * p->n * 2);
    p->off_fe = off; off = up(off + (size_t)p->rows * p->n * 2);
    p->off_tmp = off; off = up(off + (size_t)p->rows * p->HN * 2);
    p->off_w = off;
    if (p->f8) off = up(off + (size_t)2 * p->n * p->n * 2);
    p->off_p = off;
    if (p->f8) off = up(off + (size_t)2 * kMtfS * std::min<long long>(p->rows * p->hc, kMtfRows) * p->n * 4);
    p->bytes = off;
    return RAD_OK;
}

}  // namespace

extern "C" int64_t r2d_rad_mtp_enter_scratch(const RadArgs* a) {
    if (!a) return 0;
    const RadTensor* h = a->n_t > MTE_H ? &a->t[MTE_H] : nullptr;
    const RadTensor* fch = a->n_t > MTE_FCH ? &a->t[MTE_FCH] : nullptr;
    MtpPlan p;
    if (mtp_plan(a, h, fch, &p) != RAD_OK) return 0;
    return (int64_t)p.bytes;
}

extern "C" int r2d_rad_mtp_enter(const RadArgs* a, RadStream s) {
    const RadTensor* h   = r2d_opt(a, MTE_H);
    const RadTensor* e   = r2d_opt(a, MTE_E);
    const RadTensor* wh  = r2d_opt(a, MTE_WH);
    const RadTensor* we  = r2d_opt(a, MTE_WE);
    const RadTensor* fch = r2d_opt(a, MTE_FCH);
    const RadTensor* fce = r2d_opt(a, MTE_FCE);
    const RadTensor* x   = r2d_opt(a, MTE_X);
    if (!h || !e || !wh || !we || !fch || !fce || !x) return R2D_NO(RAD_E_INVAL);
    if (h->dtype != RAD_BF16 || e->dtype != RAD_BF16 || x->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    if (wh->dtype != RAD_F32 || we->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    const bool f8 = fch->dtype == RAD_F8E4M3;
    if (f8) { if (fce->dtype != RAD_F8E4M3) return R2D_NO(RAD_E_DTYPE); }
    else if (fch->dtype != RAD_BF16 || fce->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);

    MtpPlan p;
    int rc = mtp_plan(a, h, fch, &p);
    if (rc != RAD_OK) return R2D_NO(rc);
    const long long n = p.n, hc = p.hc, HN = p.HN;

    long long hrows_ = 0, erows_ = 0, xrows_ = 0;
    const long long hrow = r2d_rows_pitch(h, HN, &hrows_);
    const long long erow = r2d_rows_pitch(e, n, &erows_);
    const long long xrow = r2d_rows_pitch(x, HN, &xrows_);
    if (hrow < 0 || erow < 0 || xrow < 0) return R2D_NO(RAD_E_STRIDE);
    const long long rows = hrows_;
    if (erows_ < rows || xrows_ < rows) return R2D_NO(RAD_E_STRIDE);
    if (r2d_numel(wh) < HN || r2d_numel(we) < n) return R2D_NO(RAD_E_SHAPE);
    if (f8) {
        if (!r2d_hc8::group_ok(n, r2d_hc8::kDownGroup)) return R2D_NO(RAD_E_SHAPE);
        if (fch->rank != 2 || fch->shape[0] != n || fch->shape[1] != n ||
            fce->rank != 2 || fce->shape[0] != n || fce->shape[1] != n)
            return R2D_NO(RAD_E_SHAPE);
    } else if (r2d_numel(fch) < n * n || r2d_numel(fce) < n * n) {
        return R2D_NO(RAD_E_SHAPE);
    }
    if (!a->scratch || (size_t)a->scratch_bytes < p.bytes) return R2D_NO(RAD_E_SCRATCH);

    const long long ngroup = r2d_geti_or(a, "ngroup", hc);
    if (ngroup != 1 && ngroup != hc) return R2D_NO(RAD_E_SHAPE);
    const float eps  = (float)r2d_getf(a, "eps", 1e-6);
    const float wadd = (float)r2d_getf(a, "wadd", 0.0);

    hipStream_t st = (hipStream_t)s;
    unsigned char* scr = (unsigned char*)a->scratch;
    float* ssbuf = (float*)(scr);
    uint16_t* nh = (uint16_t*)(scr + p.off_nh);
    uint16_t* ne = (uint16_t*)(scr + p.off_ne);
    uint16_t* fe = (uint16_t*)(scr + p.off_fe);
    uint16_t* tmp = (uint16_t*)(scr + p.off_tmp);
    const uint16_t* Wh = (const uint16_t*)r2d_p(fch);
    const uint16_t* We = (const uint16_t*)r2d_p(fce);
    const bool dec = f8 && rows * hc <= kMtfRows && (n / 128) % kMtfS == 0 &&
                     n / 128 / kMtfS <= kMtfSubMax &&
                     ((uintptr_t)r2d_p(fch) & 15u) == 0 && ((uintptr_t)r2d_p(fce) & 15u) == 0;
    if (dec) {
        /* The decode form's launches have chained forms (r2d_chain.h), where the row resolved
         * with `chain`. */
        auto launch_dec = [&](auto ch) {
            using CH = decltype(ch);
            const bool fused_norm =
                hc <= 7 && (n % 8) == 0 && (hrow % 8) == 0 && (erow % 8) == 0 &&
                ((uintptr_t)r2d_p(h) & 15u) == 0 && ((uintptr_t)r2d_p(e) & 15u) == 0 &&
                ((uintptr_t)r2d_p(wh) & 15u) == 0 && ((uintptr_t)r2d_p(we) & 15u) == 0 &&
                ((uintptr_t)nh & 15u) == 0 && ((uintptr_t)ne & 15u) == 0;
            if (fused_norm) {
                mtp_ss_norm_kernel<CH, true><<<dim3((unsigned)rows), (unsigned)((hc + 1) * 128), 0, st>>>(
                    (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e),
                    (const float*)r2d_p(wh), (const float*)r2d_p(we), nh, ne,
                    n, (int)hc, ngroup == 1 ? 1 : 0, hrow, erow, eps, wadd);
            } else {
                mtp_ss_kernel<CH><<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
                    (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e), ssbuf, n, (int)hc, hrow, erow);
                mtp_norm_kernel<CH><<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
                    (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e),
                    (const float*)r2d_p(wh), (const float*)r2d_p(we), ssbuf, nh, ne,
                    n, (int)hc, ngroup == 1 ? 1 : 0, hrow, erow, eps, wadd);
            }
            const long ld = r2d_hc8::row_bytes(n, r2d_hc8::kDownGroup);
            if (fused_norm && hc == 4 && rows <= 2 && n == 2560 && (ld & 15) == 0 &&
                (xrow % 4) == 0 && ((uintptr_t)r2d_p(x) & 7u) == 0) {
                mtf_gemv_fused_fdot2_kernel<4, 4, CH><<<dim3((unsigned)(n / 4), (unsigned)rows), 128, 0, st>>>(
                    ne, nh, (const uint8_t*)r2d_p(fce), (const uint8_t*)r2d_p(fch),
                    ld, (uint16_t*)r2d_p(x), xrow, (int)n);
                return;
            }
            float* P = (float*)(scr + p.off_p);
            const long pslice = (long)std::min<long long>(p.rows * hc, kMtfRows) * n;
            const dim3 grid((unsigned)(n / 16), (unsigned)kMtfS, 2u);
            const int sps = (int)(n / 128 / kMtfS);
#define MTF_LAUNCH(RMAX, F16, SPSF) \
            mtf_gemv_fdot2_kernel<RMAX, CH, F16, SPSF><<<grid, 256, 0, st>>>( \
                ne, nh, (const uint8_t*)r2d_p(fce), (const uint8_t*)r2d_p(fch), \
                ld, P, pslice, (int)rows, (int)(rows * hc), (int)n)
            if (rows * hc <= 4) {
                if (fused_norm && sps == 5) MTF_LAUNCH(4, true, 5);
                else if (fused_norm)        MTF_LAUNCH(4, true, 0);
                else                        MTF_LAUNCH(4, false, 0);
            } else if (rows * hc <= 12) {
                if (fused_norm && sps == 5) MTF_LAUNCH(8, true, 5);
                else if (fused_norm)        MTF_LAUNCH(8, true, 0);
                else                        MTF_LAUNCH(8, false, 0);
            } else {
                if (fused_norm && sps == 5) MTF_LAUNCH(16, true, 5);
                else if (fused_norm)        MTF_LAUNCH(16, true, 0);
                else                        MTF_LAUNCH(16, false, 0);
            }
#undef MTF_LAUNCH
            if ((n % 4) == 0 && (xrow % 4) == 0 && ((uintptr_t)r2d_p(x) & 7u) == 0 &&
                ((uintptr_t)P & 15u) == 0 && (pslice % 4) == 0) {
                const long tot4 = rows * hc * (n >> 2);
                mtf_finish_vec4_kernel<CH><<<dim3((unsigned)((tot4 + 255) / 256)), 256, 0, st>>>(
                    P, pslice, kMtfS, (uint16_t*)r2d_p(x), xrow, (int)rows, (int)n, (int)hc);
            } else {
                const long tot = rows * HN;
                mtf_finish_kernel<CH><<<dim3((unsigned)((tot + 255) / 256)), 256, 0, st>>>(
                    P, pslice, kMtfS, (uint16_t*)r2d_p(x), xrow, (int)rows, (int)n, (int)hc);
            }
        };
        if (r2d_geti_or(a, "chain", 0) != 0) launch_dec(r4dchain{}); else launch_dec(R2dUnchained{});
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    const bool fast_pf = !dec && n % 32 == 0 && xrow % 4 == 0 && ((uintptr_t)r2d_p(x) & 7u) == 0 &&
                         ((uintptr_t)r2d_p(fch) & 15u) == 0 && ((uintptr_t)r2d_p(fce) & 15u) == 0;
    auto up256 = [](size_t v) { return (v + 255) & ~(size_t)255; };
    const bool i8_fits = rows <= 65535 &&
        up256((size_t)rows * (size_t)n) + (size_t)rows * (size_t)(n >> 7) * 4 <= up256((size_t)rows * (size_t)n * 2);
    if (fast_pf && f8 && (n % 128 == 0) && i8_fits) {
        size_t woff = 0;
        unsigned char* wscr = scr + p.off_w;
        int8_t* Wh_q = (int8_t*)(wscr + woff); woff = up256(woff + (size_t)n * n);
        float*  Wh_s = (float*)(wscr + woff);  woff = up256(woff + (size_t)(n >> 7) * n * 4);
        int8_t* We_q = (int8_t*)(wscr + woff); woff = up256(woff + (size_t)n * n);
        float*  We_s = (float*)(wscr + woff);
        const long ld = r2d_hc8::row_bytes(n, r2d_hc8::kDownGroup);
        const long chunks = n * (n / 16);
        mtp_plane_pair_i8_kernel<<<dim3((unsigned)((chunks + 255) / 256), 2u), 256, 0, st>>>(
            (const uint8_t*)r2d_p(fch), ld, Wh_q, Wh_s,
            (const uint8_t*)r2d_p(fce), ld, We_q, We_s, (int)n, (int)r2d_hc8::kDownGroup);
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);

        const bool norm_vec = (hrow % 8 == 0) && (erow % 8 == 0) && (n % 8 == 0) &&
                              (((uintptr_t)r2d_p(h) & 15u) == 0) &&
                              (((uintptr_t)r2d_p(e) & 15u) == 0) &&
                              (((uintptr_t)r2d_p(wh) & 15u) == 0) &&
                              (((uintptr_t)r2d_p(we) & 15u) == 0);
        if (norm_vec) {
            mtp_ss_vec_kernel<<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
                (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e), ssbuf, n, (int)hc, hrow, erow);
        } else {
            mtp_ss_kernel<R2dUnchained><<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
                (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e), ssbuf, n, (int)hc, hrow, erow);
        }
        int8_t* nh_q = (int8_t*)(scr + p.off_nh);
        float*  nh_s = (float*)(scr + p.off_nh + up256((size_t)rows * HN));
        int8_t* ne_q = (int8_t*)(scr + p.off_ne);
        float*  ne_s = (float*)(scr + p.off_ne + up256((size_t)rows * n));
        mtp_norm_i8_kernel<<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
            (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e),
            (const float*)r2d_p(wh), (const float*)r2d_p(we), ssbuf,
            nh_q, nh_s, ne_q, ne_s, n, (int)hc, ngroup == 1 ? 1 : 0, hrow, erow, eps, wadd, norm_vec);
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);

        float* fe_f32 = (float*)(scr + p.off_tmp);
        const dim3 g1((unsigned)((n + 127) / 128), (unsigned)((rows + 63) / 64));
        const dim3 g2((unsigned)((n + 127) / 128), (unsigned)((rows * hc + 63) / 64));
        mtp_gemm_i8_kernel<false><<<g1, 256, 0, st>>>(
            ne_q, ne_s, We_q, We_s, fe_f32, nullptr, (int)rows, (int)n, (int)n, (int)hc, xrow);
        mtp_gemm_i8_kernel<true><<<g2, 256, 0, st>>>(
            nh_q, nh_s, Wh_q, Wh_s, fe_f32, (uint16_t*)r2d_p(x), (int)(rows * hc), (int)n, (int)n, (int)hc, xrow);
        return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
    }
    if (fast_pf) {
        const uint16_t* Wh16 = Wh;
        const uint16_t* We16 = We;
        if (f8) {
            uint16_t* Whb = (uint16_t*)(scr + p.off_w);
            uint16_t* Web = Whb + (size_t)n * n;
            const long ld = r2d_hc8::row_bytes(n, r2d_hc8::kDownGroup);
            const long chunks = n * (n / 16);
            mtp_plane_f16_kernel<<<dim3((unsigned)((chunks + 255) / 256)), 256, 0, st>>>(
                (const uint8_t*)r2d_p(fch), ld, Whb, (int)n, (int)n, (int)r2d_hc8::kDownGroup);
            mtp_plane_f16_kernel<<<dim3((unsigned)((chunks + 255) / 256)), 256, 0, st>>>(
                (const uint8_t*)r2d_p(fce), ld, Web, (int)n, (int)n, (int)r2d_hc8::kDownGroup);
            if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
            Wh16 = Whb;
            We16 = Web;
        }
        const bool norm_vec = (hrow % 8 == 0) && (erow % 8 == 0) && (n % 8 == 0) &&
                              (((uintptr_t)r2d_p(h) & 15u) == 0) &&
                              (((uintptr_t)r2d_p(e) & 15u) == 0) &&
                              (((uintptr_t)r2d_p(wh) & 15u) == 0) &&
                              (((uintptr_t)r2d_p(we) & 15u) == 0);
        if (norm_vec) {
            mtp_ss_vec_kernel<<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
                (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e), ssbuf, n, (int)hc, hrow, erow);
        } else {
            mtp_ss_kernel<R2dUnchained><<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
                (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e), ssbuf, n, (int)hc, hrow, erow);
        }
        mtp_norm_f16_kernel<<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
            (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e),
            (const float*)r2d_p(wh), (const float*)r2d_p(we), ssbuf, nh, ne,
            n, (int)hc, ngroup == 1 ? 1 : 0, hrow, erow, eps, wadd, norm_vec);
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);

        float* fe_f32 = (float*)(scr + p.off_tmp);
        const dim3 g1((unsigned)((n + 127) / 128), (unsigned)((rows + 127) / 128));
        const dim3 g2((unsigned)((n + 127) / 128), (unsigned)((rows * hc + 127) / 128));
        if (f8) {
            mtp_gemm_f16_kernel<false, false><<<g1, 256, 0, st>>>(
                ne, We16, fe_f32, nullptr, (int)rows, (int)n, (int)n, (int)hc, xrow);
            mtp_gemm_f16_kernel<true, false><<<g2, 256, 0, st>>>(
                nh, Wh16, fe_f32, (uint16_t*)r2d_p(x), (int)(rows * hc), (int)n, (int)n, (int)hc, xrow);
        } else {
            mtp_gemm_f16_kernel<false, true><<<g1, 256, 0, st>>>(
                ne, We16, fe_f32, nullptr, (int)rows, (int)n, (int)n, (int)hc, xrow);
            mtp_gemm_f16_kernel<true, true><<<g2, 256, 0, st>>>(
                nh, Wh16, fe_f32, (uint16_t*)r2d_p(x), (int)(rows * hc), (int)n, (int)n, (int)hc, xrow);
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
    }
    if (f8) {
        uint16_t* Whb = (uint16_t*)(scr + p.off_w);
        uint16_t* Web = Whb + (size_t)n * n;
        const long ld = r2d_hc8::row_bytes(n, r2d_hc8::kDownGroup);
        auto dec = [&](const uint8_t* srcp, uint16_t* dstp) {
            const long chunks = n * (n / 16);
            mtp_decode_f8_kernel<<<dim3((unsigned)((chunks + 255) / 256)), 256, 0, st>>>(
                srcp, dstp, n, n, r2d_hc8::kDownGroup, ld);
        };
        dec((const uint8_t*)r2d_p(fch), Whb);
        dec((const uint8_t*)r2d_p(fce), Web);
        if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
        Wh = Whb;
        We = Web;
    }

    mtp_ss_kernel<R2dUnchained><<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
        (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e), ssbuf, n, (int)hc, hrow, erow);
    if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);
    mtp_norm_kernel<R2dUnchained><<<dim3((unsigned)(hc + 1), (unsigned)rows), 256, 0, st>>>(
        (const uint16_t*)r2d_p(h), (const uint16_t*)r2d_p(e),
        (const float*)r2d_p(wh), (const float*)r2d_p(we), ssbuf, nh, ne,
        n, (int)hc, ngroup == 1 ? 1 : 0, hrow, erow, eps, wadd);
    if (hipGetLastError() != hipSuccess) return R2D_NO(RAD_E_DEVICE);

    if (mtp_gemm_launch(ne, We, (__hip_bfloat16*)fe, (int)rows, (int)n, (int)n,
                        (int)n, (int)n, (int)n, st) != 0)
        return R2D_NO(RAD_E_DEVICE);
    if (mtp_gemm_launch(nh, Wh, (__hip_bfloat16*)tmp, (int)(rows * hc), (int)n, (int)n,
                        (int)n, (int)n, (int)n, st) != 0)
        return R2D_NO(RAD_E_DEVICE);

    const long tot = rows * HN;
    mtp_add_kernel<<<dim3((unsigned)((tot + 255) / 256)), 256, 0, st>>>(
        tmp, fe, (uint16_t*)r2d_p(x), rows, n, (int)hc, xrow);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
