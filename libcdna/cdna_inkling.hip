/* cdna_inkling.hip -- Inkling 2's small per-row ops at decode heights, latency first.
 *
 *   sconv_res / sconv_res_add (width 4, undilated): libgeneric's vec8 arithmetic (8 channels a
 *       thread, the same expression order, so the same bits), but a tile's 8 token rows, its
 *       window and its residual and dyn rows are all loaded before any is used: libgeneric walks
 *       the tokens one load round trip after another (25 us at 8 rows on gfx908, 9 at one).
 *   attn_res_mix (one query): one 256-thread block a row, each thread's values held in
 *       registers; the K sums of squares and K query dots go through one block reduction, the
 *       gain's norm through a second (libref/ref_attn_res.cpp has the contract).
 */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

/* ======================================================================== sconv_res */

constexpr int kScCG = 32;            /* channel groups (8 channels each) a block */
constexpr int kScBT = 8;             /* tokens a tile: a block's thread rows */
constexpr int kScThr = kScCG * kScBT;

__device__ __forceinline__ float bw_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bw_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

struct ScArgs {
    const uint16_t* x; const uint16_t* w; uint16_t* cs; const int32_t* cu;
    const uint16_t* resid; const int32_t* sidx; const int32_t* hini; const int32_t* nacc;
    uint16_t* y; const uint16_t* dyn;
    uint32_t n, xld, rld, yld, wld, dld, hch;
    long long cs_slot, cs_ch, cs_tok, state_len;
    float sdiv;
};

/* A block: 256 channels x a tile of 8 tokens, a thread a (token, 8 channels). The tile's rows and
 * (tile 0) the old window go through LDS, so the state can be rewritten after the one barrier
 * with every old value already read. */
template <bool HAS_DYN, bool HAS_RESID>
__global__ void __launch_bounds__(kScThr) sconv_w4_kernel(ScArgs A)
{
    __shared__ uint4 rows[kScBT + 3][kScCG];   /* tile positions -3 .. 7 */
    const int cg = (int)threadIdx.x % kScCG, tok = (int)threadIdx.x / kScCG;
    const uint32_t c8 = (blockIdx.x * kScCG + cg) * 8u;
    const bool cin = c8 < A.n;
    const uint32_t s = blockIdx.z;
    const int32_t bos = A.cu[s];
    const int32_t slen = A.cu[s + 1] - bos;
    const int32_t t0 = (int32_t)(blockIdx.y * kScBT);
    if (slen <= 0 || t0 >= slen) return;
    const int32_t slot = A.sidx ? A.sidx[s] : (int32_t)s;
    if (slot < 0) return;
    const bool warm = A.cs && (!A.hini || A.hini[s] != 0);
    const long long off = A.nacc ? (long long)A.nacc[s] - 1 : 0;
    if (A.cs && (off < 0 || off + 3 > A.state_len)) return;
    const int32_t nt = min((int32_t)kScBT, slen - t0);
    const int32_t t = t0 + min(tok, nt - 1);   /* past the tile's end: its last row, not stored */
    const uint32_t cc = cin ? c8 : 0u;

    const uint16_t* __restrict__ xc = A.x + (size_t)bos * A.xld + cc;
    uint16_t* __restrict__ dst = A.cs ? A.cs + (size_t)slot * A.cs_slot + (size_t)cc * A.cs_ch : nullptr;
    const uint16_t* __restrict__ hc = warm ? dst + off * A.cs_tok : nullptr;
    const size_t ch = (size_t)A.cs_ch, tk = (size_t)A.cs_tok;

    /* everything this thread reads, issued together */
    const uint4 xr = *(const uint4*)(xc + (size_t)t * A.xld);
    uint4 rr = make_uint4(0u, 0u, 0u, 0u);
    uint2 dr = make_uint2(0u, 0u);
    if constexpr (HAS_RESID) rr = *(const uint4*)(A.resid + (size_t)(bos + t) * A.rld + cc);
    if constexpr (HAS_DYN) dr = *(const uint2*)(A.dyn + (size_t)(bos + t) * A.dld + (cc / A.hch) * 4u);
    uint2 wv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) wv[k] = *(const uint2*)(A.w + (size_t)(cc + k) * A.wld);
    /* the three positions before the tile: x rows past a tile boundary, else the window */
    uint4 hr = make_uint4(0u, 0u, 0u, 0u);
    if (tok < 3) {
        const int32_t src = t0 - 3 + tok;
        if (src >= 0) {
            hr = *(const uint4*)(xc + (size_t)src * A.xld);
        } else if (hc) {
            uint16_t h[8];
            const size_t ho = (size_t)(src + 3) * tk;
#pragma unroll
            for (int k = 0; k < 8; ++k) h[k] = hc[(size_t)k * ch + ho];
            hr = make_uint4((uint32_t)h[0] | ((uint32_t)h[1] << 16), (uint32_t)h[2] | ((uint32_t)h[3] << 16),
                            (uint32_t)h[4] | ((uint32_t)h[5] << 16), (uint32_t)h[6] | ((uint32_t)h[7] << 16));
        }
        rows[tok][cg] = hr;
    }
    rows[3 + tok][cg] = xr;
    __syncthreads();
    if (!cin) return;

    if (tok < nt) {
        float wt[8][4];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            wt[k][0] = bw_lo(wv[k].x); wt[k][1] = bw_hi(wv[k].x); wt[k][2] = bw_lo(wv[k].y); wt[k][3] = bw_hi(wv[k].y);
        }
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if constexpr (HAS_DYN) { d0 = bw_lo(dr.x); d1 = bw_hi(dr.x); d2 = bw_lo(dr.y); d3 = bw_hi(dr.y); }
        const uint4 q0 = rows[tok][cg], q1 = rows[tok + 1][cg], q2 = rows[tok + 2][cg];
        const uint32_t p0[4] = { q0.x, q0.y, q0.z, q0.w };
        const uint32_t p1[4] = { q1.x, q1.y, q1.z, q1.w };
        const uint32_t p2[4] = { q2.x, q2.y, q2.z, q2.w };
        const uint32_t p3[4] = { xr.x, xr.y, xr.z, xr.w };
        const uint32_t rv[4] = { rr.x, rr.y, rr.z, rr.w };
        uint32_t out[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int k0 = 2 * p, k1 = 2 * p + 1;
            const float x0_a = bw_lo(p0[p]), x1_a = bw_lo(p1[p]), x2_a = bw_lo(p2[p]), x3_a = bw_lo(p3[p]);
            const float x0_b = bw_hi(p0[p]), x1_b = bw_hi(p1[p]), x2_b = bw_hi(p2[p]), x3_b = bw_hi(p3[p]);
            float acc_a = 0.0f, acc_b = 0.0f;
            if constexpr (HAS_DYN) {
                acc_a += x0_a * (wt[k0][0] + d3) + x1_a * (wt[k0][1] + d2) +
                         x2_a * (wt[k0][2] + d1) + x3_a * (wt[k0][3] + d0);
                acc_b += x0_b * (wt[k1][0] + d3) + x1_b * (wt[k1][1] + d2) +
                         x2_b * (wt[k1][2] + d1) + x3_b * (wt[k1][3] + d0);
            } else {
                acc_a += x0_a * wt[k0][0] + x1_a * wt[k0][1] + x2_a * wt[k0][2] + x3_a * wt[k0][3];
                acc_b += x0_b * wt[k1][0] + x1_b * wt[k1][1] + x2_b * wt[k1][2] + x3_b * wt[k1][3];
            }
            const uint16_t za = f32_to_bf16((x3_a + acc_a) / A.sdiv);
            const uint16_t zb = f32_to_bf16((x3_b + acc_b) / A.sdiv);
            if constexpr (HAS_RESID) {
                const uint16_t ya = f32_to_bf16(bw_lo(rv[p]) + bf16_to_f32(za));
                const uint16_t yb = f32_to_bf16(bw_hi(rv[p]) + bf16_to_f32(zb));
                out[p] = (uint32_t)ya | ((uint32_t)yb << 16);
            } else {
                out[p] = (uint32_t)za | ((uint32_t)zb << 16);
            }
        }
        *(uint4*)(A.y + (size_t)(bos + t0 + tok) * A.yld + cc) = make_uint4(out[0], out[1], out[2], out[3]);
    }

    /* The window this step leaves (libgeneric's ple_conv_body has the layout), tile 0 only: the
     * old window's values were read into LDS before the barrier. */
    if (!dst || blockIdx.y != 0) return;
    auto put = [&](uint4 v, size_t at) {
        const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            dst[(size_t)(2 * p) * ch + at] = (uint16_t)(w[p] & 0xffffu);
            dst[(size_t)(2 * p + 1) * ch + at] = (uint16_t)(w[p] >> 16);
        }
    };
    if (A.nacc) {
        /* slot i holds position i + 1 of (window read ++ step) */
        if (tok < 2) put(rows[tok + 1][cg], (size_t)tok * tk);
        for (int32_t u = tok; u < slen && 2LL + u < A.state_len; u += kScBT)
            put(u < kScBT ? rows[3 + u][cg] : *(const uint4*)(xc + (size_t)u * A.xld), (size_t)(2 + u) * tk);
        return;
    }
    /* every token commits: the step's last three inputs at offset zero */
    if (tok < 3) {
        const int32_t u = slen - 3 + tok;
        put(u < kScBT ? rows[3 + u][cg] : *(const uint4*)(xc + (size_t)u * A.xld), (size_t)tok * tk);
    }
}

enum { SC_X = 0, SC_W, SC_CS, SC_CU, SC_DYN, SC_CIDX, SC_HINIT, SC_NACC, SC_Y, SC_ADD };

int sconv_launch(const RadArgs* a, RadStream stream, bool add)
{
    const long long heads = cdna_geti_or(a, "heads", 0);
    const RadTensor* x = cdna_opt(a, SC_X);
    const RadTensor* w = cdna_opt(a, SC_W);
    const RadTensor* cs = cdna_opt(a, SC_CS);
    const RadTensor* cu = cdna_opt(a, SC_CU);
    const RadTensor* dyn = heads > 0 ? cdna_opt(a, SC_DYN) : nullptr;
    const RadTensor* cidx = cdna_opt(a, SC_CIDX);
    const RadTensor* hini = cdna_opt(a, SC_HINIT);
    const RadTensor* nacc = cdna_opt(a, SC_NACC);
    const RadTensor* y = cdna_opt(a, SC_Y);
    const RadTensor* resid = add ? cdna_opt(a, SC_ADD) : nullptr;
    if (!x || !w || !cu || !y || (heads > 0 && !dyn) || (add && !resid)) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16 || cu->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    if ((resid && resid->dtype != RAD_BF16) || (dyn && dyn->dtype != RAD_BF16) ||
        (cs && cs->dtype != RAD_BF16) || (cidx && cidx->dtype != RAD_I32) ||
        (hini && hini->dtype != RAD_I32) || (nacc && nacc->dtype != RAD_I32))
        return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0), wid = cdna_geti_or(a, "width", 0);
    if (n <= 0 || n % 8 || wid != 4 || cdna_geti_or(a, "dilation", 1) != 1) return CDNA_NO(RAD_E_SHAPE);

    long long T = 0, ty = 0, tr = 0, wrows = 0;
    const long long xld = cdna_rows_pitch(x, n, &T);
    const long long yld = cdna_rows_pitch(y, n, &ty);
    const long long rld = resid ? cdna_rows_pitch(resid, n, &tr) : 0;
    const long long wld = cdna_rows_pitch(w, wid, &wrows);
    if (xld < 0 || yld < 0 || wld < 0 || (resid && rld < 0)) return CDNA_NO(RAD_E_STRIDE);
    if (T <= 0 || ty != T || (resid && tr != T) || wrows < n) return CDNA_NO(RAD_E_SHAPE);
    long long dld = 0;
    uint32_t hch = 1;
    if (dyn) {
        if (n % heads) return CDNA_NO(RAD_E_SHAPE);
        long long tdy = 0;
        dld = cdna_rows_pitch(dyn, heads * wid, &tdy);
        if (dld < 0) return CDNA_NO(RAD_E_STRIDE);
        if (tdy != T) return CDNA_NO(RAD_E_SHAPE);
        hch = (uint32_t)(n / heads);
        if (hch % 8 || dld % 4 || !cdna_aligned(dyn->data, 8)) return CDNA_NO(RAD_E_ALIGN);
    }
    if (xld % 8 || yld % 8 || wld % 4 || (resid && rld % 8) || !cdna_aligned(x->data, 16) ||
        !cdna_aligned(y->data, 16) || !cdna_aligned(w->data, 8) || (resid && !cdna_aligned(resid->data, 16)))
        return CDNA_NO(RAD_E_ALIGN);
    const long long N = cdna_numel(cu) - 1;
    if (N <= 0) return CDNA_NO(RAD_E_SHAPE);

    ScArgs A{};
    if (cs && cs->data) {
        if (cs->rank != 3 || cs->shape[1] < n || cs->shape[2] < 3) return CDNA_NO(RAD_E_SHAPE);
        A.cs = (uint16_t*)cs->data;
        A.cs_slot = cs->stride[0]; A.cs_ch = cs->stride[1]; A.cs_tok = cs->stride[2];
        A.state_len = cs->shape[2];
    }
    A.x = (const uint16_t*)x->data; A.w = (const uint16_t*)w->data; A.cu = (const int32_t*)cu->data;
    A.resid = resid ? (const uint16_t*)resid->data : nullptr;
    A.sidx = cidx ? (const int32_t*)cidx->data : nullptr;
    A.hini = hini ? (const int32_t*)hini->data : nullptr;
    A.nacc = nacc ? (const int32_t*)nacc->data : nullptr;
    A.y = (uint16_t*)y->data; A.dyn = dyn ? (const uint16_t*)dyn->data : nullptr;
    A.n = (uint32_t)n; A.xld = (uint32_t)xld; A.rld = (uint32_t)rld; A.yld = (uint32_t)yld;
    A.wld = (uint32_t)wld; A.dld = (uint32_t)dld; A.hch = hch;
    A.sdiv = sqrtf((float)((dyn ? 2 : 1) * wid + 1));

    const dim3 grid((unsigned)((n / 8 + kScCG - 1) / kScCG), (unsigned)((T + kScBT - 1) / kScBT), (unsigned)N);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    if (dyn) {
        if (resid) CDNA_KLAUNCH(CDNA_KNAME((sconv_w4_kernel<true, true>)), grid, dim3(kScThr), s, A);
        else       CDNA_KLAUNCH(CDNA_KNAME((sconv_w4_kernel<true, false>)), grid, dim3(kScThr), s, A);
    } else {
        if (resid) CDNA_KLAUNCH(CDNA_KNAME((sconv_w4_kernel<false, true>)), grid, dim3(kScThr), s, A);
        else       CDNA_KLAUNCH(CDNA_KNAME((sconv_w4_kernel<false, false>)), grid, dim3(kScThr), s, A);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* ===================================================================== attn_res_mix */

constexpr int kArThr = 256;
constexpr int kArMaxK = 8;     /* depth: n_state + 1 */
constexpr int kArPer = 12;     /* values a thread: n <= 3072 */

struct ArArgs {
    const uint16_t* st; long long st_ps, st_rs;
    const uint16_t* cur; long long cur_rs;
    const uint16_t* add; long long add_rs;
    const void* q; const void* w;
    uint16_t* y; long long y_rs;
    int n, nS, q_bf16, w_bf16;
    float eps;
};

/* The sums of a block's NV values each, all threads ending with the totals. */
template <int NV>
__device__ __forceinline__ void block_sums(float (&v)[NV], float (*red)[NV])
{
    const int lane = (int)threadIdx.x & 63, wv = (int)threadIdx.x >> 6;
#pragma unroll
    for (int i = 0; i < NV; ++i) v[i] = wave_sum(v[i]);
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < NV; ++i) red[wv][i] = v[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NV; ++i) v[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
}

template <int K, bool ADD, bool QB>
__global__ void __launch_bounds__(kArThr) attn_res_mix_kernel(ArArgs A)
{
    __shared__ float red1[kArThr / 64][2 * K];
    __shared__ float red2[kArThr / 64][1];
    const int t = (int)blockIdx.x, tid = (int)threadIdx.x;
    float v[K][kArPer], qv[kArPer];
    /* every load unconditional at a clamped column (a guarded load is a branch the compiler
     * waits out), the columns past n zeroed after */
    const uint16_t* stt = A.st + (long long)t * A.st_rs;
    const uint16_t* crt = A.cur + (long long)t * A.cur_rs;
    const uint16_t* adt = ADD ? A.add + (long long)t * A.add_rs : nullptr;
#pragma unroll
    for (int j = 0; j < kArPer; ++j) {
        const int c = min(tid + kArThr * j, A.n - 1);
        qv[j] = QB ? bf16_to_f32(((const uint16_t*)A.q)[c]) : ((const float*)A.q)[c];
#pragma unroll
        for (int i = 0; i < K - 1; ++i) v[i][j] = bf16_to_f32(stt[i * A.st_ps + c]);
        float x = bf16_to_f32(crt[c]);
        if constexpr (ADD) x += bf16_to_f32(adt[c]);
        v[K - 1][j] = x;
    }
#pragma unroll
    for (int j = 0; j < kArPer; ++j)
        if (tid + kArThr * j >= A.n) {
            qv[j] = 0.0f;
#pragma unroll
            for (int i = 0; i < K; ++i) v[i][j] = 0.0f;
        }
    float s[2 * K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        float ss = 0.0f, d = 0.0f;
#pragma unroll
        for (int j = 0; j < kArPer; ++j) { ss += v[i][j] * v[i][j]; d += v[i][j] * qv[j]; }
        s[i] = ss;
        s[K + i] = d;
    }
    block_sums<2 * K>(s, red1);
    const float inv_sqrt_n = 1.0f / sqrtf((float)A.n);
    float r[K], p[K], mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < K; ++i) {
        r[i] = 1.0f / sqrtf(s[i] / (float)A.n + A.eps);
        p[i] = s[K + i] * r[i] * inv_sqrt_n;
        mx = fmaxf(mx, p[i]);
    }
    float den = 0.0f;
#pragma unroll
    for (int i = 0; i < K; ++i) { p[i] = expf(p[i] - mx); den += p[i]; }
    float m[kArPer];
#pragma unroll
    for (int j = 0; j < kArPer; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < K; ++i) acc += (p[i] / den) * (v[i][j] * r[i]);
        m[j] = acc;
    }
    float g = 1.0f;
    if (A.w) {
        float s2[1] = { 0.0f };
#pragma unroll
        for (int j = 0; j < kArPer; ++j) s2[0] += m[j] * m[j];
        block_sums<1>(s2, red2);
        g = 1.0f / sqrtf(s2[0] / (float)A.n + A.eps);
    }
#pragma unroll
    for (int j = 0; j < kArPer; ++j) {
        const int c = tid + kArThr * j;
        if (c >= A.n) continue;
        float o = m[j];
        if (A.w) o = o * g * (A.w_bf16 ? bf16_to_f32(((const uint16_t*)A.w)[c]) : ((const float*)A.w)[c]);
        A.y[t * A.y_rs + c] = f32_to_bf16(o);
    }
}

}  /* namespace */

extern "C" int cdna_rad_sconv_res(const RadArgs* a, RadStream s) { return sconv_launch(a, s, false); }
extern "C" int cdna_rad_sconv_res_add(const RadArgs* a, RadStream s) { return sconv_launch(a, s, true); }

/* attn_res_mix at one query: operands states [n_state, rows, n], cur, [addend], query, [w], y. */
extern "C" int cdna_rad_attn_res_mix(const RadArgs* a, RadStream stream)
{
    const RadTensor* st = cdna_opt(a, 0);
    const RadTensor* cur = cdna_opt(a, 1);
    const RadTensor* add = cdna_opt(a, 2);
    const RadTensor* q = cdna_opt(a, 3);
    const RadTensor* w = cdna_opt(a, 4);
    const RadTensor* y = cdna_opt(a, 5);
    if (!cur || !q || !y) return CDNA_NO(RAD_E_INVAL);
    const long long n = cdna_geti_or(a, "n", 0), nS = cdna_geti_or(a, "n_state", -1);
    const long long nQ = cdna_geti_or(a, "n_query", 0), mcap = cdna_geti_or(a, "M", 0);
    if (nQ != 1 || n <= 0 || n > (long long)kArThr * kArPer || nS < 0 || nS + 1 > kArMaxK)
        return CDNA_NO(RAD_E_SHAPE);
    if (cur->dtype != RAD_BF16 || y->dtype != RAD_BF16 || (add && add->dtype != RAD_BF16) ||
        (st && nS > 0 && st->dtype != RAD_BF16) || (q->dtype != RAD_F32 && q->dtype != RAD_BF16) ||
        (w && w->dtype != RAD_F32 && w->dtype != RAD_BF16))
        return CDNA_NO(RAD_E_DTYPE);
    long long M = 0, ma = 0;
    const long long cur_rs = cdna_rows_pitch(cur, n, &M);
    if (cur_rs < 0 || M <= 0) return CDNA_NO(RAD_E_STRIDE);
    if (mcap > 0 && mcap < M) M = mcap;
    const long long add_rs = add ? cdna_rows_pitch(add, n, &ma) : 0;
    if (add && (add_rs < 0 || ma < M)) return CDNA_NO(RAD_E_SHAPE);
    if (nS > 0 && (!st || !st->data || st->rank != 3 || st->shape[2] != n || st->shape[1] < M ||
                   st->shape[0] < nS || st->stride[2] != 1))
        return CDNA_NO(RAD_E_SHAPE);
    if (y->stride[y->rank - 1] != 1 || (y->rank == 3 ? y->shape[0] != 1 || y->shape[1] < M || y->shape[2] != n
                                                     : y->rank != 2 || y->shape[0] < M || y->shape[1] != n))
        return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(q) < n || (w && cdna_numel(w) < n) || q->stride[q->rank - 1] != 1 ||
        (w && w->stride[w->rank - 1] != 1))
        return CDNA_NO(RAD_E_SHAPE);

    ArArgs A{};
    A.st = nS > 0 ? (const uint16_t*)st->data : nullptr;
    A.st_ps = nS > 0 ? st->stride[0] : 0; A.st_rs = nS > 0 ? st->stride[1] : 0;
    A.cur = (const uint16_t*)cur->data; A.cur_rs = cur_rs;
    A.add = add ? (const uint16_t*)add->data : nullptr; A.add_rs = add_rs;
    A.q = q->data; A.q_bf16 = q->dtype == RAD_BF16;
    A.w = w ? w->data : nullptr; A.w_bf16 = w && w->dtype == RAD_BF16;
    A.y = (uint16_t*)y->data; A.y_rs = y->stride[y->rank - 2];
    A.n = (int)n; A.nS = (int)nS;
    A.eps = (float)cdna_getf_or(a, "eps", 1e-6);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)M);
#define AR_L(KV, AD, QV) CDNA_KLAUNCH(CDNA_KNAME((attn_res_mix_kernel<KV, AD, QV>)), grid, dim3(kArThr), s, A)
#define AR_K(KV) case KV:                                                                       \
        if (A.add) { if (A.q_bf16) AR_L(KV, true, true); else AR_L(KV, true, false); }           \
        else       { if (A.q_bf16) AR_L(KV, false, true); else AR_L(KV, false, false); }         \
        break;
    switch ((int)nS + 1) {
        AR_K(1) AR_K(2) AR_K(3) AR_K(4) AR_K(5) AR_K(6) AR_K(7) AR_K(8)
        default: return CDNA_NO(RAD_E_SHAPE);
    }
#undef AR_K
#undef AR_L
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
