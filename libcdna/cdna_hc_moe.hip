/* cdna_hc_moe.hip -- Qwen4's wide residual stream and MoE routing glue, and the QSA block scores,
 * for AMD CDNA1 (gfx908, Instinct MI100, Wave64).
 *
 *   hc_enter     h[r, s, :] = x[r, :] for each of the hc streams
 *   hc_write     h[r, s, :] += inj[r, s] * y[r, :]                   (in place)
 *   moe_scatter  stable counting sort of the (token, slot) pairs by expert
 *   moe_gather   y[t] = sum over slots j ascending of w[t, j] * y_expert[inv(t, j)], plus the
 *                shared expert's sigmoid-gated row when given
 *   qsa_score    score[m, b] = sum over heads of relu(q[m, h] . bk[bt[seq(m), b]]) / sqrt(n)
 *
 * The arithmetic follows libref (ref_hc.cpp, ref_moe.cpp, ref_qsa.cpp): f32 accumulation, every
 * store rounded where the reference rounds it.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "cdna_plugin.h"
#include "cdna_router_sel.h"
#include "cdna_common.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f)
{
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

/* ------------------------------------------------------------------ hc_enter / hc_write */

__global__ void __launch_bounds__(256)
hc_enter_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ h, int n, int hc,
                long long xrow, long long hrow)
{
    const int r = (int)blockIdx.y;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const uint16_t v = x[(long long)r * xrow + i];
    for (int c = 0; c < hc; ++c) h[(long long)r * hrow + (long long)c * n + i] = v;
}

__global__ void __launch_bounds__(256)
hc_write_kernel(const uint16_t* __restrict__ y, const uint16_t* __restrict__ inj,
                uint16_t* __restrict__ h, int n, int hc, long long yrow, long long irow,
                long long hrow)
{
    const int r = (int)blockIdx.y;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float yv = bf(y[(long long)r * yrow + i]);
    for (int c = 0; c < hc; ++c) {
        uint16_t* p = h + (long long)r * hrow + (long long)c * n + i;
        const float g = bf(inj[(long long)r * irow + c]);
        *p = f32_to_bf16_rne(bf(*p) + g * yv);
    }
}

/* The common shape checks: rows of h are hc * n wide. */
int hc_shape(const RadArgs* a, const RadTensor* h, const RadTensor* lead, long long* rows,
             long long* n, long long* hc, long long* hrow, long long* lrow)
{
    *n  = cdna_geti_or(a, "n", 0);
    *hc = cdna_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < 2 || *n > (1 << 20)) return CDNA_NO(RAD_E_SHAPE);
    *lrow = cdna_rows_pitch(lead, *n, rows);
    if (*lrow < *n || *rows <= 0) return CDNA_NO(RAD_E_STRIDE);
    long long hrows = 0;
    *hrow = cdna_rows_pitch(h, *hc * *n, &hrows);
    if (*hrow < *hc * *n || hrows < *rows) return CDNA_NO(RAD_E_STRIDE);
    if (*rows > 65535) return CDNA_NO(RAD_E_SHAPE);
    return RAD_OK;
}

/* ------------------------------------------------------------------ moe_scatter
 *
 * One block of 1024 threads (16 waves). A histogram pass gives the offsets; then the slots go
 * out in tiles of 1024, ascending: a slot's place is its expert's offset, plus the slots of that
 * expert in earlier tiles, earlier waves of this tile and earlier lanes of its wave. That keeps
 * the reference's stable order without a serial walk. */
constexpr int kScatThreads = 1024;
constexpr int kScatWaves   = kScatThreads / 64;
constexpr int kScatMaxE    = 512;

__device__ __forceinline__ void scatter_body(const int32_t* __restrict__ ids, int32_t* __restrict__ sorted,
                                             int32_t* __restrict__ off, int32_t* __restrict__ cnt,
                                             int T, int ne, int base,
                                             int32_t* __restrict__ inv = nullptr)
{
    __shared__ int s_cnt[kScatMaxE];
    __shared__ int s_cur[kScatMaxE];
    __shared__ int s_w[kScatWaves][kScatMaxE];
    const int tid = (int)threadIdx.x, lane = tid & 63, wv = tid >> 6;
    for (int e = tid; e < ne; e += kScatThreads) s_cnt[e] = 0;
    __syncthreads();
    for (int i = tid; i < T; i += kScatThreads) {
        const int e = ids[i] - base;
        if (e >= 0 && e < ne) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    /* The exclusive scan, wave 0: a lane sums its kScatMaxE / 64 consecutive experts, the wave
     * scans the sums, and each lane writes its experts' offsets. */
    __shared__ int s_tot;
    if (wv == 0) {
        constexpr int PER = kScatMaxE / 64;
        int c[PER], sum = 0;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane * PER + j;
            c[j] = e < ne ? s_cnt[e] : 0;
            sum += c[j];
        }
        int inc = sum;
#pragma unroll
        for (int o = 1; o < 64; o <<= 1) {
            const int t = __shfl_up(inc, o);
            if (lane >= o) inc += t;
        }
        int run = inc - sum;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane * PER + j;
            if (e < ne) { off[e] = run; cnt[e] = c[j]; s_cur[e] = run; }
            run += c[j];
        }
        if (lane == 63) { off[ne] = inc; s_tot = inc; }
    }
    __syncthreads();
    const int run = s_tot;
    for (int i = run + tid; i < T; i += kScatThreads) sorted[i] = -1;

    for (int t0 = 0; t0 < T; t0 += kScatThreads) {
        for (int j = tid; j < kScatWaves * ne; j += kScatThreads) s_w[j / ne][j % ne] = 0;
        __syncthreads();
        const int i = t0 + tid;
        int e = -1;
        if (i < T) {
            e = ids[i] - base;
            if (e < 0 || e >= ne) e = -1;
        }
        /* Earlier lanes of this wave with the same expert: the lanes agreeing on every bit of e. */
        unsigned long long same = ~0ull;
#pragma unroll
        for (int b = 0; b < 10; ++b) {   /* e in -1 .. kScatMaxE - 1 */
            const unsigned long long m = __ballot((e >> b) & 1);
            same &= ((e >> b) & 1) ? m : ~m;
        }
        const int before = __popcll(same & ((1ull << lane) - 1ull));
        if (e >= 0) atomicAdd(&s_w[wv][e], 1);
        __syncthreads();
        /* Per expert, the waves' counts become exclusive prefixes, and the cursor advances. */
        for (int x = tid; x < ne; x += kScatThreads) {
            int acc = s_cur[x];
            for (int w = 0; w < kScatWaves; ++w) {
                const int c = s_w[w][x];
                s_w[w][x] = acc;
                acc += c;
            }
            s_cur[x] = acc;
        }
        __syncthreads();
        if (e >= 0) sorted[s_w[wv][e] + before] = i;
        if (inv && i < T) inv[i] = e >= 0 ? s_w[wv][e] + before : -1;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kScatThreads)
moe_scatter_kernel(const int32_t* __restrict__ ids, int32_t* __restrict__ sorted,
                   int32_t* __restrict__ off, int32_t* __restrict__ cnt, int T, int ne, int base)
{
    scatter_body(ids, sorted, off, cnt, T, ne, base);
}

/* ------------------------------------------------------------------ moe_gather */

__global__ void moe_inv_kernel(const int32_t* __restrict__ sorted, int32_t* __restrict__ inv, int T)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= T) return;
    const int f = sorted[i];
    if (f >= 0 && f < T) inv[f] = i;
}

template <bool EW_F32>
__global__ void __launch_bounds__(256)
moe_gather_kernel(const uint16_t* __restrict__ ye, long long ye_ld, const void* __restrict__ ew,
                  const int32_t* __restrict__ inv, const uint16_t* __restrict__ sh,
                  long long sh_ld, const uint16_t* __restrict__ sg, long long sg_ld, int sig,
                  uint16_t* __restrict__ Y, long long y_ld, int n, int top_k)
{
    const int t = (int)blockIdx.y;
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n) return;
    float acc = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        const int i = inv[(long long)t * top_k + j];
        if (i < 0) continue;
        const float w = EW_F32 ? ((const float*)ew)[(long long)t * top_k + j]
                               : bf(((const uint16_t*)ew)[(long long)t * top_k + j]);
        acc = fmaf(w, bf(ye[(long long)i * ye_ld + c]), acc);
    }
    uint16_t out = f32_to_bf16_rne(acc);
    if (sh) {
        const float v0 = bf(sg[(long long)t * sg_ld]);
        const float gate = sig ? 1.0f / (1.0f + expf(-v0)) : v0;
        const float s = bf(f32_to_bf16_rne(bf(sh[(long long)t * sh_ld + c]) * gate));
        out = f32_to_bf16_rne(s + bf(out));
    }
    Y[(long long)t * y_ld + c] = out;
}

/* ------------------------------------------------------------------ qsa_score
 *
 * A tile is 32 query rows by 64 blocks, 256 threads: a thread takes 2 rows and 4 blocks (16
 * apart, so the K rows it reads sit in different LDS banks), all heads. Q's rows and the tile's
 * 64 block keys sit in LDS as bf16 pairs, rows padded by one word. When every live row of the tile
 * belongs to one sequence the block keys are staged once; otherwise each row reads its own
 * sequence's keys from memory (only tiles straddling a sequence boundary). */
constexpr int kQsRows = 32, kQsBlocks = 64, kQsMaxHN = 512;

__device__ __forceinline__ int seq_of(const int32_t* cu, int nseq, int m)
{
    int lo = 0, hi = nseq;                      /* cu[s] <= m < cu[s + 1] */
    if (m < cu[0] || m >= cu[nseq]) return -1;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= m) lo = mid; else hi = mid;
    }
    return lo;
}

__global__ void __launch_bounds__(256)
qsa_score_kernel(const uint16_t* __restrict__ q, long long q_ld, const uint16_t* __restrict__ bk,
                 long long bk_ld, const int32_t* __restrict__ bt, long long bt_ld,
                 const int32_t* __restrict__ cu, const int32_t* __restrict__ nc,
                 float* __restrict__ o, long long o_ld, int M, int nb, int nseq, int n, int heads,
                 float rn)
{
    __shared__ uint32_t sQ[kQsRows * (kQsMaxHN / 2 + 1)];
    __shared__ uint32_t sK[kQsBlocks * (64 + 1)];
    __shared__ int s_seq[kQsRows];
    __shared__ int s_uni;
    const int tid = (int)threadIdx.x;
    const int m0 = (int)blockIdx.y * kQsRows, b0 = (int)blockIdx.x * kQsBlocks;
    const int qw = heads * n / 2 + 1;           /* sQ row pitch, words */
    const int kw = n / 2 + 1;                   /* sK row pitch, words (n <= 128) */

    if (tid < kQsRows) s_seq[tid] = (m0 + tid < M) ? seq_of(cu, nseq, m0 + tid) : -1;
    __syncthreads();
    if (tid == 0) {
        int s = -1, uni = 1;
        for (int r = 0; r < kQsRows; ++r) {
            const int sr = s_seq[r];
            if (sr < 0) continue;
            if (s < 0) s = sr;
            else if (sr != s) uni = 0;
        }
        s_uni = uni ? s : -2;                   /* -1: no live row; -2: several sequences */
    }
    /* Q rows. */
    for (int j = tid; j < kQsRows * (heads * n / 2); j += 256) {
        const int r = j / (heads * n / 2), w = j % (heads * n / 2);
        uint32_t v = 0;
        if (m0 + r < M) v = *(const uint32_t*)(q + (long long)(m0 + r) * q_ld + 2 * w);
        sQ[r * qw + w] = v;
    }
    __syncthreads();
    const int uni = s_uni;
    if (uni == -1) return;
    if (uni >= 0) {
        const int nbs = min(nc[uni], nb);
        if (b0 >= nbs) return;
        for (int j = tid; j < kQsBlocks * (n / 2); j += 256) {
            const int bb = j / (n / 2), w = j % (n / 2);
            uint32_t v = 0;
            if (b0 + bb < nbs) {
                const int pg = bt[(long long)uni * bt_ld + b0 + bb];
                if (pg >= 0) v = *(const uint32_t*)(bk + (long long)pg * bk_ld + 2 * w);
            }
            sK[bb * kw + w] = v;
        }
        __syncthreads();
    }

    const int rg = tid >> 4, bg = tid & 15;
    float sum[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) sum[a][b] = 0.0f;
    if (uni >= 0) {
        for (int hh = 0; hh < heads; ++hh) {
            float d[2][4];
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) d[a][b] = 0.0f;
            for (int w = 0; w < n / 2; ++w) {
                float qa[2][2], ka[4][2];
#pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const uint32_t v = sQ[(2 * rg + a) * qw + hh * (n / 2) + w];
                    qa[a][0] = __uint_as_float(v << 16);
                    qa[a][1] = __uint_as_float(v & 0xffff0000u);
                }
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t v = sK[(bg + 16 * b) * kw + w];
                    ka[b][0] = __uint_as_float(v << 16);
                    ka[b][1] = __uint_as_float(v & 0xffff0000u);
                }
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int b = 0; b < 4; ++b)
                        d[a][b] = fmaf(qa[a][1], ka[b][1], fmaf(qa[a][0], ka[b][0], d[a][b]));
            }
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) sum[a][b] += fmaxf(d[a][b], 0.0f);
        }
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int r = 2 * rg + a, m = m0 + r;
        const int s = s_seq[r];
        if (s < 0) continue;
        const int nbs = min(nc[s], nb);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int blk = b0 + bg + 16 * b;
            if (blk >= nbs) continue;
            const int pg = bt[(long long)s * bt_ld + blk];
            float v;
            if (pg < 0) {
                v = -INFINITY;
            } else if (uni >= 0) {
                v = sum[a][b] / rn;
            } else {
                float acc = 0.0f;
                const uint16_t* kr = bk + (long long)pg * bk_ld;
                for (int hh = 0; hh < heads; ++hh) {
                    float dd = 0.0f;
                    for (int w = 0; w < n / 2; ++w) {
                        const uint32_t qv = sQ[r * qw + hh * (n / 2) + w];
                        const uint32_t kv = *(const uint32_t*)(kr + 2 * w);
                        dd = fmaf(__uint_as_float(qv << 16), __uint_as_float(kv << 16), dd);
                        dd = fmaf(__uint_as_float(qv & 0xffff0000u), __uint_as_float(kv & 0xffff0000u), dd);
                    }
                    acc += fmaxf(dd, 0.0f);
                }
                v = acc / rn;
            }
            o[(long long)m * o_ld + blk] = v;
        }
    }
}


/* ------------------------------------------------------------------ small-N bf16 GEMV
 *
 * y[m, n] = bf16(x[m, :] . w[n, :]) for the router (N = n_expert) and the shared expert's gate
 * (N = 1). A wave owns one n and up to 64 rows (blockIdx.y), lanes taking 8 columns at a time. */
constexpr int kGvRows = 64;

__global__ void __launch_bounds__(256)
gemv_bf16_kernel(const uint16_t* __restrict__ x, long long ldx, const uint16_t* __restrict__ w,
                 long long ldw, uint16_t* __restrict__ y, long long ldy, int M, int N, int K)
{
    const int lane = (int)threadIdx.x & 63;
    const int n = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    if (n >= N) return;
    const int m0 = (int)blockIdx.y * kGvRows, m1 = min(M, m0 + kGvRows);
    const uint16_t* wr = w + (long long)n * ldw;
    for (int m = m0; m < m1; ++m) {
        const uint16_t* xr = x + (long long)m * ldx;
        float acc = 0.0f;
        for (int k = lane * 8; k < K; k += 512) {
            const uint4 a = *(const uint4*)(xr + k), b = *(const uint4*)(wr + k);
            const uint32_t aw[4] = { a.x, a.y, a.z, a.w }, bw[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(__uint_as_float(aw[j] << 16), __uint_as_float(bw[j] << 16), acc);
                acc = fmaf(__uint_as_float(aw[j] & 0xffff0000u), __uint_as_float(bw[j] & 0xffff0000u), acc);
            }
        }
        acc = wave_sum(acc);
        if (lane == 0) y[(long long)m * ldy + n] = f32_to_bf16_rne(acc);
    }
}

int launch_gemv_bf16(const uint16_t* x, long long ldx, const uint16_t* w, long long ldw,
                     uint16_t* y, long long ldy, long long M, long long N, long long K,
                     hipStream_t s)
{
    if (M <= 0 || N <= 0 || K <= 0 || K % 8 || ldx % 8 || ldw % 8 ||
        !cdna_aligned(x, 16) || !cdna_aligned(w, 16))
        return RAD_E_SHAPE;
    const dim3 g((unsigned)((N + 3) / 4), (unsigned)((M + kGvRows - 1) / kGvRows));
    CDNA_KLAUNCH(gemv_bf16_kernel, g, dim3(256), s, x, ldx, w, ldw, y, ldy, (int)M, (int)N, (int)K);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ router_topk
 *
 * One wave a row: softmax over the n_expert logits, the top_k in (value desc, id asc) order --
 * libref's topk_next -- their probabilities stored as bf16, then (norm) each stored weight times
 * 1 / (the sum of the unrounded probabilities), stored again. */
constexpr int kRtMaxE = 512;

/* The selection on u32 keys: the logits are bf16, so (order-preserving map of the bf16 bits, -0 as
 * +0) << 16 | (0xffff - id) orders exactly as (value desc, id asc); 0 marks a taken lane, a NaN or
 * a pad. A round is then a u32 max (in-row DPP and swizzle, four readlanes, a scalar max) and the
 * winner known to every lane as a scalar: ~25 instructions, where the (float, id) butterfly with
 * its branches was ~300 and 1.5 us a round on the single wave a decode row has. */
__device__ __forceinline__ uint32_t rt_key(uint16_t b, int e)
{
    if ((b & 0x7fffu) > 0x7f80u) return 0u;                 /* NaN */
    if (b == 0x8000u) b = 0;                                /* -0 ties +0 */
    const uint32_t o = (b & 0x8000u) ? (uint32_t)(~b & 0xffffu) : (uint32_t)(b | 0x8000u);
    return (o << 16) | (uint32_t)(0xffff - e);
}

template <int PER>
__device__ __forceinline__ void rt_row(const uint16_t* __restrict__ lg, long long ldl,
                                       int32_t* __restrict__ ids, uint16_t* __restrict__ w, int m,
                                       int ne, int k, int norm, int lane)
{
    float v[PER];
    uint32_t key[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = j * 64 + lane;
        const uint16_t b = lg[(long long)m * ldl + (e < ne ? e : ne - 1)];
        v[j] = e < ne ? bf(b) : -INFINITY;
        key[j] = e < ne ? rt_key(b, e) : 0u;
        mx = fmaxf(mx, v[j]);
    }
    mx = wave_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j)
        if (j * 64 + lane < ne) sum += expf(v[j] - mx);
    sum = wave_sum(sum);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    float wsum = 0.0f;
    int kept = 0, my_id = 0;
    float my_p = 0.0f;
    for (int r = 0; r < k && r < 32; ++r) {
        uint32_t b = key[0];
#pragma unroll
        for (int j = 1; j < PER; ++j) b = max(b, key[j]);
        b = max(b, cdna_xor_lane_u32<1>(b));
        b = max(b, cdna_xor_lane_u32<2>(b));
        b = max(b, cdna_xor_lane_u32<4>(b));
        b = max(b, cdna_xor_lane_u32<8>(b));
        const uint32_t best = max(max((uint32_t)__builtin_amdgcn_readlane((int)b, 0),
                                      (uint32_t)__builtin_amdgcn_readlane((int)b, 16)),
                                  max((uint32_t)__builtin_amdgcn_readlane((int)b, 32),
                                      (uint32_t)__builtin_amdgcn_readlane((int)b, 48)));
        if (best == 0u) break;
        const int bi = 0xffff - (int)(best & 0xffffu);
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (key[j] == best) key[j] = 0u;
        const uint16_t o = (uint16_t)(best >> 16);
        const uint16_t bb = (o & 0x8000u) ? (uint16_t)(o & 0x7fffu) : (uint16_t)(~o & 0xffffu);
        const float p = expf(bf(bb) - mx) * inv;
        wsum += p;
        if (lane == r) { my_id = bi; my_p = p; }
        ++kept;
    }
    if (lane < kept) {
        ids[(long long)m * k + lane] = my_id;
        w[(long long)m * k + lane] = f32_to_bf16_rne(my_p);
        if (norm && wsum > 0.0f)
            w[(long long)m * k + lane] = f32_to_bf16_rne(bf(f32_to_bf16_rne(my_p)) * (1.0f / wsum));
    }
}

template <int PER>
__global__ void __launch_bounds__(256)
router_topk_kernel(const uint16_t* __restrict__ lg, long long ldl, int32_t* __restrict__ ids,
                   uint16_t* __restrict__ w, int M, int ne, int k, int norm)
{
    const int m = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 6);
    if (m < M) rt_row<PER>(lg, ldl, ids, w, m, ne, k, norm, (int)threadIdx.x & 63);
}

/* Decode and verify (M <= 16 rows): the selection, a wave a row, and the sort in one block, the
 * sort reading the ids the selection stored (as moe_scatter_kernel would, one launch later). */
template <int PER>
__global__ void __launch_bounds__(kScatThreads)
router_topk_scatter_kernel(const uint16_t* __restrict__ lg, long long ldl, int32_t* __restrict__ ids,
                           uint16_t* __restrict__ w, int M, int ne, int k, int norm,
                           int32_t* __restrict__ sorted, int32_t* __restrict__ off,
                           int32_t* __restrict__ cnt, int nl, int base)
{
    const int m = (int)threadIdx.x >> 6;
    if (m < M) rt_row<PER>(lg, ldl, ids, w, m, ne, k, norm, (int)threadIdx.x & 63);
    __syncthreads();
    scatter_body(ids, sorted, off, cnt, M * k, nl, base);
}

/* router_sigmoid_topk_scatter: the Wave64 sigmoid selection a wave a row (rows striding by the
 * block's 16 waves), then the sort over the ids just stored, `inverse` and the shared gate's fill of
 * 1 when bound. The ids are read back by the same block after the barrier, as
 * router_topk_scatter_kernel does. */
__global__ void __launch_bounds__(kScatThreads)
router_sig_scatter_kernel(const float* __restrict__ lg, const float* __restrict__ bias,
                          int32_t* __restrict__ ids, float* __restrict__ w, long long lp,
                          long long bp, long long wp, int M, int ne, int k, int norm, float factor,
                          int32_t* __restrict__ sorted, int32_t* __restrict__ off,
                          int32_t* __restrict__ cnt, int32_t* __restrict__ inv,
                          uint16_t* __restrict__ gate, long long gp, int nl, int base)
{
    const int lane = (int)threadIdx.x & 63, wv = (int)threadIdx.x >> 6;
    for (int r = wv; r < M; r += kScatWaves)
        cdna_rsel::sig_select_row(lg, bias, ids, w, lp, bp, k, wp, r, ne, k, norm, factor, lane);
    if (gate)
        for (int r = (int)threadIdx.x; r < M; r += kScatThreads) gate[(long long)r * gp] = 0x3f80;
    __syncthreads();
    scatter_body(ids, sorted, off, cnt, M * k, nl, base, inv);
}

}  // namespace

/* ================================================================== launchers */

namespace {
/* The selection + sort over f32 logits [M, ne] already in place. ids [M, k] contiguous. */
int launch_sig_scatter(const RadArgs* a, const RadTensor& lg, const RadTensor* bias,
                       const RadTensor& ids, const RadTensor& w, const RadTensor& sorted,
                       const RadTensor& off, const RadTensor& cnt, const RadTensor* gate,
                       const RadTensor* inv, hipStream_t s)
{
    const long long ne = cdna_geti_or(a, "n_expert", 0), k = cdna_geti_or(a, "top_k", 0);
    const long long nl = cdna_geti_or(a, "n_local", ne), base = cdna_geti_or(a, "expert_base", 0);
    const float factor = (float)cdna_getf_or(a, "route_scale", 0);
    const char* prot = cdna_gets(a, "protect");
    if (prot && prot[0]) return CDNA_NO(RAD_E_UNSUPPORTED);
    if (lg.dtype != RAD_F32 || ids.dtype != RAD_I32 || w.dtype != RAD_F32 ||
        sorted.dtype != RAD_I32 || off.dtype != RAD_I32 || cnt.dtype != RAD_I32 ||
        (bias && bias->dtype != RAD_F32) || (inv && inv->dtype != RAD_I32) ||
        (gate && gate->dtype != RAD_BF16))
        return CDNA_NO(RAD_E_DTYPE);
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || nl < 1 || nl > ne || base < 0 ||
        base + nl > ne || !std::isfinite(factor) || factor <= 0 || lg.rank != 2 || ids.rank != 2 ||
        w.rank != 2 || lg.shape[1] != ne || lg.stride[1] != 1 || lg.stride[0] < ne)
        return CDNA_NO(RAD_E_SHAPE);
    const long long M = lg.shape[0];
    if (M < 1 || M * k > (1LL << 20) || ids.shape[0] != M || w.shape[0] != M || ids.shape[1] != k ||
        w.shape[1] != k || ids.stride[1] != 1 || ids.stride[0] != k || w.stride[1] != 1 ||
        w.stride[0] < k || (bias && (bias->rank != 1 || bias->shape[0] != ne || bias->stride[0] < 1)))
        return CDNA_NO(RAD_E_SHAPE);
    const long long T = M * k;
    if (!cdna_contig(&sorted) || !cdna_contig(&off) || !cdna_contig(&cnt) ||
        cdna_numel(&sorted) < T || cdna_numel(&off) < nl + 1 || cdna_numel(&cnt) < nl ||
        (inv && (!cdna_contig(inv) || cdna_numel(inv) < T)))
        return CDNA_NO(RAD_E_SHAPE);
    long long gp = 0, grows = 0;
    if (gate) { gp = cdna_rows_pitch(gate, 1, &grows); if (gp < 1 || grows < M) return CDNA_NO(RAD_E_SHAPE); }
    CDNA_KLAUNCH(CDNA_KNAME(router_sig_scatter_kernel), dim3(1), dim3(kScatThreads), s,
                 (const float*)lg.data, bias ? (const float*)bias->data : nullptr,
                 (int32_t*)ids.data, (float*)w.data, (long long)lg.stride[0],
                 bias ? (long long)bias->stride[0] : 0LL, (long long)w.stride[0], (int)M, (int)ne,
                 (int)k, (int)(cdna_geti_or(a, "norm", 0) != 0), factor, (int32_t*)sorted.data,
                 (int32_t*)off.data, (int32_t*)cnt.data, inv ? (int32_t*)inv->data : nullptr,
                 gate ? (uint16_t*)gate->data : nullptr, gp, (int)nl, (int)base);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
}  // namespace

/* logits bias -> ids weights sorted_tok expert_offset expert_count [gate] [inverse] */
extern "C" int cdna_rad_router_sigmoid_topk_scatter(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 7) return CDNA_NO(RAD_E_INVAL);
    for (int i = 0; i < 7; ++i) if (!a->t[i].data) return CDNA_NO(RAD_E_INVAL);
    return launch_sig_scatter(a, a->t[0], &a->t[1], a->t[2], a->t[3], a->t[4], a->t[5], a->t[6],
                              cdna_opt(a, 7), cdna_opt(a, 8), (hipStream_t)(uintptr_t)s);
}

/* a b [bias] -> logits ids weights sorted_tok expert_offset expert_count [inverse]: the f32 router
 * GEMM (cdna_rad_gemm_nt_f32, 16 rows a launch) and then the fused selection + sort. */
extern "C" int cdna_rad_router_sigmoid_gemm_topk_scatter(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 9) return CDNA_NO(RAD_E_INVAL);
    for (int i : {0, 1, 3, 4, 5, 6, 7, 8}) if (!a->t[i].data) return CDNA_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &lg = a->t[3];
    const long long ne = cdna_geti_or(a, "n_expert", 0), K = cdna_geti_or(a, "K", 0);
    if (x.rank != 2 || lg.rank != 2 || x.shape[0] != lg.shape[0] || x.shape[0] < 1 || ne < 1 || K < 1)
        return CDNA_NO(RAD_E_SHAPE);
    const RadParam gp[] = { RAD_INT("N", ne), RAD_INT("K", K),
                            RAD_STR("w_dtype", a->t[1].dtype == RAD_BF16 ? "bf16" : "f32") };
    for (long long r0 = 0; r0 < x.shape[0]; r0 += 16) {
        RadTensor t3[3] = { x, a->t[1], lg };
        const long long m = x.shape[0] - r0 < 16 ? x.shape[0] - r0 : 16;
        t3[0].data = (char*)x.data + r0 * x.stride[0] * 2;   t3[0].shape[0] = m;
        t3[2].data = (char*)lg.data + r0 * lg.stride[0] * 4; t3[2].shape[0] = m;
        const RadArgs ga{ t3, 3, gp, 3, nullptr, 0, nullptr, a->rank, a->world_size };
        const int rc = cdna_rad_gemm_nt_f32(&ga, s);
        if (rc != RAD_OK) return rc;
    }
    return launch_sig_scatter(a, lg, cdna_opt(a, 2), a->t[4], a->t[5], a->t[6], a->t[7], a->t[8],
                              nullptr, cdna_opt(a, 9), (hipStream_t)(uintptr_t)s);
}

extern "C" int cdna_rad_hc_enter(const RadArgs* a, RadStream s)
{
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* h = cdna_opt(a, 1);
    if (!x || !h || !x->data || !h->data) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || h->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    long long rows, n, hc, hrow, xrow;
    const int rc = hc_shape(a, h, x, &rows, &n, &hc, &hrow, &xrow);
    if (rc != RAD_OK) return rc;
    CDNA_KLAUNCH(hc_enter_kernel, dim3((unsigned)((n + 255) / 256), (unsigned)rows), dim3(256),
                 (hipStream_t)s, (const uint16_t*)x->data, (uint16_t*)h->data, (int)n, (int)hc,
                 xrow, hrow);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_hc_write(const RadArgs* a, RadStream s)
{
    const RadTensor* y   = cdna_opt(a, 0);
    const RadTensor* inj = cdna_opt(a, 1);
    const RadTensor* h   = cdna_opt(a, 2);
    if (!y || !inj || !h || !y->data || !inj->data || !h->data) return CDNA_NO(RAD_E_INVAL);
    if (y->dtype != RAD_BF16 || inj->dtype != RAD_BF16 || h->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    long long rows, n, hc, hrow, yrow;
    const int rc = hc_shape(a, h, y, &rows, &n, &hc, &hrow, &yrow);
    if (rc != RAD_OK) return rc;
    long long irows = 0;
    const long long irow = cdna_rows_pitch(inj, hc, &irows);
    if (irow < hc || irows < rows) return CDNA_NO(RAD_E_STRIDE);
    CDNA_KLAUNCH(hc_write_kernel, dim3((unsigned)((n + 255) / 256), (unsigned)rows), dim3(256),
                 (hipStream_t)s, (const uint16_t*)y->data, (const uint16_t*)inj->data,
                 (uint16_t*)h->data, (int)n, (int)hc, yrow, irow, hrow);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_moe_scatter(const RadArgs* a, RadStream s)
{
    const RadTensor* ids    = cdna_opt(a, 0);
    const RadTensor* sorted = cdna_opt(a, 1);
    const RadTensor* off    = cdna_opt(a, 2);
    const RadTensor* cnt    = cdna_opt(a, 3);
    if (!ids || !sorted || !off || !cnt) return CDNA_NO(RAD_E_INVAL);
    if (ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(ids) || !cdna_contig(sorted) || !cdna_contig(off) || !cdna_contig(cnt))
        return CDNA_NO(RAD_E_STRIDE);
    const char* prot = cdna_gets(a, "protect");
    if (prot && prot[0]) return CDNA_NO(RAD_E_UNSUPPORTED);
    const long long ne = cdna_geti_or(a, "n_expert", 0);
    const long long k  = cdna_geti_or(a, "top_k", 1);
    const long long base = cdna_geti_or(a, "expert_base", 0);
    if (ne <= 0 || ne > kScatMaxE || k <= 0 || base < 0) return CDNA_NO(RAD_E_SHAPE);
    const long long T = cdna_numel(ids) / k * k;
    if (T <= 0 || T > (1LL << 30) || cdna_numel(sorted) < T || cdna_numel(off) < ne + 1 ||
        cdna_numel(cnt) < ne)
        return CDNA_NO(RAD_E_SHAPE);
    CDNA_KLAUNCH(moe_scatter_kernel, dim3(1), dim3(kScatThreads), (hipStream_t)s,
                 (const int32_t*)ids->data, (int32_t*)sorted->data, (int32_t*)off->data,
                 (int32_t*)cnt->data, (int)T, (int)ne, (int)base);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int64_t cdna_rad_moe_gather_scratch(const RadArgs* a)
{
    const long long M = cdna_geti_or(a, "M", 0);
    const long long k = cdna_geti_or(a, "top_k", 1);
    return (M > 0 && k > 0) ? (int64_t)(M * k * 4 + 256) : 0;
}

extern "C" int cdna_rad_moe_gather(const RadArgs* a, RadStream s)
{
    const RadTensor* ye     = cdna_opt(a, 0);
    const RadTensor* ew     = cdna_opt(a, 1);
    const RadTensor* sorted = cdna_opt(a, 2);
    const RadTensor* sh     = cdna_opt(a, 3);
    const RadTensor* sg     = cdna_opt(a, 4);
    const RadTensor* Y      = cdna_opt(a, 5);
    if (sh && !sh->data) sh = nullptr;
    if (sg && !sg->data) sg = nullptr;
    if (!ye || !ew || !sorted || !Y || !ye->data || !ew->data || !sorted->data || !Y->data)
        return CDNA_NO(RAD_E_INVAL);
    if ((sh != nullptr) != (sg != nullptr)) return CDNA_NO(RAD_E_INVAL);
    if (ye->dtype != RAD_BF16 || Y->dtype != RAD_BF16 || sorted->dtype != RAD_I32 ||
        (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32))
        return CDNA_NO(RAD_E_DTYPE);
    if (sh && (sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16)) return CDNA_NO(RAD_E_DTYPE);
    const char* act = cdna_gets(a, "act");
    const bool sig = act && std::strcmp(act, "sigmoid") == 0;
    if (sh && act && !sig && std::strcmp(act, "none") != 0) return CDNA_NO(RAD_E_INVAL);
    const long long n = cdna_geti_or(a, "n", 0);
    const long long k = cdna_geti_or(a, "top_k", 1);
    if (n <= 0 || k <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, yer = 0;
    const long long y_ld = cdna_rows_pitch(Y, n, &M);
    const long long ye_ld = cdna_rows_pitch(ye, n, &yer);
    if (y_ld < n || ye_ld < n || M <= 0 || M > 65535) return CDNA_NO(RAD_E_STRIDE);
    const long long T = M * k;
    if (cdna_numel(sorted) < T || cdna_numel(ew) < T || yer < T || !cdna_contig(sorted) ||
        !cdna_contig(ew))
        return CDNA_NO(RAD_E_SHAPE);
    long long sh_ld = 0, sg_ld = 0;
    if (sh) {
        long long r1 = 0, r2 = 0;
        sh_ld = cdna_rows_pitch(sh, n, &r1);
        sg_ld = cdna_rows_pitch(sg, 1, &r2);
        if (sh_ld < n || sg_ld < 1 || r1 < M || r2 < M) return CDNA_NO(RAD_E_STRIDE);
    }
    if (!a->scratch || a->scratch_bytes < T * 4) return CDNA_NO(RAD_E_SCRATCH);
    int32_t* inv = (int32_t*)a->scratch;
    hipStream_t st = (hipStream_t)s;
    if (hipMemsetAsync(inv, 0xff, (size_t)T * 4, st) != hipSuccess) return CDNA_NO(RAD_E_DEVICE);
    CDNA_KLAUNCH(moe_inv_kernel, dim3((unsigned)((T + 255) / 256)), dim3(256), st,
                 (const int32_t*)sorted->data, inv, (int)T);
    const dim3 g((unsigned)((n + 255) / 256), (unsigned)M);
    if (ew->dtype == RAD_F32)
        CDNA_KLAUNCH(moe_gather_kernel<true>, g, dim3(256), st, (const uint16_t*)ye->data, ye_ld,
                     ew->data, inv, sh ? (const uint16_t*)sh->data : nullptr, sh_ld,
                     sg ? (const uint16_t*)sg->data : nullptr, sg_ld, sig ? 1 : 0,
                     (uint16_t*)Y->data, y_ld, (int)n, (int)k);
    else
        CDNA_KLAUNCH(moe_gather_kernel<false>, g, dim3(256), st, (const uint16_t*)ye->data, ye_ld,
                     ew->data, inv, sh ? (const uint16_t*)sh->data : nullptr, sh_ld,
                     sg ? (const uint16_t*)sg->data : nullptr, sg_ld, sig ? 1 : 0,
                     (uint16_t*)Y->data, y_ld, (int)n, (int)k);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_qsa_score(const RadArgs* a, RadStream s)
{
    const RadTensor* q  = cdna_opt(a, 0);
    const RadTensor* bk = cdna_opt(a, 1);
    const RadTensor* bt = cdna_opt(a, 2);
    const RadTensor* cu = cdna_opt(a, 3);
    const RadTensor* nc = cdna_opt(a, 4);
    const RadTensor* o  = cdna_opt(a, 5);
    if (!q || !bk || !bt || !cu || !nc || !o) return CDNA_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || bk->dtype != RAD_BF16 || bt->dtype != RAD_I32 ||
        cu->dtype != RAD_I32 || nc->dtype != RAD_I32 || o->dtype != RAD_F32)
        return CDNA_NO(RAD_E_DTYPE);
    if (bk->rank < 2 || bt->rank != 2 || o->rank != 2 || cu->rank != 1 || cu->shape[0] < 2)
        return CDNA_NO(RAD_E_SHAPE);
    const long long n = cdna_geti_or(a, "n", 0), heads = cdna_geti_or(a, "heads", 0);
    if (n <= 0 || heads <= 0 || n % 2 || n > 128 || heads * n > kQsMaxHN) return CDNA_NO(RAD_E_SHAPE);
    const long long M = o->shape[0];
    const long long nb = bt->shape[1] < o->shape[1] ? bt->shape[1] : o->shape[1];
    const long long nseq = cu->shape[0] - 1;
    if (M < 1 || nb < 1 || M > 65535 * (long long)kQsRows) return CDNA_NO(RAD_E_SHAPE);
    if (bt->shape[0] < nseq || cdna_numel(nc) < nseq) return CDNA_NO(RAD_E_SHAPE);
    if (bk->shape[0] < 1 || cdna_numel(bk) / bk->shape[0] != n) return CDNA_NO(RAD_E_SHAPE);
    if (bt->stride[1] != 1 || o->stride[1] != 1 || bk->stride[bk->rank - 1] != 1)
        return CDNA_NO(RAD_E_STRIDE);
    long long qrows = 0;
    const long long q_ld = cdna_rows_pitch(q, heads * n, &qrows);
    if (q_ld < heads * n || qrows < M || q_ld % 2 || bk->stride[0] % 2) return CDNA_NO(RAD_E_STRIDE);
    if (!cdna_aligned(q->data, 4) || !cdna_aligned(bk->data, 4)) return CDNA_NO(RAD_E_ALIGN);
    const dim3 g((unsigned)((nb + kQsBlocks - 1) / kQsBlocks), (unsigned)((M + kQsRows - 1) / kQsRows));
    CDNA_KLAUNCH(qsa_score_kernel, g, dim3(256), (hipStream_t)s, (const uint16_t*)q->data, q_ld,
                 (const uint16_t*)bk->data, (long long)bk->stride[0], (const int32_t*)bt->data,
                 (long long)bt->stride[0], (const int32_t*)cu->data, (const int32_t*)nc->data,
                 (float*)o->data, (long long)o->stride[0], (int)M, (int)nb, (int)nseq, (int)n,
                 (int)heads, sqrtf((float)n));
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* gemm_nt at small N over bf16: the shared expert's one-column gate at prefill sizes. */
extern "C" int cdna_rad_gemm_nt_bf16_smalln(const RadArgs* a, RadStream s)
{
    const RadTensor* x = cdna_opt(a, 0);
    const RadTensor* w = cdna_opt(a, 1);
    const RadTensor* y = cdna_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    const long long N = cdna_geti_or(a, "N", 0), K = cdna_geti_or(a, "K", 0);
    if (N <= 0 || K <= 0) return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, xr = 0, wr = 0;
    const long long ldy = cdna_rows_pitch(y, N, &M);
    const long long ldx = cdna_rows_pitch(x, K, &xr);
    const long long ldw = cdna_rows_pitch(w, K, &wr);
    if (ldy < N || ldx < K || ldw < K || xr < M || wr < N || M <= 0) return CDNA_NO(RAD_E_STRIDE);
    const int rc = launch_gemv_bf16((const uint16_t*)x->data, ldx, (const uint16_t*)w->data, ldw,
                                    (uint16_t*)y->data, ldy, M, N, K, (hipStream_t)s);
    return rc == RAD_OK ? RAD_OK : CDNA_NO(rc);
}

/* The router GEMM, the shared gate beside it, the selection and the sort: the launches libref's
 * reference is, in order. */
extern "C" int cdna_rad_router_gemm_topk_scatter(const RadArgs* a, RadStream s)
{
    if (!a || !a->t || a->n_t < 9) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* x      = cdna_opt(a, 0);
    const RadTensor* b      = cdna_opt(a, 1);
    const RadTensor* gb     = cdna_opt(a, 2);
    const RadTensor* lg     = cdna_opt(a, 3);
    const RadTensor* ids    = cdna_opt(a, 4);
    const RadTensor* ew     = cdna_opt(a, 5);
    const RadTensor* sorted = cdna_opt(a, 6);
    const RadTensor* off    = cdna_opt(a, 7);
    const RadTensor* cnt    = cdna_opt(a, 8);
    const RadTensor* gate   = a->n_t > 9 ? cdna_opt(a, 9) : nullptr;
    if (gb && !gb->data) gb = nullptr;
    if (gate && !gate->data) gate = nullptr;
    if (!x || !b || !lg || !ids || !ew || !sorted || !off || !cnt) return CDNA_NO(RAD_E_INVAL);
    if ((gb != nullptr) != (gate != nullptr)) return CDNA_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || b->dtype != RAD_BF16 || lg->dtype != RAD_BF16 ||
        ew->dtype != RAD_BF16 || ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 ||
        off->dtype != RAD_I32 || cnt->dtype != RAD_I32 ||
        (gb && (gb->dtype != RAD_BF16 || gate->dtype != RAD_BF16)))
        return CDNA_NO(RAD_E_DTYPE);
    const char* prot = cdna_gets(a, "protect");
    if (prot && prot[0]) return CDNA_NO(RAD_E_UNSUPPORTED);
    const long long ne = cdna_geti_or(a, "n_expert", 0);
    const long long nl = cdna_geti_or(a, "n_local", ne);
    const long long k  = cdna_geti_or(a, "top_k", 1);
    const long long K  = cdna_geti_or(a, "K", 0);
    const long long base = cdna_geti_or(a, "expert_base", 0);
    const int norm = (int)cdna_geti_or(a, "norm", 0);
    if (ne <= 0 || ne > kRtMaxE || k <= 0 || k > ne || k > 32 || nl <= 0 || nl > ne ||
        nl > kScatMaxE || K <= 0 || base < 0)
        return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, xr = 0, br = 0;
    const long long ldl = cdna_rows_pitch(lg, ne, &M);
    const long long ldx = cdna_rows_pitch(x, K, &xr);
    const long long ldb = cdna_rows_pitch(b, K, &br);
    if (ldl < ne || ldx < K || ldb < K || xr < M || br < ne || M <= 0) return CDNA_NO(RAD_E_STRIDE);
    if (!cdna_contig(ids) || !cdna_contig(ew) || !cdna_contig(sorted) || !cdna_contig(off) ||
        !cdna_contig(cnt) || cdna_numel(ids) < M * k || cdna_numel(ew) < M * k ||
        cdna_numel(sorted) < M * k || cdna_numel(off) < nl + 1 || cdna_numel(cnt) < nl)
        return CDNA_NO(RAD_E_SHAPE);
    hipStream_t st = (hipStream_t)s;
    int rc = launch_gemv_bf16((const uint16_t*)x->data, ldx, (const uint16_t*)b->data, ldb,
                              (uint16_t*)lg->data, ldl, M, ne, K, st);
    if (rc != RAD_OK) return CDNA_NO(rc);
    if (gb) {
        long long gr = 0, mg = 0;
        const long long ldg = cdna_rows_pitch(gb, K, &gr);
        const long long ldo = cdna_rows_pitch(gate, 1, &mg);
        if (ldg < K || gr < 1 || ldo < 1 || mg < M) return CDNA_NO(RAD_E_STRIDE);
        rc = launch_gemv_bf16((const uint16_t*)x->data, ldx, (const uint16_t*)gb->data, ldg,
                              (uint16_t*)gate->data, ldo, M, 1, K, st);
        if (rc != RAD_OK) return CDNA_NO(rc);
    }
    if (M <= kScatWaves) {
        if (ne <= 256)
            CDNA_KLAUNCH(router_topk_scatter_kernel<4>, dim3(1), dim3(kScatThreads), st,
                         (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                         (int)M, (int)ne, (int)k, norm, (int32_t*)sorted->data, (int32_t*)off->data,
                         (int32_t*)cnt->data, (int)nl, (int)base);
        else
            CDNA_KLAUNCH(router_topk_scatter_kernel<kRtMaxE / 64>, dim3(1), dim3(kScatThreads), st,
                         (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                         (int)M, (int)ne, (int)k, norm, (int32_t*)sorted->data, (int32_t*)off->data,
                         (int32_t*)cnt->data, (int)nl, (int)base);
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }
    if (ne <= 256)
        CDNA_KLAUNCH(router_topk_kernel<4>, dim3((unsigned)((M + 3) / 4)), dim3(256), st,
                     (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                     (int)M, (int)ne, (int)k, norm);
    else
        CDNA_KLAUNCH(router_topk_kernel<kRtMaxE / 64>, dim3((unsigned)((M + 3) / 4)), dim3(256), st,
                     (const uint16_t*)lg->data, ldl, (int32_t*)ids->data, (uint16_t*)ew->data,
                     (int)M, (int)ne, (int)k, norm);
    CDNA_KLAUNCH(moe_scatter_kernel, dim3(1), dim3(kScatThreads), st, (const int32_t*)ids->data,
                 (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data, (int)(M * k),
                 (int)nl, (int)base);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
