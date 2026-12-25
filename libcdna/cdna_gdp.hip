/* cdna_gdp.hip -- NemoChonk's gated DeltaProduct (`gdp_update`, `gdp_chunk`) on AMD CDNA1 (gfx908,
 * Instinct MI100, Wave64). head_k 128, head_v a multiple of 32 up to 128, 1..4 Householder steps a
 * token, f32 state [slot, heads, head_v, head_k].
 *
 * The math is libref's (libref/ref_gdp.cpp): per token g = -exp(A_log) softplus(a + dt_bias)
 * (identity above 20), S *= e^g once, then for each step j in order u = sigmoid(b_j) (v_j - S k^_j),
 * S += u k^_j^T, and o = S q^ once, with k^ and q^ L2-normalised in f32 (eps inside the root) and
 * q^ scaled. Everything is f32 VALU, so the result agrees with libref to summation order.
 *
 * Per token the update is evaluated in an expanded form: d_z = S0 x_z for the n keys (and the
 * query) at once, u_j = beta_j (v_j - alpha d_j - sum_{i<j} u_i <k_i, k_j>),
 * o = alpha d_q + sum_j u_j <k_j, q>, S = alpha S0 + sum_j u_j k_j^T, with the Gram entries computed
 * when the token is staged. The n + 1 row dot products then form one batch of butterflies instead
 * of n + 1 dependent ones.
 *
 * Decode / verify (cdna_gdp_update_kernel): one workgroup a (RW-row slice of head_v, head,
 * sequence), RW 16 by default. LPR = 16
 * lanes hold a state row, 8 columns each; a row's dot product is the lane's sum and a 16-lane DPP
 * butterfly (every lane ends with the same bits). Tokens are staged 8 at a time into LDS (keys and
 * query normalised, Gram entries, alpha and the betas); loads are unconditional and clamped so the
 * compiler never waits on a load issued under a branch, and the barrier is LDS-only (on gfx908
 * __syncthreads also drains outstanding global loads).
 *
 * state_form anchor (libref's anchor_head): column 0 of state_idx names the committed state,
 * column 3 the factor block, which holds one record a token in the head's [head_v, head_k] floats:
 * [g | for each step j: k^_j (head_k), v_j (head_v), beta_j]. A verify runs as two launches on its
 * stream: phase 1 replays the previous window's first num_accepted records onto column 0 and
 * commits it; phase 2 runs the window's tokens from there and writes their records (g, the keys
 * and the betas from the workgroup of slice 0, each slice its rows of v). Two launches, because a
 * head's slices share one record block: no slice may write a record another is still replaying.
 * A replay is the same arithmetic as the token that wrote the record (alpha = exp(g) of the stored
 * g), so a verified token equals a one-token decode bit for bit.
 *
 * Prefill (gdp_chunk and gdp_update's prefill mode, cdna_gdp_prefill_kernel): the same token
 * arithmetic with a producer/consumer split: 256 consumer lanes run block i's tokens from one LDS
 * buffer while 256 producer lanes stage block i + 1 into the other and fetch block i + 2. It is
 * sequential in tokens (about 0.74 us a token at NemoChonk's 24 heads on an MI100) and parallel in
 * (row slice, head, sequence); a chunked MFMA form would be faster at long prompts.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_args.h"

/* cdna_quant.hip: the GDP output tail, for the fused gate. */
extern "C" int cdna_gdp_gate_had_i8g_launch(const uint16_t* z, const uint16_t* o, const float* w,
                                            uint16_t* y, int8_t* q, float* s, long long M,
                                            long long n, long long hd, long long z_ld,
                                            long long o_ld, long long y_ld, long long q_ld,
                                            long long s_ld, float eps, hipStream_t st);

namespace {

constexpr int kGK   = 128;   /* head_k, compiled in */
constexpr int kMaxN = 4;     /* Householder steps a token, at most */

/* Passed by value: no padding bytes (recorded command passes compare argument bytes). */
struct GdpArgs {
    const uint16_t *q, *k, *v, *a, *b;
    long long qp, kp, vp, ap, bp, op;    /* row pitches, in elements */
    const float *alog, *dtb;
    float* state;
    long long ss0, ss1, slots;           /* slot and head strides of the state, in floats */
    const int* sidx;
    long long is0, is1, iw;              /* state_idx strides and width */
    const int *cu, *acc, *init;
    uint16_t* o;
    int H, V, n, verify;
    float scale, eps;
    int anchor, rlen, tmax;              /* state_form anchor: a record's floats, records a block */
    int phase;                           /* an anchor verify's launch: 1 the replay, 2 the tokens */
    int pad0, pad1;
};
static_assert(sizeof(GdpArgs) == 248, "GdpArgs must have no padding");

__device__ __forceinline__ float bfv(uint32_t h) { return __uint_as_float(h << 16); }

/* Round to nearest even, NaN kept NaN (libref's stores). */
__device__ __forceinline__ uint16_t bf_rne(float f)
{
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float softplus20(float x)
{
    if (x > 20.0f) return x;
    return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

/* An LDS-only workgroup barrier (see the file header). */
__device__ __forceinline__ void lds_barrier()
{
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#endif
}

template <int CTRL> __device__ __forceinline__ float dpp(float v)
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), CTRL, 0xf, 0xf, true));
#else
    return v;
#endif
}

/* The sum over a row's LPR consecutive lanes (LPR <= 16, inside one DPP row), the same bits in
 * every lane: each stage pairs two halves that already hold equal values, and a + b == b + a. */
template <int LPR> __device__ __forceinline__ float row_sum(float x)
{
    if constexpr (LPR >= 2)  x += dpp<0xb1>(x);    /* quad_perm [1,0,3,2] */
    if constexpr (LPR >= 4)  x += dpp<0x4e>(x);    /* quad_perm [2,3,0,1] */
    if constexpr (LPR >= 8)  x += dpp<0x141>(x);   /* row_half_mirror: the other quad of 8 */
    if constexpr (LPR >= 16) x += dpp<0x128>(x);   /* row_ror:8 == xor 8 */
    return x;
}

/* The sum over a half-wave's 32 lanes, every lane the same bits. */
__device__ __forceinline__ float half_sum(float x)
{
    x = row_sum<16>(x);
    x += cdna_xor_lane<16>(x);
    return x;
}

/* The per-token scalars a staged token keeps in LDS: alpha = e^g, beta_j, then the Gram entries
 * <x_i, x_j> (i < j) of its normalised keys and query (x_n = q^, scaled), j-major. */
constexpr int kScl = 16;
__device__ __forceinline__ int gram_at(int i, int j) { return 5 + j * (j - 1) / 2 + i; }
__constant__ int kPairI[10] = { 0, 0, 1, 0, 1, 2, 0, 1, 2, 3 };
__constant__ int kPairJ[10] = { 1, 2, 2, 3, 3, 3, 4, 4, 4, 4 };

/* A state row: LPR lanes, C = 128 / LPR columns a lane, lane `part` the float4 runs
 * part + LPR*m. */
template <int LPR> struct Row {
    static constexpr int C = kGK / LPR;   /* columns a lane */
    static constexpr int M4 = C / 4;      /* float4 runs a lane */
    float S[C];

    __device__ __forceinline__ void load(const float* sp, bool warm, int part)
    {
#pragma unroll
        for (int m = 0; m < M4; ++m) {
            const float4 x = warm ? *(const float4*)(sp + 4 * (part + LPR * m))
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
            S[4 * m] = x.x; S[4 * m + 1] = x.y; S[4 * m + 2] = x.z; S[4 * m + 3] = x.w;
        }
    }
    __device__ __forceinline__ void store(float* sp, int part) const
    {
#pragma unroll
        for (int m = 0; m < M4; ++m)
            *(float4*)(sp + 4 * (part + LPR * m)) =
                make_float4(S[4 * m], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
    }

    /* One token on this row, in the expanded form: with S0 the entering state and d_z = S0 x_z
     * (all n + 1 dot products against S0 at once, so their butterflies overlap),
     *
     *   u_j = beta_j (v_j - (alpha d_j + sum_{i<j} u_i <k_i, k_j>))     the Householder steps
     *   o   = alpha d_n + sum_j u_j <k_j, q>                           the read
     *   S   = alpha S0 + sum_j u_j k_j^T
     *
     * which is libref's step-by-step recurrence (S <- S + beta_j (v_j - S k_j) k_j^T after S *=
     * alpha) up to summation order, with one reduction a token instead of n + 1 in sequence. The
     * token loop and the anchor replay both run this (Q false in the replay: no read), so a
     * replayed token is the same arithmetic as the step that recorded it. */
    /* A token's operands, read from LDS into registers (so the next token's can be in flight
     * while this one computes). */
    template <int N, bool Q> struct In {
        static constexpr int Z = Q ? N + 1 : N;
        float4 kk[Z][M4];
        float sc[kScl];
        float v[N];
    };
    template <int N, bool Q>
    __device__ __forceinline__ void fetch_in(In<N, Q>& in, const float (*x)[kGK], const float* sc,
                                             const float* v, int vstride, int part) const
    {
#pragma unroll
        for (int z = 0; z < In<N, Q>::Z; ++z)
#pragma unroll
            for (int m = 0; m < M4; ++m) in.kk[z][m] = *(const float4*)&x[z][4 * (part + LPR * m)];
#pragma unroll
        for (int i = 0; i < kScl; i += 4) *(float4*)&in.sc[i] = *(const float4*)&sc[i];
#pragma unroll
        for (int j = 0; j < N; ++j) in.v[j] = v[j * vstride];
    }
    template <int N, bool Q>
    __device__ __forceinline__ float token(const In<N, Q>& in)
    {
        constexpr int Z = In<N, Q>::Z;
        const float* sc = in.sc;
        float d[Z];
#pragma unroll
        for (int z = 0; z < Z; ++z) {
            float p0 = 0.f, p1 = 0.f;
#pragma unroll
            for (int m = 0; m < M4; ++m) {
                float& p = (m & 1) ? p1 : p0;
                p = __builtin_fmaf(S[4 * m], in.kk[z][m].x, p);
                p = __builtin_fmaf(S[4 * m + 1], in.kk[z][m].y, p);
                p = __builtin_fmaf(S[4 * m + 2], in.kk[z][m].z, p);
                p = __builtin_fmaf(S[4 * m + 3], in.kk[z][m].w, p);
            }
            d[z] = p0 + p1;
        }
#pragma unroll
        for (int z = 0; z < Z; ++z) d[z] = row_sum<LPR>(d[z]);
        const float alpha = sc[0];
        float u[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float pr = alpha * d[j];
#pragma unroll
            for (int i = 0; i < j; ++i) pr = __builtin_fmaf(u[i], sc[gram_at(i, j)], pr);
            u[j] = sc[1 + j] * (in.v[j] - pr);
        }
        float o = 0.f;
        if constexpr (Q) {
            o = alpha * d[N];
#pragma unroll
            for (int j = 0; j < N; ++j) o = __builtin_fmaf(u[j], sc[gram_at(j, N)], o);
        }
#pragma unroll
        for (int m = 0; m < M4; ++m) {
            float4 r = make_float4(S[4 * m] * alpha, S[4 * m + 1] * alpha, S[4 * m + 2] * alpha,
                                   S[4 * m + 3] * alpha);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                r.x = __builtin_fmaf(u[j], in.kk[j][m].x, r.x);
                r.y = __builtin_fmaf(u[j], in.kk[j][m].y, r.y);
                r.z = __builtin_fmaf(u[j], in.kk[j][m].z, r.z);
                r.w = __builtin_fmaf(u[j], in.kk[j][m].w, r.w);
            }
            S[4 * m] = r.x; S[4 * m + 1] = r.y; S[4 * m + 2] = r.z; S[4 * m + 3] = r.w;
        }
        return o;
    }
    template <int N, bool Q>
    __device__ __forceinline__ float token(const float (*x)[kGK], const float* sc, const float* v,
                                           int vstride, int part)
    {
        In<N, Q> in;
        fetch_in<N, Q>(in, x, sc, v, vstride, part);
        return token<N, Q>(in);
    }
};

/* The Gram entries of `cnt` staged vector sets (P pairs each) by half-waves: <x_i, x_j> as four
 * products a lane and a half-wave sum, the same lanes and order wherever it runs. */
template <int NHW>
__device__ __forceinline__ void gram_pairs(const float (*kn)[kMaxN + 1][kGK], float (*scl)[kScl],
                                           int cnt, int P, int hw, int lane)
{
    for (int w = hw; w < cnt * P; w += NHW) {
        const int tt = w / P, pp = w - tt * P;
        const int i = kPairI[pp], j = kPairJ[pp];
        const float4 a = *(const float4*)&kn[tt][i][lane * 4];
        const float4 b = *(const float4*)&kn[tt][j][lane * 4];
        float x = a.x * b.x;
        x = __builtin_fmaf(a.y, b.y, x);
        x = __builtin_fmaf(a.z, b.z, x);
        x = __builtin_fmaf(a.w, b.w, x);
        x = half_sum(x);
        if (lane == 0) scl[tt][gram_at(i, j)] = x;
    }
}


constexpr int kTB = 8;       /* tokens a staged block */

/* RW state rows a workgroup (32 under the anchor form's verify: one record group), LPR lanes a
 * row, N Householder steps a token, the sequence's tokens in blocks of kTB:
 *
 *   block start  the block's raw operands (fetched during the previous block) normalised and
 *                widened into LDS -- keys and query (one half-wave a vector), v, and the scalars
 *                alpha = e^g and beta_j = sigmoid(b_j) (one lane each) -- then the Gram entries of
 *                each token's vectors, then the next block's loads issued
 *   each token   Row::token from LDS and registers alone: no barrier, no global load, the output
 *                into an LDS tile
 *   block end    one barrier, the block's outputs stored as whole rows
 *
 * Loads under a branch, or a loop-carried register still in flight, make the compiler wait out a
 * whole global latency; the staged block keeps every such wait at a block boundary, a block of
 * work after its loads were issued. */
template <int RW, int LPR, int N>
__global__ __launch_bounds__(RW * LPR) void cdna_gdp_update_kernel(GdpArgs g)
{
    constexpr int THR = RW * LPR;
    constexpr int NHW = THR / 32;                                  /* half-waves */
    constexpr int N1 = N + 1;
    constexpr int RV = (kTB * N1 + NHW - 1) / NHW;                 /* vectors a half-wave */
    constexpr int RVV = (kTB * N * RW + THR - 1) / THR;            /* v values a thread */
    static_assert(LPR <= 16 && THR >= 128, "a row inside a DPP row; n * 32 lanes copy a record");
    static_assert(kTB * N1 <= 64, "the scalars in wave 0");
    __shared__ float kn[kTB][kMaxN + 1][kGK];      /* the n keys, then the query (scaled) */
    __shared__ float vb[kTB][N][RW];               /* v_j of each row */
    __shared__ float scl[kTB][kScl];               /* alpha, the betas, the Gram entries */
    __shared__ float ob[kTB][RW];                  /* the outputs */
    __shared__ float gd[kTB];                      /* g of each token (an anchor record's first float) */

    const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z, tid = threadIdx.x;
    const int part = tid % LPR, er = tid / LPR, e = sl * RW + er, hw = tid >> 5, lane = tid & 31;
    /* Every per-sequence scalar at once, before any branch: a decode step is a chain of dependent
     * global latencies (these, then the state and the token operands, then the replay records),
     * and each branch between two loads would put another link in it. */
    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    /* An absent operand reads cu in its place (a select, not a branch around the load). */
    const int na_raw = (g.acc ? g.acc : g.cu)[s], init_raw = (g.init ? g.init : g.cu)[s];
    const long long col0 = g.sidx[(long long)s * g.is0];
    const long long scr_raw = g.sidx[(long long)s * g.is0 + (long long)min(3LL, g.iw - 1) * g.is1];
    const float alog = g.alog[h], dtb = g.dtb[h];
    const int na = g.acc ? na_raw : 1, hinit = g.init ? init_raw : 1;
    const long long scr = g.anchor ? scr_raw : -1;
    if (e0 <= b0) return;
    const bool anchor_verify = g.anchor && g.verify;
    const int rcol = g.verify && !g.anchor ? na - 1 : 0;
    if (rcol < 0 || rcol >= g.iw) return;
    const long long read = rcol == 0 ? col0 : g.sidx[(long long)s * g.is0 + (long long)rcol * g.is1];
    if (read < 0) {
        for (int i = tid; i < (e0 - b0) * RW; i += THR)
            g.o[(long long)(b0 + i / RW) * g.op + (long long)h * g.V + sl * RW + i % RW] = 0;
        return;
    }
    if (read >= g.slots) return;
    const bool warm = hinit != 0;
    /* the factor block (state_form anchor), or null when the sequence names none */
    float* const blk = scr >= 0 && scr < g.slots ? g.state + scr * g.ss0 + (long long)h * g.ss1 : nullptr;
    if (anchor_verify && !blk) {   /* libref: no factor block, zero rows and no state touched */
        if (g.phase == 2)
            for (int i = tid; i < (e0 - b0) * RW; i += THR)
                g.o[(long long)(b0 + i / RW) * g.op + (long long)h * g.V + sl * RW + i % RW] = 0;
        return;
    }
    float* const sp_read = g.state + read * g.ss0 + (long long)h * g.ss1 + (long long)e * kGK;

    /* ---- the staged loads: every one unconditional, a slot past the block's end reading its
     * last token (the raw bits are widened at the block start). */
    uint2 rk[RV];
    uint32_t rv[RVV], rs;
    auto fetch = [&](int tb) {
        const int L = min(kTB, e0 - tb);
#pragma unroll
        for (int r = 0; r < RV; ++r) {
            const int vi = hw + NHW * r;
            const int tt = min(vi / N1, L - 1), z = vi % N1;
            const long long t = tb + tt;
            const uint16_t* src = z < N ? g.k + t * g.kp + (long long)(h * N + z) * kGK
                                        : g.q + t * g.qp + (long long)h * kGK;
            rk[r] = *(const uint2*)(src + lane * 4);
        }
#pragma unroll
        for (int r = 0; r < RVV; ++r) {
            const int vj = tid + THR * r, row = vj % RW, tj = vj / RW;
            const int tt = min(tj / N, L - 1), j = tj % N;
            rv[r] = g.v[(long long)(tb + tt) * g.vp + (long long)(h * N + j) * g.V + sl * RW + row];
        }
        {
            const int si = tid < kTB * N1 ? tid : 0;
            const int tt = min(si / N1, L - 1), c = si % N1;
            const long long t = tb + tt;
            rs = c == 0 ? g.a[t * g.ap + h] : g.b[t * g.bp + h * N + c - 1];
        }
    };
    /* The staged raw values into LDS, normalised and widened. */
    auto stage = [&](int L) {
#pragma unroll
        for (int r = 0; r < RV; ++r) {
            const int vi = hw + NHW * r;
            const int tt = vi / N1, z = vi % N1;
            if (tt < L) {
                const uint2 wv = rk[r];
                const float x0 = bfv(wv.x & 0xffffu), x1 = bfv(wv.x >> 16);
                const float x2 = bfv(wv.y & 0xffffu), x3 = bfv(wv.y >> 16);
                const float ss = half_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
                const float rr = (z < N ? 1.0f : g.scale) / sqrtf(ss + g.eps);
                *(float4*)&kn[tt][z][lane * 4] = make_float4(x0 * rr, x1 * rr, x2 * rr, x3 * rr);
            }
        }
#pragma unroll
        for (int r = 0; r < RVV; ++r) {
            const int vj = tid + THR * r, row = vj % RW, tj = vj / RW;
            const int tt = tj / N, j = tj % N;
            if (tt < L) vb[tt][j][row] = bfv(rv[r]);
        }
        if (tid < kTB * N1) {
            const int tt = tid / N1, c = tid % N1;
            const float x = bfv(rs);
            if (tt < L) {
                if (c == 0) {
                    const float gv = -expf(alog) * softplus20(x + dtb);
                    gd[tt] = gv;
                    scl[tt][0] = expf(gv);
                } else {
                    scl[tt][c] = sigmoidf_(x);
                }
            }
        }
    };

    Row<LPR> R;
    R.load(sp_read, warm, part);
    fetch(b0);
    if (anchor_verify && g.phase == 1) {
        /* ---- the committed state, then the last window's first num_accepted records onto it,
         * kTB at a time. Fixed trip counts and clamped indices: every load issued before the
         * first use. The records sit at any float offset, so they are read a float at a time. */
        const int nrep = warm ? max(0, min(na, g.tmax)) : 0;
        const int KV1 = kGK + g.V + 1;
        for (int r0 = 0; r0 < nrep; r0 += kTB) {
            const int L = min(kTB, nrep - r0);
            constexpr int RK = (kTB * N * kGK + THR - 1) / THR, RR = (kTB * N * RW + THR - 1) / THR;
            float ka[RK], va[RR], sa;
#pragma unroll
            for (int q = 0; q < RK; ++q) {
                const int w = min(tid + THR * q, L * N * kGK - 1);
                const int tt = w / (N * kGK), j = (w / kGK) % N, d = w % kGK;
                ka[q] = blk[(long long)(r0 + tt) * g.rlen + 1 + j * KV1 + d];
            }
#pragma unroll
            for (int q = 0; q < RR; ++q) {
                const int w = min(tid + THR * q, L * N * RW - 1);
                const int tt = w / (N * RW), j = (w / RW) % N, row = w % RW;
                va[q] = blk[(long long)(r0 + tt) * g.rlen + 1 + j * KV1 + kGK + sl * RW + row];
            }
            {
                const int w = min(tid, L * N1 - 1), tt = w / N1, c = w % N1;
                const float x = blk[(long long)(r0 + tt) * g.rlen + (c == 0 ? 0 : 1 + (c - 1) * KV1 + kGK + g.V)];
                sa = c == 0 ? expf(x) : x;
            }
#pragma unroll
            for (int q = 0; q < RK; ++q) {
                const int w = tid + THR * q;
                if (w < L * N * kGK) kn[w / (N * kGK)][(w / kGK) % N][w % kGK] = ka[q];
            }
#pragma unroll
            for (int q = 0; q < RR; ++q) {
                const int w = tid + THR * q;
                if (w < L * N * RW) vb[w / (N * RW)][(w / RW) % N][w % RW] = va[q];
            }
            if (tid < L * N1) scl[tid / N1][tid % N1] = sa;
            __syncthreads();
            gram_pairs<NHW>(kn, scl, L, N * (N - 1) / 2, hw, lane);
            __syncthreads();
#pragma unroll
            for (int tt = 0; tt < kTB; ++tt)
                if (tt < L) (void)R.template token<N, false>(kn[tt], scl[tt], &vb[tt][0][er], RW, part);
            __syncthreads();   /* kn and scl take the next records */
        }
        R.store(sp_read, part);   /* the anchor, replayed (zero for a cold slot, as libref) */
        return;
    }

    for (int tb = b0; tb < e0; tb += kTB) {
        const int L = min(kTB, e0 - tb);
        stage(L);
        lds_barrier();
        gram_pairs<NHW>(kn, scl, L, N * N1 / 2, hw, lane);
        if (tb + kTB < e0) fetch(tb + kTB);
        lds_barrier();
        for (int tt = 0; tt < L; ++tt) {
            const int t = tb + tt;
            /* ---- anchor verify: the token's record, from exactly the values it consumes: g, the
             * keys and the betas from slice 0, each slice its rows of v */
            const int row = t - b0;
            if (anchor_verify && row < g.tmax) {
                float* rec = blk + (long long)row * g.rlen;
                const int KV1 = kGK + g.V + 1;
                if (sl == 0) {
                    for (int i = tid; i < N * kGK; i += THR) rec[1 + (i / kGK) * KV1 + i % kGK] = kn[tt][i / kGK][i % kGK];
                    if (tid == 0) rec[0] = gd[tt];
                    if (tid >= 1 && tid <= N) rec[1 + (tid - 1) * KV1 + kGK + g.V] = scl[tt][tid];
                }
                if (part == 0)
#pragma unroll
                    for (int j = 0; j < N; ++j) rec[1 + j * KV1 + kGK + e] = vb[tt][j][er];
            }
            const float o = R.template token<N, true>(kn[tt], scl[tt], &vb[tt][0][er], RW, part);
            if (part == 0) ob[tt][er] = o;
            /* ---- per_candidate verify: every candidate's state to its own column; prefill
             * (either form): the last token's to column 0. An anchor verify writes no state. */
            const int wcol = g.verify ? row : 0;
            if (!anchor_verify && (g.verify || t + 1 == e0) && wcol < g.iw) {
                const long long wr = g.sidx[(long long)s * g.is0 + (long long)wcol * g.is1];
                if (wr >= 0 && wr < g.slots)
                    R.store(g.state + wr * g.ss0 + (long long)h * g.ss1 + (long long)e * kGK, part);
            }
        }
        lds_barrier();
        /* ---- the block's outputs, a row of RW a token */
        for (int i = tid; i < L * RW; i += THR)
            g.o[(long long)(tb + i / RW) * g.op + (long long)h * g.V + sl * RW + i % RW] =
                bf_rne(ob[i / RW][i % RW]);
    }
}

/* Prefill (gdp_chunk, and gdp_update's prefill mode): the same token arithmetic as
 * cdna_gdp_update_kernel, with the block staging moved to a second set of waves so it overlaps
 * the token chain. CT = RW * LPR consumer threads hold the state rows and run the tokens of block
 * i from LDS buffer i & 1; CT producer threads meanwhile store block i - 1's outputs, stage block
 * i + 1 into the other buffer (one half-wave a token: its keys and query normalised, their Gram
 * entries, its v and scalars, all from that half-wave's own registers, so the producers need no
 * barrier of their own) and issue block i + 2's loads. One workgroup barrier a block. */
template <int RW, int LPR, int N>
__global__ __launch_bounds__(RW * LPR + 32 * kTB) void cdna_gdp_prefill_kernel(GdpArgs g)
{
    constexpr int CT = RW * LPR;          /* consumers; then 32 * kTB producers */
    constexpr int PT = 32 * kTB;
    constexpr int N1 = N + 1;
    constexpr int RVV = (N * RW + 31) / 32;            /* v values a producer lane, a token */
    static_assert(CT % 64 == 0 && LPR <= 16, "whole consumer waves; a row in a DPP row");
    __shared__ float kn[2][kTB][N1][kGK];
    __shared__ float vb[2][kTB][N][RW];
    __shared__ float scl[2][kTB][kScl];
    __shared__ float ob[2][kTB][RW];

    const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z, tid = threadIdx.x;
    const bool prod = tid >= CT;
    const int ptid = tid - CT, phw = ptid >> 5, lane = tid & 31;
    const int part = tid % LPR, er = (tid % CT) / LPR, e = sl * RW + er;
    const int b0 = g.cu[s], e0 = g.cu[s + 1];
    const int init_raw = (g.init ? g.init : g.cu)[s];
    const long long read = g.sidx[(long long)s * g.is0];
    const float alog = g.alog[h], dtb = g.dtb[h];
    if (e0 <= b0) return;
    if (read < 0) {
        for (int i = tid; i < (e0 - b0) * RW; i += CT + PT)
            g.o[(long long)(b0 + i / RW) * g.op + (long long)h * g.V + sl * RW + i % RW] = 0;
        return;
    }
    if (read >= g.slots) return;
    const bool warm = !g.init || init_raw != 0;
    float* const sp = g.state + read * g.ss0 + (long long)h * g.ss1 + (long long)e * kGK;

    /* ---- producer: one token a half-wave (phw < kTB) */
    uint2 rk[N1];
    uint32_t rv[RVV], rs;
    auto fetch = [&](int tb) {
        const int L = min(kTB, e0 - tb);
        const long long t = tb + min(phw, L - 1);
#pragma unroll
        for (int z = 0; z < N1; ++z) {
            const uint16_t* src = z < N ? g.k + t * g.kp + (long long)(h * N + z) * kGK
                                        : g.q + t * g.qp + (long long)h * kGK;
            rk[z] = *(const uint2*)(src + lane * 4);
        }
#pragma unroll
        for (int r = 0; r < RVV; ++r) {
            const int w = min(lane + 32 * r, N * RW - 1), j = w / RW, row = w % RW;
            rv[r] = g.v[t * g.vp + (long long)(h * N + j) * g.V + sl * RW + row];
        }
        const int c = min(lane, N);
        rs = c == 0 ? g.a[t * g.ap + h] : g.b[t * g.bp + h * N + c - 1];
    };
    auto stage = [&](int L, int bf) {
        const int tt = phw;
        if (tt >= L) return;
        /* The n + 1 squared norms and the Gram entries of the raw vectors in one batch of
         * half-wave sums (their butterflies overlap); <x^_i, x^_j> = r_i r_j <x_i, x_j>. */
        float x[N1][4];
#pragma unroll
        for (int z = 0; z < N1; ++z) {
            const uint2 wv = rk[z];
            x[z][0] = bfv(wv.x & 0xffffu); x[z][1] = bfv(wv.x >> 16);
            x[z][2] = bfv(wv.y & 0xffffu); x[z][3] = bfv(wv.y >> 16);
        }
        constexpr int NP = N1 * N / 2;
        float sq[N1], gp[NP];
#pragma unroll
        for (int z = 0; z < N1; ++z)
            sq[z] = x[z][0] * x[z][0] + x[z][1] * x[z][1] + x[z][2] * x[z][2] + x[z][3] * x[z][3];
#pragma unroll
        for (int j = 1, p = 0; j < N1; ++j)
#pragma unroll
            for (int i = 0; i < j; ++i, ++p) {
                float d = x[i][0] * x[j][0];
                d = __builtin_fmaf(x[i][1], x[j][1], d);
                d = __builtin_fmaf(x[i][2], x[j][2], d);
                gp[p] = __builtin_fmaf(x[i][3], x[j][3], d);
            }
#pragma unroll
        for (int z = 0; z < N1; ++z) sq[z] = half_sum(sq[z]);
#pragma unroll
        for (int p = 0; p < NP; ++p) gp[p] = half_sum(gp[p]);
        float rr[N1];
#pragma unroll
        for (int z = 0; z < N1; ++z) {
            rr[z] = (z < N ? 1.0f : g.scale) / sqrtf(sq[z] + g.eps);
            *(float4*)&kn[bf][tt][z][lane * 4] =
                make_float4(x[z][0] * rr[z], x[z][1] * rr[z], x[z][2] * rr[z], x[z][3] * rr[z]);
        }
        if (lane == 0) {
#pragma unroll
            for (int j = 1, p = 0; j < N1; ++j)
#pragma unroll
                for (int i = 0; i < j; ++i, ++p) scl[bf][tt][gram_at(i, j)] = rr[i] * rr[j] * gp[p];
        }
#pragma unroll
        for (int r = 0; r < RVV; ++r) {
            const int w = lane + 32 * r;
            if (w < N * RW) vb[bf][tt][w / RW][w % RW] = bfv(rv[r]);
        }
        if (lane <= N) {
            const float xs = bfv(rs);
            scl[bf][tt][lane] = lane == 0 ? expf(-expf(alog) * softplus20(xs + dtb)) : sigmoidf_(xs);
        }
    };
    auto flush = [&](int tb, int bf) {
        const int L = min(kTB, e0 - tb);
        for (int i = ptid; i < L * RW; i += PT)
            g.o[(long long)(tb + i / RW) * g.op + (long long)h * g.V + sl * RW + i % RW] =
                bf_rne(ob[bf][i / RW][i % RW]);
    };

    Row<LPR> R;
    if (prod) {
        fetch(b0);
        stage(min(kTB, e0 - b0), 0);
        if (b0 + kTB < e0) fetch(b0 + kTB);
    } else {
        R.load(sp, warm, part);
    }
    lds_barrier();
    int bf = 0;
    for (int tb = b0; tb < e0; tb += kTB, bf ^= 1) {
        const int L = min(kTB, e0 - tb);
        if (!prod) {
            /* the next token's operands in flight while this one computes */
            using In = typename Row<LPR>::template In<N, true>;
            In ia, ib;
            R.template fetch_in<N, true>(ia, kn[bf][0], scl[bf][0], &vb[bf][0][0][er], RW, part);
            for (int tt = 0; tt < L; tt += 2) {
                const int t1 = min(tt + 1, L - 1), t2 = min(tt + 2, L - 1);
                R.template fetch_in<N, true>(ib, kn[bf][t1], scl[bf][t1], &vb[bf][t1][0][er], RW, part);
                const float o0 = R.template token<N, true>(ia);
                if (part == 0) ob[bf][tt][er] = o0;
                if (tt + 1 < L) {
                    R.template fetch_in<N, true>(ia, kn[bf][t2], scl[bf][t2], &vb[bf][t2][0][er], RW, part);
                    const float o1 = R.template token<N, true>(ib);
                    if (part == 0) ob[bf][tt + 1][er] = o1;
                }
            }
        } else {
            /* Stage first: its wait on the loads a block old must not also wait out this
             * block's output stores (one in-order counter covers both). */
            const int tn = tb + kTB;
            if (tn < e0) {
                stage(min(kTB, e0 - tn), bf ^ 1);
                if (tn + kTB < e0) fetch(tn + kTB);
            }
            if (tb > b0) flush(tb - kTB, bf ^ 1);
        }
        lds_barrier();
    }
    if (prod) {
        flush(b0 + ((e0 - b0 - 1) / kTB) * kTB, bf ^ 1);
    } else {
        R.store(sp, part);
    }
}

/* ---------------------------------------------------------------- the shim
 *
 * Operands: q k v a b A_log dt_bias state state_idx cu [num_accepted] [has_init] o; gdp_chunk has
 * no num_accepted. A token operand is a [T, width] row view with its own row pitch and dense
 * elements (the conv output's [q|k|v] column slices, the [a|b] projection's). */
enum { GP_Q = 0, GP_K, GP_V, GP_A, GP_B, GP_ALOG, GP_DTB, GP_STATE, GP_IDX, GP_CU };

long long gdp_rows(const RadTensor* t, long long T, long long width)
{
    if (!t || !t->data || t->rank < 1 || t->shape[0] != T) return -1;
    long long inner = 1;
    for (uint32_t i = 1; i < t->rank; ++i) inner *= t->shape[i];
    if (t->rank == 1) inner = 1;
    if (inner != width) return -1;
    long long span = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != span) return -1;
        span *= t->shape[i];
    }
    return t->rank >= 2 ? t->stride[0] : width;
}

bool dt_is(const RadTensor* t, uint32_t dt) { return !t || t->dtype == dt; }

/* Workgroup geometry: rows a workgroup and lanes a row, 16 and 16. CDNA_GDP_CFG=<rows>x<lanes>
 * (one of the instantiated pairs) overrides, for tuning. */
void gdp_cfg_override(const GdpArgs& g, int* rw, int* lpr)
{
    static int cfg_rw = 0, cfg_lpr = 0;
    static bool once = [] {
        if (const char* e = getenv("CDNA_GDP_CFG")) sscanf(e, "%dx%d", &cfg_rw, &cfg_lpr);
        return true;
    }();
    (void)once;
    if (cfg_lpr) *lpr = cfg_lpr;
    if (cfg_rw) *rw = cfg_rw;
    if (*rw * *lpr < 128) *lpr = 128 / *rw;
}

/* ---------------------------------------------------------------- the fused operands
 *
 * 2.11's gdp_update may carry the [a | b] projection (in_x, ab_w), the 4-tap conv (conv_w,
 * conv_state, conv_idx) and the gated norm with its int8 quantiser (z_gate, o_norm_w, o_q,
 * o_scale) as trailing operands (libref ref_gdp.cpp). Here they run as their own launches around
 * the recurrence: the projection and the conv into scratch, the gate in place on o after it. */
constexpr long long kFuseRows = 512;   /* the rows a fused launch has scratch for */

/* ab[t, r] = rd_bf16(sum_d x[t, d] w[r, d]): one wave a (row, output). */
__global__ __launch_bounds__(256) void cdna_gdp_ab_kernel(const uint16_t* x, const uint16_t* w,
                                                         uint16_t* ab, int T, int R, int Kin,
                                                         long long xp, long long wp)
{
    const int wv = blockIdx.x * 4 + threadIdx.x / 64, lane = threadIdx.x & 63;
    if (wv >= T * R) return;
    const int t = wv / R, r = wv % R;
    const uint16_t* xr = x + (long long)t * xp;
    const uint16_t* wr = w + (long long)r * wp;
    float acc = 0.f;
    for (int d = lane; d < Kin; d += 64) acc += bfv(xr[d]) * bfv(wr[d]);
    for (int m = 32; m >= 1; m >>= 1) acc += __shfl_xor(acc, m, 64);
    if (lane == 0) ab[(long long)t * R + r] = bf_rne(acc);
}

struct FuseScr { long long ab_bytes, conv_bytes; };
FuseScr fuse_scr(long long rows, long long H, long long n, long long K, long long V)
{
    const long long R = H + H * n, conv_dim = H * K + H * n * K + H * n * V;
    return { (rows * R * 2 + 255) / 256 * 256, (rows * conv_dim * 2 + 255) / 256 * 256 };
}

RadTensor rows_view(void* data, long long T, long long width, long long pitch)
{
    RadTensor t{};
    t.data = data; t.dtype = RAD_BF16; t.rank = 2;
    t.shape[0] = T; t.shape[1] = width; t.stride[0] = pitch; t.stride[1] = 1;
    return t;
}

int gdp_launch(const RadArgs* a, RadStream stream, bool chunk)
{
    const int n_opd = chunk ? 12 : 13;
    if (!a || a->n_t < n_opd) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* in_x = !chunk ? cdna_opt(a, 16) : nullptr;
    const RadTensor* ab_w = !chunk ? cdna_opt(a, 17) : nullptr;
    if (!in_x != !ab_w) return CDNA_NO(RAD_E_INVAL);
    for (int i = 0; i < 10; ++i)
        if (!cdna_opt(a, i) && !(in_x && (i == GP_A || i == GP_B))) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* o = cdna_opt(a, n_opd - 1);
    if (!o) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* acc = chunk ? nullptr : cdna_opt(a, 10);
    const RadTensor* init = cdna_opt(a, chunk ? 10 : 11);

    GdpArgs g{};
    const long long H = cdna_geti_or(a, "heads", 0), K = cdna_geti_or(a, "head_k", 0),
                    V = cdna_geti_or(a, "head_v", 0), n = cdna_geti_or(a, "householder", 0);
    if (K != kGK || V < 32 || V > 128 || V % 32 || n < 1 || n > kMaxN || H < 1 || H > 65535)
        return CDNA_NO(RAD_E_SHAPE);
    if (!chunk) {
        const char* mode = cdna_gets(a, "mode");
        if (!mode) return CDNA_NO(RAD_E_INVAL);
        if (!strcmp(mode, "verify")) g.verify = 1;
        else if (strcmp(mode, "prefill")) return CDNA_NO(RAD_E_INVAL);
    }
    g.scale = (float)cdna_getf_or(a, "scale", 1.0);
    g.eps = (float)cdna_getf_or(a, "l2_eps", 1e-6);
    if (!isfinite(g.scale) || !isfinite(g.eps) || g.eps <= 0) return CDNA_NO(RAD_E_SHAPE);

    const RadTensor *q = cdna_opt(a, GP_Q), *k = cdna_opt(a, GP_K), *v = cdna_opt(a, GP_V),
                    *ga = cdna_opt(a, GP_A), *gb = cdna_opt(a, GP_B), *al = cdna_opt(a, GP_ALOG),
                    *dt = cdna_opt(a, GP_DTB), *st = cdna_opt(a, GP_STATE),
                    *idx = cdna_opt(a, GP_IDX), *cu = cdna_opt(a, GP_CU);
    const RadTensor* cw = !chunk ? cdna_opt(a, 13) : nullptr;
    const RadTensor* cst = !chunk ? cdna_opt(a, 14) : nullptr;
    const RadTensor* cidx = !chunk ? cdna_opt(a, 15) : nullptr;
    const RadTensor* zg = !chunk ? cdna_opt(a, 18) : nullptr;
    const RadTensor* gw = !chunk ? cdna_opt(a, 19) : nullptr;
    const RadTensor* oq = !chunk ? cdna_opt(a, 20) : nullptr;
    const RadTensor* os = !chunk ? cdna_opt(a, 21) : nullptr;
    if (!cw != !cst || !zg != !gw || !zg != !oq || !oq != !os) return CDNA_NO(RAD_E_INVAL);
    hipStream_t hsf = (hipStream_t)stream;
    RadTensor fq, fk, fv, fa, fb;   /* the fused forms' operands, in scratch */
    if (in_x || cw) {
        const long long T0 = q->rank >= 1 ? q->shape[0] : 0;
        if (T0 < 1 || T0 > kFuseRows) return CDNA_NO(RAD_E_SHAPE);
        const FuseScr fs = fuse_scr(T0, H, n, K, V);
        if (!a->scratch || a->scratch_bytes < fs.ab_bytes + fs.conv_bytes ||
            !cdna_aligned(a->scratch, 256))
            return CDNA_NO(RAD_E_SHAPE);
        char* scr = (char*)a->scratch;
        if (in_x) {
            const long long R = H + H * n, Kin = in_x->rank == 2 ? in_x->shape[1] : 0;
            if (in_x->dtype != RAD_BF16 || ab_w->dtype != RAD_BF16 || in_x->rank != 2 ||
                in_x->shape[0] != T0 || in_x->stride[1] != 1 || Kin < 1 || ab_w->rank != 2 ||
                ab_w->shape[0] != R || ab_w->shape[1] != Kin || ab_w->stride[1] != 1)
                return CDNA_NO(RAD_E_SHAPE);
            uint16_t* ab = (uint16_t*)scr;
            hipLaunchKernelGGL(cdna_gdp_ab_kernel, dim3((unsigned)((T0 * R + 3) / 4)), dim3(256), 0,
                               hsf, (const uint16_t*)in_x->data, (const uint16_t*)ab_w->data, ab,
                               (int)T0, (int)R, (int)Kin, (long long)in_x->stride[0],
                               (long long)ab_w->stride[0]);
            fa = rows_view(ab, T0, H, R);
            fb = rows_view(ab + H, T0, H * n, R);
            ga = &fa; gb = &fb;
        }
        if (cw) {
            /* ple_conv over the [q | k | v] input columns, its decode window (num_accepted). */
            const long long conv_dim = H * K + H * n * K + H * n * V;
            if (q->rank != 2 || q->stride[1] != 1) return CDNA_NO(RAD_E_STRIDE);
            uint16_t* y = (uint16_t*)(scr + fs.ab_bytes);
            RadTensor ops[9]{};
            ops[0] = rows_view(q->data, T0, conv_dim, q->stride[0]);
            ops[1] = *cw; ops[2] = *cst; ops[3] = *cu;
            if (cidx) ops[5] = *cidx;
            if (init) ops[6] = *init;
            if (acc) ops[7] = *acc;
            ops[8] = rows_view(y, T0, conv_dim, conv_dim);
            RadParam ps[4]{};
            ps[0].key = "n"; ps[0].kind = RAD_P_INT; ps[0].ival = conv_dim;
            ps[1].key = "width"; ps[1].kind = RAD_P_INT; ps[1].ival = 4;
            ps[2].key = "dilation"; ps[2].kind = RAD_P_INT; ps[2].ival = 1;
            ps[3].key = "dtype"; ps[3].kind = RAD_P_STR; ps[3].sval = "bf16";
            RadArgs ca{};
            ca.t = ops; ca.n_t = 9; ca.p = ps; ca.n_p = 4;
            if (const int rc = cdna_rad_ple_conv_w4(&ca, stream); rc != RAD_OK) return rc;
            fq = rows_view(y, T0, H * K, conv_dim);
            fk = rows_view(y + H * K, T0, H * n * K, conv_dim);
            fv = rows_view(y + H * K + H * n * K, T0, H * n * V, conv_dim);
            q = &fq; k = &fk; v = &fv;
        }
    }
    if (!dt_is(q, RAD_BF16) || !dt_is(k, RAD_BF16) || !dt_is(v, RAD_BF16) ||
        !dt_is(ga, RAD_BF16) || !dt_is(gb, RAD_BF16) || !dt_is(o, RAD_BF16) ||
        !dt_is(al, RAD_F32) || !dt_is(dt, RAD_F32) || !dt_is(st, RAD_F32) ||
        !dt_is(idx, RAD_I32) || !dt_is(acc, RAD_I32) || !dt_is(init, RAD_I32) ||
        !dt_is(cu, RAD_I32))
        return CDNA_NO(RAD_E_DTYPE);
    if (cu->rank != 1 || cu->shape[0] < 2 || !cdna_contig(cu)) return CDNA_NO(RAD_E_SHAPE);
    const long long N = cu->shape[0] - 1;
    if (N > 65535) return CDNA_NO(RAD_E_SHAPE);
    const long long T = q->rank >= 1 ? q->shape[0] : 0;
    if (T < 1 || T * n >= (1LL << 31)) return CDNA_NO(RAD_E_SHAPE);
    const long long qp = gdp_rows(q, T, H * K), kp = gdp_rows(k, T, H * n * K),
                    vp = gdp_rows(v, T, H * n * V), ap = gdp_rows(ga, T, H),
                    bp = gdp_rows(gb, T, H * n), op = gdp_rows(o, T, H * V);
    if (qp < 0 || kp < 0 || vp < 0 || ap < 0 || bp < 0 || op < 0) return CDNA_NO(RAD_E_STRIDE);
    /* q and k are read in 8-byte runs. */
    if (!cdna_aligned(q->data, 8) || !cdna_aligned(k->data, 8) || qp % 4 || kp % 4)
        return CDNA_NO(RAD_E_STRIDE);
    if (cdna_numel(al) != H || cdna_numel(dt) != H || !cdna_contig(al) || !cdna_contig(dt))
        return CDNA_NO(RAD_E_SHAPE);
    if (st->rank != 4 || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K)
        return CDNA_NO(RAD_E_SHAPE);
    /* A state row is 128 dense floats, read and written as float4s. */
    if (st->stride[3] != 1 || st->stride[2] != K || st->stride[0] % 4 || st->stride[1] % 4 ||
        !cdna_aligned(st->data, 16))
        return CDNA_NO(RAD_E_STRIDE);
    if (idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < 1) return CDNA_NO(RAD_E_SHAPE);
    if ((acc && (cdna_numel(acc) < N || acc->stride[acc->rank - 1] != 1)) ||
        (init && (cdna_numel(init) < N || init->stride[init->rank - 1] != 1)))
        return CDNA_NO(RAD_E_SHAPE);

    g.q = (const uint16_t*)q->data;  g.k = (const uint16_t*)k->data;
    g.v = (const uint16_t*)v->data;  g.a = (const uint16_t*)ga->data;
    g.b = (const uint16_t*)gb->data; g.o = (uint16_t*)o->data;
    g.qp = qp; g.kp = kp; g.vp = vp; g.ap = ap; g.bp = bp; g.op = op;
    g.alog = (const float*)al->data; g.dtb = (const float*)dt->data;
    g.state = (float*)st->data; g.ss0 = st->stride[0]; g.ss1 = st->stride[1]; g.slots = st->shape[0];
    g.sidx = (const int*)idx->data; g.is0 = idx->stride[0]; g.is1 = idx->stride[1];
    g.iw = idx->shape[1];
    g.cu = (const int*)cu->data;
    g.acc = acc ? (const int*)acc->data : nullptr;
    g.init = init ? (const int*)init->data : nullptr;
    g.H = (int)H; g.V = (int)V; g.n = (int)n;
    {
        const char* form = cdna_gets(a, "state_form");
        if (form && !strcmp(form, "anchor")) g.anchor = 1;
        else if (form && strcmp(form, "per_candidate")) return CDNA_NO(RAD_E_INVAL);
    }
    if (g.anchor) {
        /* The committed column 0 and the factor column 3, and a record (libref's rec_len) that
         * fits the head's block at least once. */
        g.rlen = (int)(1 + n * (K + V + 1));
        g.tmax = (int)(V * K / g.rlen);
        if (g.iw < 4 || g.tmax < 1) return CDNA_NO(RAD_E_SHAPE);
    }

    /* The fused gate: in place on o, a wave's columns read whole before they are written. */
    auto gate = [&]() -> int {
        if (hipGetLastError() != hipSuccess) return CDNA_NO(RAD_E_DEVICE);
        if (!zg) return RAD_OK;
        const long long T0 = q->shape[0];
        if (zg->dtype != RAD_BF16 || gw->dtype != RAD_F32 || oq->dtype != RAD_I8 ||
            os->dtype != RAD_F32 || cdna_numel(gw) != H * V || !cdna_contig(gw))
            return CDNA_NO(RAD_E_DTYPE);
        const long long zp = gdp_rows(zg, T0, H * V), oqp = gdp_rows(oq, T0, H * V),
                        osp = gdp_rows(os, T0, H * V / 128);
        if (zp < 0 || oqp < 0 || osp < 0 || (H * V) % 128) return CDNA_NO(RAD_E_STRIDE);
        float neps = (float)cdna_getf_or(a, "norm_eps", 1e-5);
        if (!isfinite(neps) || neps <= 0.f) return CDNA_NO(RAD_E_SHAPE);
        return cdna_gdp_gate_had_i8g_launch((const uint16_t*)zg->data, (const uint16_t*)o->data,
                                            (const float*)gw->data, (uint16_t*)o->data,
                                            (int8_t*)oq->data, (float*)os->data, T0, H * V, V,
                                            zp, op, op, oqp, osp, neps, (hipStream_t)stream);
    };
    hipStream_t hs0 = (hipStream_t)stream;
    if (!g.verify) {  /* 16-row slices measured fastest at NemoChonk (8 and 32 are 1.7x slower) */
        constexpr int rwp = 16;
        const dim3 grid((unsigned)(V / rwp), (unsigned)H, (unsigned)N);
#define CDNA_GDP_PCASE(RWv)                                                                        \
        if (rwp == RWv) {                                                                          \
            const dim3 blk(RWv * 16 + 32 * kTB);                                                   \
            switch (g.n) {                                                                         \
            case 1: hipLaunchKernelGGL((cdna_gdp_prefill_kernel<RWv, 16, 1>), grid, blk, 0, hs0, g); break; \
            case 2: hipLaunchKernelGGL((cdna_gdp_prefill_kernel<RWv, 16, 2>), grid, blk, 0, hs0, g); break; \
            case 3: hipLaunchKernelGGL((cdna_gdp_prefill_kernel<RWv, 16, 3>), grid, blk, 0, hs0, g); break; \
            default: hipLaunchKernelGGL((cdna_gdp_prefill_kernel<RWv, 16, 4>), grid, blk, 0, hs0, g); break; \
            }                                                                                      \
        } else
        CDNA_GDP_PCASE(16) {}
#undef CDNA_GDP_PCASE
        return gate();
    }
    /* Small slices spread a sequence's heads over more CUs (the kernel is VALU-issue bound). */
    int rw = 16, lpr = 16;
    gdp_cfg_override(g, &rw, &lpr);
    const dim3 grid((unsigned)(V / rw), (unsigned)H, (unsigned)N);
    hipStream_t hs = (hipStream_t)stream;
#define CDNA_GDP_CASE(RWv, LPRv)                                                                   \
    if (rw == RWv && lpr == LPRv) {                                                                \
        switch (g.n) {                                                                             \
        case 1: hipLaunchKernelGGL((cdna_gdp_update_kernel<RWv, LPRv, 1>), grid, dim3(RWv * LPRv), 0, hs, g); break; \
        case 2: hipLaunchKernelGGL((cdna_gdp_update_kernel<RWv, LPRv, 2>), grid, dim3(RWv * LPRv), 0, hs, g); break; \
        case 3: hipLaunchKernelGGL((cdna_gdp_update_kernel<RWv, LPRv, 3>), grid, dim3(RWv * LPRv), 0, hs, g); break; \
        default: hipLaunchKernelGGL((cdna_gdp_update_kernel<RWv, LPRv, 4>), grid, dim3(RWv * LPRv), 0, hs, g); break; \
        }                                                                                          \
    } else
    /* An anchor verify: the replay, then the tokens (see the file comment). */
    for (int ph = g.anchor ? 1 : 0; ph <= (g.anchor ? 2 : 0); ++ph) {
        g.phase = ph;
        CDNA_GDP_CASE(32, 8) CDNA_GDP_CASE(32, 16)
        CDNA_GDP_CASE(16, 8) CDNA_GDP_CASE(16, 16) CDNA_GDP_CASE(8, 16)
        return CDNA_NO(RAD_E_SHAPE);
    }
#undef CDNA_GDP_CASE
    return gate();
}

}  /* namespace */

/* Scratch for the fused projection and conv (gdp_update under head_v 64, the shape 2.11's
 * mistrallarge5 fuses): kFuseRows rows at most, as a verify is a few rows a sequence. */
extern "C" int64_t cdna_rad_gdp_update_scratch(const RadArgs* a)
{
    if (!a) return 0;
    const char* mode = cdna_gets(a, "mode");
    if (!mode || strcmp(mode, "verify")) return 0;
    const long long H = cdna_geti_or(a, "heads", 0), K = cdna_geti_or(a, "head_k", 0),
                    V = cdna_geti_or(a, "head_v", 0), n = cdna_geti_or(a, "householder", 0);
    if (H < 1 || K < 1 || V < 1 || n < 1) return 0;
    const long long M = rad_param_getdim(a->p, a->n_p, "M", 1);
    const FuseScr fs = fuse_scr(std::min(std::max(M, 1LL), kFuseRows), H, n, K, V);
    return fs.ab_bytes + fs.conv_bytes;
}

extern "C" int cdna_rad_gdp_update(const RadArgs* a, RadStream s) { return gdp_launch(a, s, false); }
extern "C" int cdna_rad_gdp_chunk(const RadArgs* a, RadStream s) { return gdp_launch(a, s, true); }
