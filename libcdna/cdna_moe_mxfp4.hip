/* cdna_moe_mxfp4.hip -- `moe_gemm_q` over canonical OCP-MXFP4 experts (dtype mxfp4a8) for AMD
 * CDNA1 (gfx908, Instinct MI100, Wave64): NemoChonk-Nano's latent experts (w1 4096 x 768, w2
 * 768 x 4096, 512 of them, top 10) and any other MXFP4 grouped GEMM libr4d's moe_gemm_mxfp4a8
 * serves.
 *
 *   y[i, n] = sum over 32-K groups g of (sum_k a[row(i), k] w_e[n, k]) * a_scale[row(i), g'] * 2^(E_e[n, g] - 127)
 *
 * e the expert whose offset range holds sorted row i, g' the activation's group (a_group 32 or 128).
 * The weights stay as the checkpoint stores them (two e2m1 codes a byte, the even element in the low
 * nibble, an E8M0 byte a (row, 32 of K)), read in place from VRAM or from a mapped host pool through
 * the per-expert pointer tables: expert e is entry e / 2 of the even (`w`, `w_scale`) or odd (`w_odd`,
 * `w_odd_scale`) table, or the stacked planes at a byte step.
 *
 * Arithmetic: both sides decode to f16. An e2m1 code becomes its value times 2^-13 (so 0.5 is still
 * an f16 normal), built by a v_perm_b32 table lookup on the magnitude with the sign or-ed in; an
 * E4M3 byte becomes its exact f16. Every product is exact in f32, so each 32-K group's dot is the
 * exact sum the reference forms up to f32 association; the 2^13 goes back with the activation
 * scale (an exact power of two) and the E8M0 scale is applied last, as libref does.
 *
 * Two forms:
 *   - mx_gemv (decode, verify and short prefill, routed rows <= 640): one block a (column tile,
 *     run of up to MR rows of one expert). Four lanes share an expert row, each streaming 16 B (one
 *     32-K group and its scale byte) at a time with v_dot2_f32_f16 against the run's activation in
 *     LDS, the next chunks in flight. The row's lanes fold the groups in K order through shuffles,
 *     the reference's sequence, so huge cancelling exponents round as libref's do. The grid's y is
 *     the sorted row a run starts at: a block whose row does not start a run returns at once, so
 *     no routing scan or scratch is needed, and the weights are read once for all the run's rows.
 *   - mx_mfma (prefill): one block a (64-column tile, 32-row chunk of one expert), the chunks
 *     enumerated by a block scan of the offsets; 64-K stages of activation and decoded weight in LDS,
 *     v_mfma_f32_16x16x16f16, each 32-K group folded in f32 at its two scales.
 * Rows no expert owns (a dropped slot, a token past `a`, rows past the last offset) are written zero.
 */

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

/* Passed by value: no padding bytes (recorded passes compare argument bytes). */
struct MxArgs {
    const uint8_t* a;
    const float*   as;
    const void*    w0;
    const void*    w1;
    const void*    s0;
    const void*    s1;
    const int*     sorted;
    const int*     off;
    uint16_t*      y;
    long long      wstep0, wstep1, sstep0, sstep1;   /* 0: a pointer table */
    long long      ar, asr, yr;
    int            wrow0, wrow1, srow0, srow1;
    int            n0, n1, k0, k1;
    int            T, Arows, N, K;
    int            experts, topk, sorted_a, parts;
    int            ag_shift, nt;
};
static_assert(sizeof(MxArgs) == 9 * 8 + 7 * 8 + 18 * 4, "MxArgs must have no padding");

#ifndef MX_NT_LOADS
#define MX_NT_LOADS 0
#endif

#ifndef MX_WAVES
#define MX_WAVES 4
#endif

constexpr float kFold = 8192.0f;   /* 2^13: the weight's f16 is its value times 2^-13 */

/* Global (not flat) loads: the tables hold device or device-mapped host addresses, and a flat
 * load also counts on the LDS counter, so every LDS wait and barrier would wait on the weight
 * stream in flight. */
#define MX_G __attribute__((address_space(1)))
__device__ __forceinline__ const uint8_t* mx_entry(const void* base, long long step, int i)
{
    return step ? (const uint8_t*)base + (long long)i * step
                : ((const uint8_t* const MX_G*)base)[i];
}
__device__ __forceinline__ uint32_t mx_ldb(const uint8_t* p) { return *(const uint8_t MX_G*)p; }

__device__ __forceinline__ float mx_e8m0(uint32_t e)
{
    return __uint_as_float(e == 255u ? 0x7fc00000u : e ? (e << 23) : 0x00400000u);
}

/* Eight e2m1 codes (element 2j in the low nibble of byte j) -> four f16x2 words in k order, each
 * value times 2^-13: every one an f16 normal (0.5 is 2^-14), its low byte zero, its high byte the
 * table's entry for the 3-bit magnitude (v_perm_b32) with the sign in bit 7. */
__device__ __forceinline__ void mx_codes8(uint32_t w, uint32_t* d)
{
    constexpr uint32_t T0 = 0x0A080400u, T1 = 0x12100E0Cu;   /* 0, .5, 1, 1.5 | 2, 3, 4, 6 */
    const uint32_t be = __builtin_amdgcn_perm(T1, T0, w & 0x07070707u) | ((w & 0x08080808u) << 4);
    const uint32_t bo = __builtin_amdgcn_perm(T1, T0, (w >> 4) & 0x07070707u) | (w & 0x80808080u);
    d[0] = __builtin_amdgcn_perm(bo, be, 0x040c000cu);
    d[1] = __builtin_amdgcn_perm(bo, be, 0x050c010cu);
    d[2] = __builtin_amdgcn_perm(bo, be, 0x060c020cu);
    d[3] = __builtin_amdgcn_perm(bo, be, 0x070c030cu);
}

/* An E4M3 byte's exact f16 (E4M3 is a subset of f16's normals; its NaN codes never come from
 * quant_act_fp8). */
__device__ __forceinline__ uint32_t mx_e4m3_h(uint32_t b)
{
    const uint32_t mag = b & 0x7fu;
    float v = mag >= 8u ? __uint_as_float((((mag >> 3) + 120u) << 23) | ((mag & 7u) << 20))
                        : (float)mag * 0.001953125f;
    return (uint32_t)f32_to_f16((b & 0x80u) ? -v : v);
}
/* Eight E4M3 bytes (x = elements 0..3, z = 4..7) -> four f16x2 words in k order. */
__device__ __forceinline__ uint4 mx_act8(uint32_t x, uint32_t z)
{
    uint4 r;
    r.x = mx_e4m3_h(x & 0xffu)         | (mx_e4m3_h((x >> 8) & 0xffu) << 16);
    r.y = mx_e4m3_h((x >> 16) & 0xffu) | (mx_e4m3_h(x >> 24) << 16);
    r.z = mx_e4m3_h(z & 0xffu)         | (mx_e4m3_h((z >> 8) & 0xffu) << 16);
    r.w = mx_e4m3_h((z >> 16) & 0xffu) | (mx_e4m3_h(z >> 24) << 16);
    return r;
}

/* Output column n's weight row in its class (narrower odd classes fill each part's leading
 * columns), or -1 where the class has none. */
__device__ __forceinline__ int mx_wrow(const MxArgs& m, int n, int ncl)
{
    if (n >= m.N) return -1;
    if (m.parts == 1) return n < ncl ? n : -1;
    const int fy = m.N / m.parts, np = ncl / m.parts;
    const int part = n / fy, within = n - part * fy;
    return within < np ? part * np + within : -1;
}

/* ================================================================== decode / verify: mx_gemv */

/* One lane's batch: up to four 16-byte code chunks of one expert row and their scale bytes. */
constexpr int CPB = 2;   /* chunks a lane holds a batch: two in flight beside two in use */
struct MxBatch {
    uint4    w[CPB];
    uint32_t s[CPB];
};

/* What a block knows of its expert. */
struct MxRun {
    const uint8_t* w;
    const uint8_t* ws;
    int ncl, wrow, srow, cpl;
};

typedef unsigned mx_u32x4 __attribute__((ext_vector_type(4)));
/* A 16-byte code chunk, streamed (read once a step; kept out of the way of the activation). */
__device__ __forceinline__ uint4 mx_ldw(const uint8_t* p)
{
#if MX_NT_LOADS
    const mx_u32x4 v = __builtin_nontemporal_load((const mx_u32x4 MX_G*)p);
#else
    const mx_u32x4 v = *(const mx_u32x4 MX_G*)p;
#endif
    return make_uint4(v.x, v.y, v.z, v.w);
}

template <int LPR>
__device__ __forceinline__ void mx_load(const MxArgs& m, const MxRun& u, int c, int cb, int l,
                                        MxBatch& b)
{
    const int wn = c < m.nt ? mx_wrow(m, (int)blockIdx.x * m.nt + c, u.ncl) : -1;
    const uint8_t* wr = u.w + (long long)(wn < 0 ? 0 : wn) * u.wrow;
    const uint8_t* sr = u.ws + (long long)(wn < 0 ? 0 : wn) * u.srow;
#pragma unroll
    for (int j = 0; j < CPB; ++j) {
        const int g = l + (cb + j) * LPR;
        if (wn >= 0 && cb + j < u.cpl) {
            b.w[j] = mx_ldw(wr + g * 16);
            b.s[j] = mx_ldb(sr + g);
        } else {
            b.w[j] = make_uint4(0, 0, 0, 0);
            b.s[j] = 0;
        }
    }
}

/* The streaming loop over the block's columns for a run of R rows: a lane's next batch is in
 * flight while it computes the current one. */
template <int LPR, int R>
__device__ __forceinline__ void mx_gemv_rows(const MxArgs& m, const MxRun& u, MxBatch cur,
                                             const uint32_t* act, const float* asc, int y0,
                                             const int* arow)
{
    constexpr int RPW = 64 / LPR;
    const int lane = (int)threadIdx.x & 63, wave = (int)threadIdx.x >> 6;
    const int sub = lane / LPR, l = lane % LPR;
    const int K2 = m.K >> 1, Gs = m.K >> 5;
    int base = wave * RPW, cb = 0;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (;;) {
        int base2 = base, cb2 = cb + CPB;
        if (cb2 >= u.cpl) { cb2 = 0; base2 = base + 4 * RPW; }
        const bool more = base2 < m.nt;
        MxBatch nxt;
        if (more) mx_load<LPR>(m, u, base2 + sub, cb2, l, nxt);
#pragma unroll
        for (int j = 0; j < CPB; ++j) {
            if (cb + j >= u.cpl) break;
            const int g = l + (cb + j) * LPR;
            const float wsc = mx_e8m0(cur.s[j]);
            const uint32_t wq[4] = { cur.w[j].x, cur.w[j].y, cur.w[j].z, cur.w[j].w };
            float p[R];
#pragma unroll
            for (int r = 0; r < R; ++r) p[r] = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t d[4];
                mx_codes8(wq[q], d);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 av = *(const uint4*)(act + r * K2 + g * 16 + q * 4);
                    p[r] = dot2_f16x2(av.x, d[0], p[r]);
                    p[r] = dot2_f16x2(av.y, d[1], p[r]);
                    p[r] = dot2_f16x2(av.z, d[2], p[r]);
                    p[r] = dot2_f16x2(av.w, d[3], p[r]);
                }
            }
            /* Chunk j holds groups j*LPR + 0 .. LPR-1 in lane order: every lane of the row adds
             * them in that order, so the sum keeps the reference's sequence (per 32 of K, in K
             * order); a tree would round differently where huge exponents cancel. */
            const int src = lane & ~(LPR - 1);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float f = (p[r] * asc[r * Gs + g]) * wsc;
#pragma unroll
                for (int t = 0; t < LPR; ++t) acc[r] += __shfl(f, src + t, 64);
            }
        }
        if (cb2 == 0) {
            /* The row is done (every lane of it holds the sum): write. */
            const int c = base + sub, n = (int)blockIdx.x * m.nt + c;
            if (l == 0 && c < m.nt && n < m.N) {
                const bool okw = mx_wrow(m, n, u.ncl) >= 0;
#pragma unroll
                for (int r = 0; r < R; ++r)
                    m.y[(long long)(y0 + r) * m.yr + n] =
                        (arow[r] >= 0 && okw) ? f32_to_bf16(acc[r]) : (uint16_t)0;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.0f;
        }
        if (!more) break;
        cur = nxt;
        base = base2;
        cb = cb2;
    }
}

template <int LPR, int MR>
__global__ void __launch_bounds__(256) CDNA_WAVES(MX_WAVES) mx_gemv_kernel(MxArgs m)
{
    extern __shared__ __align__(16) uint32_t lds[];   /* MR x K/2 activation words, then MR x K/32 scales */
    __shared__ int s_e, s_lo, s_end;
    __shared__ const uint8_t* s_w;
    __shared__ const uint8_t* s_ws;
    const int tid = (int)threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int y0 = (int)blockIdx.y, n_base = (int)blockIdx.x * m.nt;
    /* The run's slots go out first (the activation rows hang off them), then every candidate
     * expert's offsets and table entries at once (at most 512 experts: two a thread), so the
     * expert's weight pointers are known one round trip after the start. */
    int slot[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) slot[r] = y0 + r < m.T ? m.sorted[y0 + r] : -1;
    if (tid == 0) s_e = -1;
    {
        const int e0 = tid, e1 = tid + 256;
        const bool h0 = e0 < m.experts, h1 = e1 < m.experts;
        const int lo0 = h0 ? m.off[e0] : 0, hi0 = h0 ? m.off[e0 + 1] : 0;
        const int lo1 = h1 ? m.off[e1] : 0, hi1 = h1 ? m.off[e1 + 1] : 0;
        const int c = tid & 1;   /* e0 and e1 share a parity */
        const void* tw = c ? m.w1 : m.w0;
        const void* ts = c ? m.s1 : m.s0;
        const long long sw = c ? m.wstep1 : m.wstep0, ss = c ? m.sstep1 : m.sstep0;
        const uint8_t* pw0 = h0 ? mx_entry(tw, sw, e0 >> 1) : nullptr;
        const uint8_t* ps0 = h0 ? mx_entry(ts, ss, e0 >> 1) : nullptr;
        const uint8_t* pw1 = h1 ? mx_entry(tw, sw, e1 >> 1) : nullptr;
        const uint8_t* ps1 = h1 ? mx_entry(ts, ss, e1 >> 1) : nullptr;
        __syncthreads();
        if (h0 && lo0 <= y0 && y0 < hi0) { s_e = e0; s_lo = lo0; s_end = hi0; s_w = pw0; s_ws = ps0; }
        if (h1 && lo1 <= y0 && y0 < hi1) { s_e = e1; s_lo = lo1; s_end = hi1; s_w = pw1; s_ws = ps1; }
    }
    __syncthreads();
    const int e = s_e;
    if (e < 0) {
        /* Past the last offset (or a row no range holds): this block owns the row's zeros. */
        if (y0 >= m.off[m.experts])
            for (int c = tid; c < m.nt; c += 256)
                if (n_base + c < m.N) m.y[(long long)y0 * m.yr + n_base + c] = 0;
        return;
    }
    const int end = s_end;
    const int cls = e & 1;
    /* A run starts at the expert's first row and every MR rows after it. */
    if (MR > 1 && (y0 - s_lo) % MR) return;
    MxRun u;
    u.w    = s_w;
    u.ws   = s_ws;
    u.ncl  = cls ? m.n1 : m.n0;
    u.wrow = cls ? m.wrow1 : m.wrow0;
    u.srow = cls ? m.srow1 : m.srow0;
    const int kcl = cls ? m.k1 : m.k0, G = kcl >> 5, Gs = m.K >> 5;
    u.cpl = G / LPR;

    const int rows = min(MR, end - y0);
    int arow[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
        const int i = y0 + r;
        int ar = -1;
        if (r < rows) {
            const int sv = slot[r];
            if (sv >= 0) {
                ar = m.sorted_a ? i : sv / m.topk;
                if (ar >= m.Arows) ar = -1;
            }
        }
        arow[r] = ar;
    }
    /* The activation's bytes and scales first (up to 8192 of K in registers), then the first
     * weight batch, so waiting on the activation does not wait on the weights. */
    constexpr int AJ = MR >= 4 ? 1 : 2;
    uint2 araw[MR][AJ];
    float ascr[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) {
#pragma unroll
        for (int q = 0; q < AJ; ++q) {
            const int j = tid + q * 256;
            araw[r][q] = (arow[r] >= 0 && j < (kcl >> 3))
                ? *(const uint2*)(m.a + (long long)arow[r] * m.ar + j * 8) : make_uint2(0, 0);
        }
        ascr[r] = (arow[r] >= 0 && tid < G)
            ? m.as[(long long)arow[r] * m.asr + (tid >> m.ag_shift)] : 0.0f;
    }
    constexpr int RPW = 64 / LPR;
    MxBatch first;
    mx_load<LPR>(m, u, wave * RPW + lane / LPR, 0, lane % LPR, first);

    /* Stage the activation as f16 pairs, and its scales times 2^13. */
    uint32_t* act = lds;
    float* asc = (float*)(lds + MR * (m.K >> 1));
#pragma unroll
    for (int r = 0; r < MR; ++r) {
#pragma unroll
        for (int q = 0; q < AJ; ++q) {
            const int j = tid + q * 256;
            if (j < (kcl >> 3))
                *(uint4*)(act + r * (m.K >> 1) + j * 4) = mx_act8(araw[r][q].x, araw[r][q].y);
        }
        for (int j = tid + AJ * 256; j < (kcl >> 3); j += 256) {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (arow[r] >= 0) {
                const uint2 b = *(const uint2*)(m.a + (long long)arow[r] * m.ar + j * 8);
                v = mx_act8(b.x, b.y);
            }
            *(uint4*)(act + r * (m.K >> 1) + j * 4) = v;
        }
        if (tid < G) asc[r * Gs + tid] = ascr[r] * kFold;
        for (int g = tid + 256; g < G; g += 256)
            asc[r * Gs + g] = arow[r] >= 0
                ? m.as[(long long)arow[r] * m.asr + (g >> m.ag_shift)] * kFold : 0.0f;
    }
    __syncthreads();
    if (MR == 1 || rows == 1)  mx_gemv_rows<LPR, 1>(m, u, first, act, asc, y0, arow);
    else if (MR == 2 || rows == 2) mx_gemv_rows<LPR, (MR >= 2 ? 2 : 1)>(m, u, first, act, asc, y0, arow);
    else if (rows == 3)        mx_gemv_rows<LPR, (MR >= 3 ? 3 : 1)>(m, u, first, act, asc, y0, arow);
    else                       mx_gemv_rows<LPR, MR>(m, u, first, act, asc, y0, arow);
}

/* ================================================================== prefill: mx_mfma */

constexpr int PBM = 32, PBN = 64, PBK = 64, PLD = PBK / 2 + 4;

__global__ void __launch_bounds__(256) mx_mfma_kernel(MxArgs m)
{
    __shared__ int s_scan[256];
    __shared__ int s_job[2];
    __shared__ int s_arow[PBM];
    __shared__ __align__(16) uint32_t sA[PBM][PLD];
    __shared__ __align__(16) uint32_t sW[PBN][PLD];
    __shared__ float sAs[PBM][PBK / 32];
    __shared__ float sWs[PBN][PBK / 32];

    const int tid = (int)threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int job = (int)blockIdx.y, n_base = (int)blockIdx.x * PBN;

    /* Chunks of PBM rows an expert, enumerated: thread t owns experts 2t and 2t + 1. */
    int t0 = 0, t1 = 0;
    {
        const int e0 = 2 * tid, e1 = 2 * tid + 1;
        if (e0 < m.experts) t0 = (m.off[e0 + 1] - m.off[e0] + PBM - 1) / PBM;
        if (e1 < m.experts) t1 = (m.off[e1 + 1] - m.off[e1] + PBM - 1) / PBM;
    }
    s_scan[tid] = t0 + t1;
    if (tid == 0) s_job[0] = -1;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {
        const int v = tid >= o ? s_scan[tid - o] : 0;
        __syncthreads();
        s_scan[tid] += v;
        __syncthreads();
    }
    {
        const int incl = s_scan[tid], excl = incl - t0 - t1;
        if (job >= excl && job < excl + t0) { s_job[0] = 2 * tid; s_job[1] = job - excl; }
        else if (job >= excl + t0 && job < incl) { s_job[0] = 2 * tid + 1; s_job[1] = job - excl - t0; }
    }
    __syncthreads();
    const int e = s_job[0];
    if (e < 0) {
        /* Past the chunks: zero the rows past the last offset, PBM a job. */
        const int z0 = m.off[m.experts] + (job - s_scan[255]) * PBM;
        for (int i = tid; i < PBM * PBN; i += 256) {
            const int r = z0 + i / PBN, n = n_base + i % PBN;
            if (r >= z0 && r < m.T && n < m.N) m.y[(long long)r * m.yr + n] = 0;
        }
        return;
    }
    const int r0 = m.off[e] + s_job[1] * PBM, rend = min(r0 + PBM, m.off[e + 1]);
    const int cls = e & 1;
    const uint8_t* w  = mx_entry(cls ? m.w1 : m.w0, cls ? m.wstep1 : m.wstep0, e >> 1);
    const uint8_t* ws = mx_entry(cls ? m.s1 : m.s0, cls ? m.sstep1 : m.sstep0, e >> 1);
    const int ncl = cls ? m.n1 : m.n0, kcl = cls ? m.k1 : m.k0;
    const int wrow = cls ? m.wrow1 : m.wrow0, srow = cls ? m.srow1 : m.srow0;

    if (tid < PBM) {
        const int i = r0 + tid;
        int ar = -1;
        if (i < rend) {
            const int s = m.sorted[i];
            if (s >= 0) {
                ar = m.sorted_a ? i : s / m.topk;
                if (ar >= m.Arows) ar = -1;
            }
        }
        s_arow[tid] = ar;
    }
    __syncthreads();

    /* Staging roles: A, thread t -> row t / 8, 8 bytes at (t % 8) * 8; W, thread t -> column
     * t / 4, 8 bytes (16 codes) at (t % 4) * 8. */
    const int a_r = tid >> 3, a_p = tid & 7;
    const int w_c = tid >> 2, w_p = tid & 3;
    const int a_row = s_arow[a_r];
    const int w_n = mx_wrow(m, n_base + w_c, ncl);
    const uint8_t* a_src = m.a + (long long)(a_row < 0 ? 0 : a_row) * m.ar + a_p * 8;
    const uint8_t* w_src = w + (long long)(w_n < 0 ? 0 : w_n) * wrow + w_p * 8;
    /* Scales: threads 0..63 the activation's (row t / 2, group t % 2), 64..191 the weight's
     * (column (t - 64) / 2, group t % 2). */
    const int sa_r = tid >> 1, sw_c = (tid - 64) >> 1, s_g = tid & 1;
    const int sa_row = tid < 64 ? s_arow[sa_r] : -1;
    const int sw_n = (tid >= 64 && tid < 192) ? mx_wrow(m, n_base + sw_c, ncl) : -1;

    uint2 ra = make_uint2(0, 0), rw = make_uint2(0, 0);
    float rsa = 0.0f;
    uint32_t rsw = 0;
    auto load = [&](int k0) {
        ra = a_row >= 0 ? *(const uint2*)(a_src + k0) : make_uint2(0, 0);
        rw = w_n >= 0 ? *(const uint2*)(w_src + (k0 >> 1)) : make_uint2(0, 0);
        if (tid < 64)
            rsa = sa_row >= 0
                ? m.as[(long long)sa_row * m.asr + (((k0 >> 5) + s_g) >> m.ag_shift)] * kFold : 0.0f;
        else if (sw_n >= 0)
            rsw = ws[(long long)sw_n * srow + (k0 >> 5) + s_g];
    };

    v4float acc[2] = { {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f} };
    const int fr = lane & 15, fq = lane >> 4;
    const int wc = wave * 16;
    load(0);
    for (int k0 = 0; k0 < kcl; k0 += PBK) {
        *(uint4*)&sA[a_r][a_p * 4] = mx_act8(ra.x, ra.y);
        {
            uint32_t d[8];
            mx_codes8(rw.x, d);
            mx_codes8(rw.y, d + 4);
            *(uint4*)&sW[w_c][w_p * 8]     = make_uint4(d[0], d[1], d[2], d[3]);
            *(uint4*)&sW[w_c][w_p * 8 + 4] = make_uint4(d[4], d[5], d[6], d[7]);
        }
        if (tid < 64) sAs[sa_r][s_g] = rsa;
        else if (tid < 192) sWs[sw_c][s_g] = sw_n >= 0 ? mx_e8m0(rsw) : 0.0f;
        __syncthreads();
        if (k0 + PBK < kcl) load(k0 + PBK);
#pragma unroll
        for (int g = 0; g < PBK / 32; ++g) {
            v4float raw[2] = { {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f} };
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kd = g * 16 + ks * 8 + fq * 2;
                v4half bf, af0, af1;
                __builtin_memcpy(&bf, &sW[wc + fr][kd], 8);
                __builtin_memcpy(&af0, &sA[fr][kd], 8);
                __builtin_memcpy(&af1, &sA[16 + fr][kd], 8);
                raw[0] = mfma_f16(af0, bf, raw[0]);
                raw[1] = mfma_f16(af1, bf, raw[1]);
            }
            const float wsc = sWs[wc + fr][g];
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc[h][i] += (raw[h][i] * sAs[h * 16 + fq * 4 + i][g]) * wsc;
        }
        __syncthreads();
    }
    const int n = n_base + wc + fr;
    const bool okn = n < m.N, okw = mx_wrow(m, n, ncl) >= 0;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rl = h * 16 + fq * 4 + i, r = r0 + rl;
            if (r < rend && okn)
                m.y[(long long)r * m.yr + n] =
                    (s_arow[rl] >= 0 && okw) ? f32_to_bf16(acc[h][i]) : (uint16_t)0;
        }
}

/* ================================================================== host */

int mx_table(const RadTensor* t, uint32_t dtype, int bits, long long experts, long long n,
             long long k, long long* step, int* row)
{
    if (!t || !t->data || t->rank != 3 || t->dtype != dtype || t->shape[0] < experts ||
        t->shape[1] != n || t->shape[2] != k || t->stride[2] != 1 || t->stride[1] < k ||
        (t->stride[1] * bits) % 8 || t->stride[1] * bits / 8 > 0x7fffffff)
        return CDNA_NO(RAD_E_SHAPE);
    if (t->stride[0] && (t->stride[0] < n * t->stride[1] || (t->stride[0] * bits) % 8))
        return CDNA_NO(RAD_E_STRIDE);
    *step = t->stride[0] * bits / 8;
    *row = (int)(t->stride[1] * bits / 8);
    return RAD_OK;
}

int env_int(const char* name, int def)
{
    const char* v = getenv(name);
    return v && *v ? atoi(v) : def;
}

template <int LPR>
int launch_gemv(const MxArgs& m, int mr, dim3 grid, size_t shm, hipStream_t s)
{
    if (mr == 1) CDNA_KLAUNCH_SHM((mx_gemv_kernel<LPR, 1>), grid, dim3(256), shm, s, m);
    else if (mr == 2) CDNA_KLAUNCH_SHM((mx_gemv_kernel<LPR, 2>), grid, dim3(256), shm, s, m);
    else CDNA_KLAUNCH_SHM((mx_gemv_kernel<LPR, 4>), grid, dim3(256), shm, s, m);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int cdna_rad_moe_gemm_mxfp4(const RadArgs* a, RadStream stream)
{
    if (!a || a->n_t < 9) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *A = cdna_opt(a, 0), *AS = cdna_opt(a, 1), *so = cdna_opt(a, 4),
                    *off = cdna_opt(a, 5), *Y = cdna_opt(a, 8);
    if (!A || !AS || !so || !off || !Y || !A->data || !AS->data || !so->data || !off->data ||
        !Y->data)
        return CDNA_NO(RAD_E_INVAL);
    const char* dt = cdna_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "mxfp4a8")) return CDNA_NO(RAD_E_DTYPE);
    const long long n0 = cdna_geti_or(a, "N", 0), k0 = cdna_geti_or(a, "K", 0);
    const long long nn[2] = { n0, cdna_geti_or(a, "N_odd", n0) };
    const long long kk[2] = { k0, cdna_geti_or(a, "K_odd", k0) };
    const long long ne = cdna_geti_or(a, "n_expert", 0), top = cdna_geti_or(a, "top_k", 0);
    const long long parts = cdna_geti_or(a, "parts", 1);
    if (ne < 2 || ne > 512 || top < 1 || top > ne || parts < 1 || parts > 0x7fffffff ||
        cdna_geti_or(a, "group", 0) != 128)
        return CDNA_NO(RAD_E_SHAPE);
    const long long ag = cdna_geti_or(a, "a_group", 128);
    if (ag != 128 && ag != 32) return CDNA_NO(RAD_E_SHAPE);

    MxArgs m{};
    m.ag_shift = ag == 128 ? 2 : 0;
    const RadTensor* w[2] = { cdna_opt(a, 2), cdna_opt(a, 6) };
    const RadTensor* s[2] = { cdna_opt(a, 3), cdna_opt(a, 7) };
    long long wstep[2], sstep[2];
    int wrow[2], srow[2];
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 1 || nn[q] > 0x7fffffff - 64 || kk[q] < 128 || kk[q] > 0x7fffffff ||
            kk[q] % 128 || nn[q] % parts)
            return CDNA_NO(RAD_E_SHAPE);
        int rc = mx_table(w[q], RAD_FP4E2M1, 4, (ne + 1 - q) / 2, nn[q], kk[q], &wstep[q], &wrow[q]);
        if (rc < 0) return rc;
        const uint32_t sdt = s[q] ? s[q]->dtype : 0;
        if (sdt != RAD_U8 && sdt != RAD_E8M0) return CDNA_NO(RAD_E_DTYPE);
        rc = mx_table(s[q], sdt, 8, (ne + 1 - q) / 2, nn[q], kk[q] / 32, &sstep[q], &srow[q]);
        if (rc < 0) return rc;
        /* 16-byte weight loads: a stacked plane's rows and steps, and its base, on 16 bytes (a
         * pointer table's entries are the loader's, 256-aligned). */
        if (wrow[q] % 16 || (wstep[q] && (wstep[q] % 16 || !cdna_aligned(w[q]->data, 16))))
            return CDNA_NO(RAD_E_ALIGN);
    }
    m.w0 = w[0]->data; m.w1 = w[1]->data; m.s0 = s[0]->data; m.s1 = s[1]->data;
    m.wstep0 = wstep[0]; m.wstep1 = wstep[1]; m.sstep0 = sstep[0]; m.sstep1 = sstep[1];
    m.wrow0 = wrow[0]; m.wrow1 = wrow[1]; m.srow0 = srow[0]; m.srow1 = srow[1];
    m.n0 = (int)nn[0]; m.n1 = (int)nn[1]; m.k0 = (int)kk[0]; m.k1 = (int)kk[1];
    m.N = (int)(nn[0] > nn[1] ? nn[0] : nn[1]);
    m.K = (int)(kk[0] > kk[1] ? kk[0] : kk[1]);
    if (A->dtype != RAD_F8E4M3 || AS->dtype != RAD_F32 || Y->dtype != RAD_BF16 ||
        so->dtype != RAD_I32 || off->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    if (A->rank != 2 || A->shape[1] != m.K || A->stride[1] != 1 || A->stride[0] < m.K ||
        A->shape[0] > 0x7fffffff || AS->rank != 2 || AS->shape[0] != A->shape[0] ||
        AS->shape[1] != m.K / ag || AS->stride[1] != 1 || AS->stride[0] < m.K / ag ||
        Y->rank != 2 || Y->shape[0] < 1 || Y->shape[0] > 0x7fffffff || Y->shape[1] != m.N ||
        Y->stride[1] != 1 || Y->stride[0] < m.N || so->rank != 1 || so->stride[0] != 1 ||
        so->shape[0] < Y->shape[0] || off->rank != 1 || off->stride[0] != 1 ||
        off->shape[0] < ne + 1)
        return CDNA_NO(RAD_E_SHAPE);
    if (A->stride[0] % 8 || !cdna_aligned(A->data, 8)) return CDNA_NO(RAD_E_ALIGN);
    const char* ord = cdna_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted")))
        return CDNA_NO(RAD_E_INVAL);
    m.sorted_a = !std::strcmp(ord, "sorted");
    m.T = (int)Y->shape[0];
    m.Arows = (int)A->shape[0];
    if (m.T % top || m.Arows < (m.sorted_a ? m.T : m.T / top)) return CDNA_NO(RAD_E_SHAPE);
    m.a = (const uint8_t*)A->data;
    m.as = (const float*)AS->data;
    m.sorted = (const int*)so->data;
    m.off = (const int*)off->data;
    m.y = (uint16_t*)Y->data;
    m.experts = (int)ne;
    m.topk = (int)top;
    m.parts = (int)parts;
    m.ar = A->stride[0];
    m.asr = AS->stride[0];
    m.yr = Y->stride[0];
    hipStream_t st = (hipStream_t)(uintptr_t)stream;

    /* Decode, verify and short prefill: up to 640 routed rows (64 tokens at top 10). With 512
     * experts a 32-row MFMA tile holds a row or two of each expert until T is in the thousands, so
     * the streaming form wins up to here (MI100, NemoChonk shapes: 1.3 vs 2.3 ms up, 1.8 vs 2.2 ms
     * down at 640 rows). A run takes the rows one token's worth of slots can put on an expert,
     * up to four. CDNA_MX_GEMV_MAX and CDNA_MX_BX override the choices (tuning). */
    const int gemv_max = env_int("CDNA_MX_GEMV_MAX", 640);
    if (m.T <= gemv_max) {
        const long long tok = (m.T + top - 1) / top;
        const int mr = tok <= 1 ? 1 : tok <= 2 ? 2 : 4;
        /* Four lanes a weight row (64 bytes of codes a load): the in-order fold costs a lane
         * LPR shuffles a chunk, and four measured fastest on both NemoChonk projections. K is a
         * multiple of 128, so every class has a multiple of four groups. */
        constexpr int lpr = 4;
        const int rpb = 4 * (64 / lpr);   /* rows a block's four waves take at once */
        /* Column tile: about 960 blocks over the live runs (at most min(T, experts) of them). */
        const long long live = m.T < ne ? m.T : ne;
        long long bx = (960 + live - 1) / live;
        if (const int fb = env_int("CDNA_MX_BX", 0)) bx = fb;
        long long nt = (m.N + bx - 1) / bx;
        nt = (nt + rpb - 1) / rpb * rpb;
        m.nt = (int)nt;
        const dim3 grid((unsigned)((m.N + nt - 1) / nt), (unsigned)m.T);
        const size_t shm = (size_t)mr * (size_t)m.K * 2 + (size_t)mr * (size_t)(m.K / 32) * 4;
        return launch_gemv<lpr>(m, mr, grid, shm, st);
    }
    m.nt = PBN;
    const long long jobs = (m.T + PBM - 1) / PBM + ne + 1;
    if (jobs > 65535) return CDNA_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((m.N + PBN - 1) / PBN), (unsigned)jobs);
    CDNA_KLAUNCH(mx_mfma_kernel, grid, dim3(256), st, m);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

/* The canonical planes as stored (codes, and an E8M0 byte a (row, 32 of K)): readable in place
 * from the container or a mapped host pool, so no relayout -- RAD_E_UNSUPPORTED is the ABI's
 * spelling of that. Any other encoding is refused. */
extern "C" int cdna_layout_moe_mxfp4(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel,
                                     const RadTensor* planes, int n, RadLayout* out)
{
    (void)p; (void)n_p; (void)planes; (void)out;
    if (operand != 2 && operand != 3 && operand != 6 && operand != 7) return RAD_E_UNSUPPORTED;
    if (!enc || !rad_enc_is(enc, "affine") || enc->transform[0] || enc->n_planes != 2)
        return RAD_E_DTYPE;
    bool codes = false, scale = false;
    for (int i = 0; i < enc->n_planes; ++i) {
        const RadEncPlane& ep = enc->plane[i];
        if (!std::strcmp(ep.role, "codes"))
            codes = ep.dtype == RAD_FP4E2M1 && ep.block[0] == 1 && ep.block[1] == 1;
        else if (!std::strcmp(ep.role, "scale"))
            scale = ep.dtype == RAD_E8M0 && ep.block[0] == 1 && ep.block[1] == 32;
    }
    if (!codes || !scale) return RAD_E_DTYPE;
    if (!sel || n != 1 || sel[0] < 0 || sel[0] >= enc->n_planes) return RAD_E_INVAL;
    return RAD_E_UNSUPPORTED;
}
