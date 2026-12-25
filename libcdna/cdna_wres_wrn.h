/* cdna_wres_wrn.h -- the row of NemoChonk-Nano's wide-residual junction (wres_write_read_rmsnorm):
 * the device body one workgroup runs over one row, and the operand rules every launcher of it
 * shares. Used by the junction's own kernel (r4d_nemochonk_elem_bf16.hip) and by the two-rank
 * all-reduce fused in front of it (r4d_ar_wres.hip), so the two are the same bytes.
 *
 * The arithmetic and every rounding point are libref's (ref_wres.cpp), in the same order: libr4d
 * builds -ffp-contract=off, so `acc + f * s` is a multiply then an add, as there. */
#pragma once
#include <hip/hip_runtime.h>

#include "cdna_r4d_shim.h"

#include <cstdint>

namespace r4d_wrn {

constexpr int kWrnMaxStreams = 8;   /* ref_wres.cpp's kMaxStreams */

/* bf16 rounding exactly as the host's rad_f32_to_bf16 (st_dt): nearest even, a NaN kept NaN. */
__device__ __forceinline__ uint16_t rne(float f) { return (uint16_t)(bf16_hi_rne_nan(f) >> 16); }
__device__ __forceinline__ float bf(uint16_t h) { return bf16_to_f32(h); }
__device__ __forceinline__ float rnd(float f) { return bf(rne(f)); }

/* A coefficient operand (logit) as f32: f32 or bf16 storage, element k at stride `st`. */
__device__ __forceinline__ float coef(const void* p, int bf16, long st, int k) {
    return bf16 ? bf(((const uint16_t*)p)[(long)k * st]) : ((const float*)p)[(long)k * st];
}

/* One workgroup a row, of B threads, B the power of two from 64 to 1024 covering the row's
 * eight-column chunks (n <= 8192): thread j owns chunk j. It writes the streams of its chunk (when
 * the junction writes), keeps the port values x = round(sum_k a_k s_k) in registers and sums their
 * squares in column order -- libref's lane j (wres_ss: 1024 lanes, lane j's chunks j, j + 1024,
 * ...; here at most one). The lanes then combine as that xor butterfly, across waves through LDS
 * and within a wave by shuffles; the offsets from 512 down to B are left out, since every lane
 * past B holds an exact +0 and adding it changes nothing (a + b is also commutative bit for bit,
 * so every lane ends holding lane 0's sum). The coefficients are libref's, its double exp
 * computed once a workgroup and shared through LDS. With that the op is bit-identical to libref:
 * the write's and read's arithmetic are wres_write's and wres_read's, and the scale is
 * 1 / sqrtf(ss / n + eps), each correctly rounded as on the host. */
constexpr int kWrnMaxThreads = 1024;
constexpr int kWrnMaxN = kWrnMaxThreads * 8;

__device__ __forceinline__ float sigm_exact(float x) {
    return 1.0f / (1.0f + (float)exp((double)-x));
}

struct WrnArgs {
    const uint16_t* u; const uint16_t* u2; const void* wl; const void* rl;
    uint16_t* s; const void* r[2]; const float* g[2]; uint16_t* y[2];
    long n, uld, u2ld, sld, yld[2], gst[2];
    int ns, write, wbf16, rbf16, pbf16[2];
    long wst, rst, pst[2];
    float mf, eps;
};

__device__ __forceinline__ void unpack8(uint4 q, float* v) {
    const uint32_t w[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
    for (int e = 0; e < 4; ++e) { v[2 * e] = bf((uint16_t)w[e]); v[2 * e + 1] = bf((uint16_t)(w[e] >> 16)); }
}
__device__ __forceinline__ uint4 pack8(const uint16_t* o) {
    return make_uint4((uint32_t)o[0] | ((uint32_t)o[1] << 16), (uint32_t)o[2] | ((uint32_t)o[3] << 16),
                      (uint32_t)o[4] | ((uint32_t)o[5] << 16), (uint32_t)o[6] | ((uint32_t)o[7] << 16));
}

/* The row `row` of the junction, by the calling workgroup (blockDim.x threads, the B of
 * wrn_geometry). Its LDS is static here; a caller that runs several rows a workgroup puts a barrier
 * between them. */
template <int V, int PORTS, int C>
__device__ __forceinline__ void wrn_row(const WrnArgs& A, long row) {
    __shared__ float cf[4][kWrnMaxStreams];   /* beta, gamma, a (port 0), a (port 1) */
    __shared__ float red[PORTS][kWrnMaxThreads];
    const int j = threadIdx.x, B = blockDim.x;
    if (j < 4 * kWrnMaxStreams) {
        const int which = j / kWrnMaxStreams, k = j % kWrnMaxStreams;
        float v = 0.0f;
        if (k < A.ns) {
            if (which == 0 && A.write) v = rnd(2.0f * sigm_exact(coef(A.wl, A.wbf16, A.wst, k)));
            else if (which == 1 && A.write) {
                const float fg = A.mf * sigm_exact(-coef(A.rl, A.rbf16, A.rst, k));
                v = rnd(1.0f - fg);
            } else if (which >= 2 && which - 2 < PORTS) {
                const int p = which - 2;
                v = rnd(sigm_exact(coef(A.r[p], A.pbf16[p], A.pst[p], k)));
            }
        }
        cf[which][k] = v;
    }
    __syncthreads();

    const long n = A.n;
    float x[PORTS][C][8];
    float part[PORTS][C];
    int cnt[C];
#pragma unroll
    for (int t = 0; t < C; ++t) {
        const long c0 = ((long)t * B + j) * 8;
        cnt[t] = c0 >= n ? 0 : n - c0 < 8 ? (int)(n - c0) : 8;   /* 1..7 only on the scalar form */
#pragma unroll
        for (int p = 0; p < PORTS; ++p) {
            part[p][t] = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) x[p][t][e] = 0.0f;
        }
    }
#pragma unroll
    for (int t = 0; t < C; ++t) {
        if (!cnt[t]) continue;
        const long c0 = ((long)t * B + j) * 8;
        uint16_t* srow = A.s + row * A.sld + c0;
        float uv[8];
        if (A.write) {
            const uint16_t* ur = A.u + row * A.uld + c0;
            const uint16_t* vr = A.u2 ? A.u2 + row * A.u2ld + c0 : nullptr;
            if constexpr (V == 8) {
                unpack8(*(const uint4*)ur, uv);
                if (vr) {
                    float w2[8];
                    unpack8(*(const uint4*)vr, w2);
#pragma unroll
                    for (int e = 0; e < 8; ++e) uv[e] = rnd(uv[e] + w2[e]);
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    uv[e] = e < cnt[t] ? bf(ur[e]) : 0.0f;
                    if (vr && e < cnt[t]) uv[e] = rnd(uv[e] + bf(vr[e]));
                }
            }
        }
        for (int k = 0; k < A.ns; ++k) {
            uint16_t* sk = srow + (long)k * n;
            float sv[8];
            if constexpr (V == 8) {
                unpack8(*(const uint4*)sk, sv);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) sv[e] = e < cnt[t] ? bf(sk[e]) : 0.0f;
            }
            if (A.write) {
                const float g = cf[1][k], b = cf[0][k];
                uint16_t o[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float kept = rnd(sv[e] * g);
                    const float add = uv[e] * b;
                    o[e] = rne(kept + add);
                    sv[e] = bf(o[e]);
                }
                if constexpr (V == 8) {
                    *(uint4*)sk = pack8(o);
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (e < cnt[t]) sk[e] = o[e];
                }
            }
#pragma unroll
            for (int p = 0; p < PORTS; ++p) {
                const float fk = cf[2 + p][k];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float pr = fk * sv[e];
                    x[p][t][e] = x[p][t][e] + pr;
                }
            }
        }
#pragma unroll
        for (int p = 0; p < PORTS; ++p)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (e >= cnt[t]) break;
                x[p][t][e] = rnd(x[p][t][e]);
                const float sq = x[p][t][e] * x[p][t][e];
                part[p][t] = part[p][t] + sq;
            }
    }

    /* The gains, loaded before the reduction so their latency hides behind its barriers. */
    float gv[PORTS][C][8];
#pragma unroll
    for (int p = 0; p < PORTS; ++p)
#pragma unroll
        for (int t = 0; t < C; ++t) {
            const long c0 = ((long)t * B + j) * 8;
            const float* g = A.g[p];
            const long gs = A.gst[p];
            if (V == 8 && gs == 1 && cnt[t]) {
                const float4 g0 = *(const float4*)(g + c0), g1 = *(const float4*)(g + c0 + 4);
                gv[p][t][0] = g0.x; gv[p][t][1] = g0.y; gv[p][t][2] = g0.z; gv[p][t][3] = g0.w;
                gv[p][t][4] = g1.x; gv[p][t][5] = g1.y; gv[p][t][6] = g1.z; gv[p][t][7] = g1.w;
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) gv[p][t][e] = e < cnt[t] ? g[(c0 + e) * gs] : 0.0f;
            }
        }

    /* The butterfly. Thread j holds lanes j + t B (t < C): the offsets C B / 2 down to B pair
     * lanes within the thread; then the offsets of a wave's width and up through LDS, the rest by
     * shuffles. */
    float pv[PORTS];
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        if constexpr (C == 1) pv[p] = part[p][0];
        else if constexpr (C == 2) pv[p] = part[p][0] + part[p][1];
        else pv[p] = (part[p][0] + part[p][2]) + (part[p][1] + part[p][3]);
        red[p][j] = pv[p];
    }
    __syncthreads();
    for (int off = B / 2; off >= warpSize; off /= 2) {
        float v[PORTS];
#pragma unroll
        for (int p = 0; p < PORTS; ++p) v[p] = red[p][j] + red[p][j ^ off];
        __syncthreads();
#pragma unroll
        for (int p = 0; p < PORTS; ++p) red[p][j] = v[p];
        __syncthreads();
    }
    /* Every lane of the wave takes part in the shuffles, live or not. */
    float ssum[PORTS];
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        float v = red[p][j];
        for (int off = warpSize / 2; off >= 1; off /= 2) {
            const float o = __shfl_xor(v, off);
            v = v + o;
        }
        ssum[p] = v;
    }
#pragma unroll
    for (int p = 0; p < PORTS; ++p) {
        const float sc = 1.0f / sqrtf(ssum[p] / (float)n + A.eps);
#pragma unroll
        for (int t = 0; t < C; ++t) {
            if (!cnt[t]) continue;
            const long c0 = ((long)t * B + j) * 8;
            uint16_t* yr = A.y[p] + row * A.yld[p] + c0;
            uint16_t o[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float xs = x[p][t][e] * sc;
                o[e] = rne(xs * gv[p][t][e]);
            }
            if constexpr (V == 8) {
                *(uint4*)yr = pack8(o);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (e < cnt[t]) yr[e] = o[e];
            }
        }
    }
}


/* The junction's operands, checked and packed: 0 u?, 1 u2?, 2 w?, 3 ret?, 4 s, 5 r, 6 g, 7 y,
 * 8 r2?, 9 g2?, 10 y2? (docs/OPS.md wres_write_read_rmsnorm). `rows` the rows to run, `v8` the
 * sixteen-byte form, `ports` one or two. A RAD_E_* on a broken operand. */
struct WrnLaunch {
    WrnArgs A{};
    long long rows = 0;
    bool v8 = false;
    int ports = 1;
};

inline int wrn_coef_operand(const RadTensor* t, int ns, int* is_bf16, long* st) {
    if (!t || !t->data) return RAD_E_INVAL;
    if (t->dtype != RAD_F32 && t->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (r4d_numel(t) < ns) return RAD_E_SHAPE;
    *is_bf16 = t->dtype == RAD_BF16;
    *st = t->rank >= 1 && t->stride[t->rank - 1] > 0 ? t->stride[t->rank - 1] : 1;
    return RAD_OK;
}

inline bool wrn_al16(const void* p) { return ((uintptr_t)p & 15u) == 0; }

inline int wrn_parse(const RadArgs* a, WrnLaunch* L) {
    if (!a || a->n_t < 8) return R4D_NO(RAD_E_INVAL);
    const RadTensor* u  = r4d_opt(a, 0);
    const RadTensor* u2 = r4d_opt(a, 1);
    const RadTensor* wl = r4d_opt(a, 2);
    const RadTensor* rl = r4d_opt(a, 3);
    const RadTensor* s  = r4d_opt(a, 4);
    const RadTensor* rp[2] = { r4d_opt(a, 5), a->n_t > 8 ? r4d_opt(a, 8) : nullptr };
    const RadTensor* gp[2] = { r4d_opt(a, 6), a->n_t > 9 ? r4d_opt(a, 9) : nullptr };
    const RadTensor* yp[2] = { r4d_opt(a, 7), a->n_t > 10 ? r4d_opt(a, 10) : nullptr };
    if (u && !u->data) u = nullptr;
    if (u2 && !u2->data) u2 = nullptr;
    if (wl && !wl->data) wl = nullptr;
    if (rl && !rl->data) rl = nullptr;
    for (int p = 1; p < 2; ++p) {
        if (rp[p] && !rp[p]->data) rp[p] = nullptr;
        if (gp[p] && !gp[p]->data) gp[p] = nullptr;
        if (yp[p] && !yp[p]->data) yp[p] = nullptr;
    }
    if (!s || !s->data || !rp[0] || !gp[0] || !gp[0]->data || !yp[0] || !yp[0]->data)
        return R4D_NO(RAD_E_INVAL);
    if ((u != nullptr) != (wl != nullptr) || (u != nullptr) != (rl != nullptr) || (u2 && !u))
        return R4D_NO(RAD_E_INVAL);
    if ((rp[1] != nullptr) != (gp[1] != nullptr) || (rp[1] != nullptr) != (yp[1] != nullptr))
        return R4D_NO(RAD_E_INVAL);
    const int ports = rp[1] ? 2 : 1;
    if (s->dtype != RAD_BF16 || (u && u->dtype != RAD_BF16) || (u2 && u2->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n <= 0 || n > kWrnMaxN || ns < 1 || ns > kWrnMaxStreams) return R4D_NO(RAD_E_SHAPE);
    const double eps = r4d_getf(a, "eps", -1.0);
    if (!(eps >= 0.0)) return R4D_NO(RAD_E_INVAL);
    const double mf = r4d_getf(a, "max_forget", -1.0);
    if (u && !(mf >= 0.0 && mf <= 1.0)) return R4D_NO(RAD_E_INVAL);

    WrnArgs& A = L->A;
    A.n = (long)n;
    A.ns = (int)ns;
    A.write = u != nullptr;
    A.mf = (float)mf;
    A.eps = (float)eps;
    long long rows = 0, srows = 0;
    const long long sld = r4d_rows_pitch(s, ns * n, &srows);
    if (sld < 0) return R4D_NO(RAD_E_STRIDE);
    bool v8 = n % 8 == 0 && sld % 8 == 0 && wrn_al16(s->data);
    for (int p = 0; p < ports; ++p) {
        if (yp[p]->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
        if (gp[p]->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
        if (r4d_numel(gp[p]) < n) return R4D_NO(RAD_E_SHAPE);
        long long yr = 0;
        const long long yld = r4d_rows_pitch(yp[p], n, &yr);
        if (yld < 0) return R4D_NO(RAD_E_STRIDE);
        if (p == 0) rows = yr;
        else if (yr < rows) return R4D_NO(RAD_E_SHAPE);
        int rc = wrn_coef_operand(rp[p], (int)ns, &A.pbf16[p], &A.pst[p]);
        if (rc != RAD_OK) return R4D_NO(rc);
        A.r[p] = rp[p]->data;
        A.g[p] = (const float*)gp[p]->data;
        A.gst[p] = gp[p]->rank >= 1 && gp[p]->stride[gp[p]->rank - 1] > 0
                       ? gp[p]->stride[gp[p]->rank - 1] : 1;
        A.y[p] = (uint16_t*)yp[p]->data;
        A.yld[p] = (long)yld;
        v8 = v8 && yld % 8 == 0 && wrn_al16(yp[p]->data) && (A.gst[p] != 1 || wrn_al16(gp[p]->data));
    }
    if (rows <= 0 || srows < rows) return R4D_NO(RAD_E_SHAPE);
    if (u) {
        int rc = wrn_coef_operand(wl, (int)ns, &A.wbf16, &A.wst);
        if (rc == RAD_OK) rc = wrn_coef_operand(rl, (int)ns, &A.rbf16, &A.rst);
        if (rc != RAD_OK) return R4D_NO(rc);
        long long urows = 0, u2rows = 0;
        const long long uld = r4d_rows_pitch(u, n, &urows);
        const long long u2ld = u2 ? r4d_rows_pitch(u2, n, &u2rows) : 0;
        if (uld < 0 || u2ld < 0) return R4D_NO(RAD_E_STRIDE);
        if (urows < rows || (u2 && u2rows < rows)) return R4D_NO(RAD_E_SHAPE);
        A.u = (const uint16_t*)u->data;
        A.u2 = u2 ? (const uint16_t*)u2->data : nullptr;
        A.wl = wl->data;
        A.rl = rl->data;
        A.uld = (long)uld;
        A.u2ld = (long)u2ld;
        v8 = v8 && uld % 8 == 0 && u2ld % 8 == 0 && wrn_al16(u->data) && (!u2 || wrn_al16(u2->data));
    }
    A.s = (uint16_t*)s->data;
    A.sld = (long)sld;
    if (rows > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    L->rows = rows;
    L->v8 = v8;
    L->ports = ports;
    return RAD_OK;
}

/* The workgroup a row runs on: C chunks a thread (two at prefill heights, where it keeps twice
 * the loads in flight and wastes fewer threads on a row that is not a power of two of chunks), B
 * the power of two from 64 covering the chunks. A whole wave at least: the shuffles read every
 * lane of it. */
inline void wrn_geometry(long long n, long long rows, int* C, unsigned* B) {
    const long long chunks = (n + 7) / 8;
    *C = rows >= 64 && chunks > 64 ? 2 : 1;
    unsigned b = 64;
    while ((long long)b * *C < chunks) b *= 2;
    *B = b;
}

}  /* namespace r4d_wrn */
