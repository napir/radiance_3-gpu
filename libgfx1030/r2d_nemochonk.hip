/* r2d_nemochonk.hip -- gfx1030 (RDNA2, wave32) kernels for Mistral 5 / NemoChonk ops:
 *   - wide_res_init:         broadcast [M, n] -> [M, streams * n] FP32 wide residual
 *   - wide_res_read_rmsnorm: sigmoid-weighted sum of streams + RMSNorm
 *   - wide_res_write:        in-place wide residual update with retention discount and write scale
 *   - clamped_relu2:         y = (max(0, C * tanh(x / C)))^2
 *   - gdp_conv_step:         causal depthwise conv1d (width=2..16, no bias) + SiLU + rolling state
 *   - gdp_recurrence:        register-resident wave32 N_H-step Householder GDP recurrence
 *   - gdp_rmsnorm_gated:     Mamba2-order gated RMSNorm: RMSNorm(o * SiLU(z), eps) * w
 *   - quant_fp8_pow2:        per-row E4M3 quantization with upward power-of-two scale (no WHT)
 *   - dsa_index_store:       scatter FP8 indexer keys + F32 scales into paged U8 cache
 *   - dsa_token_score:       wave32 software-E4M3 Lightning Indexer ReLU dot-product scoring
 *   - dsa_token_select:      wave32 deterministic 4-pass radix top-k union local window -> slots
 *   - sparse_mqa_attn:       wave32 online-softmax NoPE Sparse MQA (H_kv=1, BF16 or FP8 KV cache)
 */
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_emit.h"
#include "r2d_fp8_wmma.h"
#include "r2d_plugin.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

/* -------------------------------------------------------------------------- device helpers */

__device__ __forceinline__ float nc_ld(const void* p, long idx, bool is_bf16) {
    return is_bf16 ? bf16_to_f32(((const uint16_t*)p)[idx]) : ((const float*)p)[idx];
}

__device__ __forceinline__ void nc_st(void* p, long idx, float v, bool is_bf16) {
    if (is_bf16) ((uint16_t*)p)[idx] = f32_to_bf16(v);
    else         ((float*)p)[idx] = v;
}

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float nc_silu(float x) {
    return x * nc_sigmoid(x);
}

__device__ __forceinline__ float nc_wave_max(float v) {
    v = fmaxf(v, r2d_xor_lane<16>(v));
    v = fmaxf(v, r2d_xor_lane<8>(v));
    v = fmaxf(v, r2d_xor_lane<4>(v));
    v = fmaxf(v, r2d_xor_lane<2>(v));
    v = fmaxf(v, r2d_xor_lane<1>(v));
    return v;
}

__device__ __forceinline__ uint32_t nc_wave_prefix_u32(uint32_t v, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t u = __shfl_up(v, d, 32);
        if (lane >= d) v += u;
    }
    return v;
}

__device__ __forceinline__ uint32_t nc_wave_suffix_u32(uint32_t v, int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t u = __shfl_down(v, d, 32);
        if (lane + d < 32) v += u;
    }
    return v;
}

__device__ __forceinline__ uint32_t nc_bytes4(const uint8_t* p) {
    if (!((uintptr_t)p & 3u)) return *(const uint32_t*)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline bool is_bf16_or_f32(uint32_t dt) {
    return dt == (uint32_t)RAD_BF16 || dt == (uint32_t)RAD_F32;
}

/* ========================================================================== wide_res_init */

__global__ __launch_bounds__(256) void wide_res_init_kernel(
    const void* __restrict__ x, void* __restrict__ r,
    int M, int n, int S, long xr, long xc, long rr, long rc,
    int x_bf16, int r_bf16) {
    const long idx = (long)blockIdx.x * 256 + (long)threadIdx.x;
    const long total = (long)M * n;
    if (idx >= total) return;
    const int m = (int)(idx / n);
    const int d = (int)(idx % n);
    const float v = nc_ld(x, (long)m * xr + (long)d * xc, x_bf16 != 0);
    for (int s = 0; s < S; ++s)
        nc_st(r, (long)m * rr + (long)(s * n + d) * rc, v, r_bf16 != 0);
}

/* ========================================================================== wide_res_read_rmsnorm */

__global__ __launch_bounds__(256) void wide_res_read_rmsnorm_kernel(
    const void* __restrict__ r, const float* __restrict__ rl,
    const void* __restrict__ nw, void* __restrict__ y,
    int n, int S, float eps, long rr, long rc, long rls, long nws, long yr, long yc,
    int r_bf16, int nw_bf16, int y_bf16) {
    __shared__ float sf[8];
    __shared__ float wsum[8];
    const int m    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;

    if (tid < S) sf[tid] = nc_sigmoid(rl[(long)tid * rls]);
    __syncthreads();

    float ss = 0.0f;
    if (n <= 6144) {
        /* Cache the weighted sum in registers (<= 24 floats/thread) so r[m, S*n] is read ONCE. */
        float vals[24];
        int k = 0;
        for (int d = tid; d < n; d += 256, ++k) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s)
                acc += sf[s] * nc_ld(r, (long)m * rr + (long)(s * n + d) * rc, r_bf16 != 0);
            vals[k] = acc;
            ss += acc * acc;
        }
        ss = r2d_wave_sum(ss);
        if (lane == 0) wsum[wave] = ss;
        __syncthreads();
        if (wave == 0) {
            float total_ss = lane < 8 ? wsum[lane] : 0.0f;
            total_ss = r2d_wave_sum(total_ss);
            if (lane == 0) wsum[0] = rsqrtf(total_ss / (float)n + eps);
        }
        __syncthreads();
        const float inv = wsum[0];
        k = 0;
        for (int d = tid; d < n; d += 256, ++k) {
            const float wv = nc_ld(nw, (long)d * nws, nw_bf16 != 0);
            nc_st(y, (long)m * yr + (long)d * yc, vals[k] * inv * wv, y_bf16 != 0);
        }
    } else {
        for (int d = tid; d < n; d += 256) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s)
                acc += sf[s] * nc_ld(r, (long)m * rr + (long)(s * n + d) * rc, r_bf16 != 0);
            ss += acc * acc;
        }
        ss = r2d_wave_sum(ss);
        if (lane == 0) wsum[wave] = ss;
        __syncthreads();
        if (wave == 0) {
            float total_ss = lane < 8 ? wsum[lane] : 0.0f;
            total_ss = r2d_wave_sum(total_ss);
            if (lane == 0) wsum[0] = rsqrtf(total_ss / (float)n + eps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (int d = tid; d < n; d += 256) {
            float acc = 0.0f;
            for (int s = 0; s < S; ++s)
                acc += sf[s] * nc_ld(r, (long)m * rr + (long)(s * n + d) * rc, r_bf16 != 0);
            const float wv = nc_ld(nw, (long)d * nws, nw_bf16 != 0);
            nc_st(y, (long)m * yr + (long)d * yc, acc * inv * wv, y_bf16 != 0);
        }
    }
}

/* ========================================================================== wide_res_write */

__global__ __launch_bounds__(256) void wide_res_write_kernel(
    void* __restrict__ r, const void* __restrict__ u,
    const float* __restrict__ wl, const float* __restrict__ ret,
    int M, int n, int S, float max_forget,
    long rr, long rc, long ur, long uc, long wls, long rets,
    int r_bf16, int u_bf16) {
    __shared__ float sw[8];
    __shared__ float srho[8];
    const int tid = (int)threadIdx.x;
    if (tid < S) {
        sw[tid]   = 2.0f * nc_sigmoid(wl[(long)tid * wls]);
        srho[tid] = 1.0f - max_forget * nc_sigmoid(-ret[(long)tid * rets]);
    }
    __syncthreads();

    const long idx = (long)blockIdx.x * 256 + (long)tid;
    const long total = (long)M * n;
    if (idx >= total) return;
    const int m = (int)(idx / n);
    const int d = (int)(idx % n);

    const float uv = nc_ld(u, (long)m * ur + (long)d * uc, u_bf16 != 0);
    for (int s = 0; s < S; ++s) {
        const long ri  = (long)m * rr + (long)(s * n + d) * rc;
        const float rv = nc_ld(r, ri, r_bf16 != 0);
        nc_st(r, ri, srho[s] * rv + sw[s] * uv, r_bf16 != 0);
    }
}

/* ========================================================================== clamped_relu2 */

__global__ __launch_bounds__(256) void clamped_relu2_kernel(
    const void* __restrict__ x, void* __restrict__ y,
    int M, int n, float C, float invC, long xr, long xc, long yr, long yc,
    int x_bf16, int y_bf16) {
    const long idx = (long)blockIdx.x * 256 + (long)threadIdx.x;
    const long total = (long)M * n;
    if (idx >= total) return;
    const int m = (int)(idx / n);
    const int c = (int)(idx % n);
    const float v = nc_ld(x, (long)m * xr + (long)c * xc, x_bf16 != 0);
    const float cl = C * tanhf(v * invC);
    const float pos = cl > 0.0f ? cl : 0.0f;
    nc_st(y, (long)m * yr + (long)c * yc, pos * pos, y_bf16 != 0);
}

/* ========================================================================== gdp_conv_step */

__global__ __launch_bounds__(256) void gdp_conv_step_kernel(
    const void* __restrict__ x, const void* __restrict__ w, void* __restrict__ state,
    const int32_t* __restrict__ cu, const int32_t* __restrict__ slots,
    const int32_t* __restrict__ pos, void* __restrict__ y,
    int C, int width, int n_slots,
    long xr, long xc, long wr, long wc, long s0, long s1, long s2,
    long cu_s, long sl_s, long pos_s, long yr, long yc,
    int x_bf16, int w_bf16, int st_bf16, int y_bf16) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int s = (int)blockIdx.y;
    if (c >= C) return;

    const int t0 = cu[(long)s * cu_s];
    const int t1 = cu[(long)(s + 1) * cu_s];
    if (t1 <= t0) return;
    const int slot = slots[(long)s * sl_s];
    if (slot < 0 || slot >= n_slots) return;

    const int hist_len = width - 1;
    float wt[16];
    float hist[16];
    for (int k = 0; k < width; ++k)
        wt[k] = nc_ld(w, (long)c * wr + (long)k * wc, w_bf16 != 0);
    for (int k = 0; k < hist_len; ++k)
        hist[k] = nc_ld(state, (long)slot * s0 + (long)c * s1 + (long)k * s2, st_bf16 != 0);

    for (int t = t0; t < t1; ++t) {
        if (pos[(long)t * pos_s] == 0) {
            for (int k = 0; k < hist_len; ++k) hist[k] = 0.0f;
        }
        const float cur = nc_ld(x, (long)t * xr + (long)c * xc, x_bf16 != 0);
        float acc = 0.0f;
        for (int k = 0; k < hist_len; ++k) acc += hist[k] * wt[k];
        acc += cur * wt[width - 1];
        nc_st(y, (long)t * yr + (long)c * yc, nc_silu(acc), y_bf16 != 0);
        for (int k = 0; k + 1 < hist_len; ++k) hist[k] = hist[k + 1];
        hist[hist_len - 1] = cur;
    }
    for (int k = 0; k < hist_len; ++k)
        nc_st(state, (long)slot * s0 + (long)c * s1 + (long)k * s2, hist[k], st_bf16 != 0);
}

/* ========================================================================== gdp_recurrence */

struct GdpRecMeta {
    long qr, qc, kr, kc, vr, vc, ar, ac, br, bc, al_s, dt_s;
    long st0, st1, st2, st3, cu_s, sl_s, sl_c, acc_s, pos_s, or_, oc;
    int  H, dk, dv, nh, n_slots, has_lb, pitch, verify, anchor, fstr, fstep, tmax;
    float lb, q_scale;
    int  q_bf16, k_bf16, v_bf16, a_bf16, b_bf16, o_bf16;
};

__device__ __forceinline__ long gdp_factor_off(int scratch_slot, int h, int idx, const GdpRecMeta& m) {
    return (long)scratch_slot * m.st0 + (long)h * m.st1 +
           (long)(idx / m.dk) * m.st2 + (long)(idx % m.dk) * m.st3;
}

/* Phase-1 anchor replay for split GDP recurrence: replays the previous verify step's accepted
 * prefix from scratch_slot onto the committed anchor slot (column 0) and publishes it.
 * Launched ahead of the split verify kernel so an implicit stream barrier separates reads of the
 * old scratch factors from writes of the new window's factors across all z-blocks. */
template <int MAX_KC>
__global__ __launch_bounds__(128) void gdp_anchor_replay_split_kernel(
    float* __restrict__ state, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ accepted, GdpRecMeta m) {
    const int lane = (int)threadIdx.x;
    const int wave = (int)threadIdx.y;
    const int h    = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;
    const int vi   = (int)blockIdx.z * 4 + wave;
    if (vi >= m.dv) return;

    const int t0 = cu[(long)s * m.cu_s];
    const int t1 = cu[(long)(s + 1) * m.cu_s];
    if (t1 <= t0) return;
    const int a_slot = slots[(long)s * m.sl_s];
    const int b_slot = slots[(long)s * m.sl_s + (long)(m.pitch / 2) * m.sl_c];
    if (a_slot < 0 || a_slot >= m.n_slots || b_slot < 0 || b_slot >= m.n_slots || b_slot == a_slot)
        return;

    const int cnt = (int)state[gdp_factor_off(b_slot, h, 0, m)];
    if (cnt <= 0) return;
    int na = accepted ? accepted[(long)s * m.acc_s] : 1;
    if (na < 1) na = 1;
    if (na > cnt) na = cnt;
    if (na > m.tmax) na = m.tmax;

    const long st_base = (long)a_slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2;
    float S[MAX_KC];
#pragma unroll
    for (int c = 0; c < MAX_KC; ++c) {
        const int ki = lane + 32 * c;
        S[c] = (ki < m.dk) ? state[st_base + (long)ki * m.st3] : 0.0f;
    }

    for (int r = 0; r < na; ++r) {
        const int f = 1 + r * m.fstr;
        const float dec = state[gdp_factor_off(b_slot, h, f, m)];
        if (dec < 0.0f) {
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] = 0.0f;
        } else {
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] *= dec;
        }
        for (int j = 0; j < m.nh; ++j) {
            const int fj = f + 1 + j * m.fstep;
            float kr[MAX_KC];
            float sk = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                kr[c] = (ki < m.dk) ? state[gdp_factor_off(b_slot, h, fj + ki, m)] : 0.0f;
                sk += S[c] * kr[c];
            }
            sk = r2d_wave_sum(sk);
            const float vv   = state[gdp_factor_off(b_slot, h, fj + m.dk + vi, m)];
            const float beta = state[gdp_factor_off(b_slot, h, fj + m.dk + m.dv, m)];
            const float delta = beta * (vv - sk);
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] = fmaf(delta, kr[c], S[c]);
        }
    }

#pragma unroll
    for (int c = 0; c < MAX_KC; ++c) {
        const int ki = lane + 32 * c;
        if (ki < m.dk) state[st_base + (long)ki * m.st3] = S[c];
    }
}

/* Register-resident wave32 GDP recurrence split across dv (4 waves = 4 rows of S per block):
 * Used when H * n_seqs is small (decode or single-seq prefill on TP4), creating 16 blocks/head
 * to saturate all 72 CUs with only 4 floats/lane of S (~28 VGPRs). */
template <int MAX_KC>
__global__ __launch_bounds__(128) void gdp_recurrence_split_kernel(
    const void* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
    const void* __restrict__ adec, const void* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ accepted, void* __restrict__ o, GdpRecMeta m) {
    const int lane = (int)threadIdx.x;
    const int wave = (int)threadIdx.y;
    const int h    = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;
    const int vi   = (int)blockIdx.z * 4 + wave;
    if (vi >= m.dv) return;

    const int t0 = cu[(long)s * m.cu_s];
    const int t1 = cu[(long)(s + 1) * m.cu_s];
    if (t1 <= t0) return;
    int na = (!m.anchor && m.verify && accepted) ? accepted[(long)s * m.acc_s] : 1;
    if (na < 1) na = 1;
    if (na > m.pitch) na = m.pitch;
    const int slot = slots[(long)s * m.sl_s + ((!m.anchor && m.verify) ? (long)(na - 1) * m.sl_c : 0L)];
    const int b_slot = m.anchor ? slots[(long)s * m.sl_s + (long)(m.pitch / 2) * m.sl_c] : -1;
    if (slot < 0 || slot >= m.n_slots) return;
    if (m.anchor && (b_slot < 0 || b_slot >= m.n_slots || b_slot == slot)) return;
    const bool is_head_leader = (blockIdx.z == 0 && wave == 0);

    const float a_exp = expf(A_log[(long)h * m.al_s]);
    const float dt_b  = dt_bias[(long)h * m.dt_s];
    constexpr float kL2Eps = 1e-6f;

    const long st_base = (long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2;
    float S[MAX_KC];
#pragma unroll
    for (int c = 0; c < MAX_KC; ++c) {
        const int ki = lane + 32 * c;
        S[c] = (ki < m.dk) ? state[st_base + (long)ki * m.st3] : 0.0f;
    }

    for (int t = t0; t < t1; ++t) {
        const int p = pos[(long)t * m.pos_s];
        if (p == 0) {
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] = 0.0f;
        }

        const float av = nc_ld(adec, (long)t * m.ar + (long)h * m.ac, m.a_bf16 != 0);
        const float x_sp = av + dt_b;
        float g = -a_exp * (x_sp > 20.0f ? x_sp : log1pf(expf(x_sp)));
        if (m.has_lb && g < m.lb) g = m.lb;
        const float decay = expf(g);
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) S[c] *= decay;

        const int step_i = t - t0;
        const bool rec_store = (m.anchor && m.verify && step_i < m.tmax);
        const int rec_base = rec_store ? (1 + step_i * m.fstr) : 0;
        if (rec_store && is_head_leader && lane == 0)
            state[gdp_factor_off(b_slot, h, rec_base, m)] = (p == 0) ? -1.0f : decay;

        for (int j = 0; j < m.nh; ++j) {
            float kr[MAX_KC];
            float kn2 = 0.0f;
            const long kb = (long)t * m.kr + (long)((h * m.nh + j) * m.dk) * m.kc;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                const float kv = (ki < m.dk) ? nc_ld(k, kb + (long)ki * m.kc, m.k_bf16 != 0) : 0.0f;
                kr[c] = kv;
                kn2 += kv * kv;
            }
            kn2 = r2d_wave_sum(kn2);
            const float kinv = rsqrtf(kn2 + kL2Eps);
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) kr[c] *= kinv;

            const float bv = nc_ld(b, (long)t * m.br + (long)(h * m.nh + j) * m.bc, m.b_bf16 != 0);
            const float beta = nc_sigmoid(bv);
            const long vb = (long)t * m.vr + (long)((h * m.nh + j) * m.dv) * m.vc;

            float sk = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) sk += S[c] * kr[c];
            sk = r2d_wave_sum(sk);
            const float vv = nc_ld(v, vb + (long)vi * m.vc, m.v_bf16 != 0);
            if (rec_store) {
                const int fj = rec_base + 1 + j * m.fstep;
                if (is_head_leader) {
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) {
                        const int ki = lane + 32 * c;
                        if (ki < m.dk) state[gdp_factor_off(b_slot, h, fj + ki, m)] = kr[c];
                    }
                    if (lane == 0) state[gdp_factor_off(b_slot, h, fj + m.dk + m.dv, m)] = beta;
                }
                if (lane == 0) state[gdp_factor_off(b_slot, h, fj + m.dk + vi, m)] = vv;
            }
            const float delta = beta * (vv - sk);
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[c] = fmaf(delta, kr[c], S[c]);
        }

        float qr[MAX_KC];
        float qn2 = 0.0f;
        const long qb = (long)t * m.qr + (long)(h * m.dk) * m.qc;
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) {
            const int ki = lane + 32 * c;
            const float qv = (ki < m.dk) ? nc_ld(q, qb + (long)ki * m.qc, m.q_bf16 != 0) : 0.0f;
            qr[c] = qv;
            qn2 += qv * qv;
        }
        qn2 = r2d_wave_sum(qn2);
        const float qinv = m.q_scale * rsqrtf(qn2 + kL2Eps);

        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) acc = fmaf(S[c], qr[c] * qinv, acc);
        acc = r2d_wave_sum(acc);
        if (lane == 0) {
            const long ob = (long)t * m.or_ + (long)(h * m.dv) * m.oc;
            nc_st(o, ob + (long)vi * m.oc, acc, m.o_bf16 != 0);
        }
        if (!m.anchor && m.verify) {
            if (step_i < m.pitch) {
                const int w_slot = slots[(long)s * m.sl_s + (long)step_i * m.sl_c];
                if (w_slot >= 0 && w_slot < m.n_slots) {
                    const long wb = (long)w_slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2;
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) {
                        const int ki = lane + 32 * c;
                        if (ki < m.dk) state[wb + (long)ki * m.st3] = S[c];
                    }
                }
            }
        }
    }

    if (!m.verify) {
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) {
            const int ki = lane + 32 * c;
            if (ki < m.dk) state[st_base + (long)ki * m.st3] = S[c];
        }
        if (m.anchor && is_head_leader && lane == 0)
            state[gdp_factor_off(b_slot, h, 0, m)] = 0.0f;
    } else if (m.anchor && is_head_leader && lane == 0) {
        const int n_rec = (t1 - t0) < m.tmax ? (t1 - t0) : m.tmax;
        state[gdp_factor_off(b_slot, h, 0, m)] = (float)n_rec;
    }
}

/* Vectorized BF16 dk==128 split GDP recurrence: 128-bit float4 state loads/stores and
 * 64-bit uint2 (4x BF16) contiguous q/k loads per lane (d = lane*4 + 0..3) with zero
 * inner-loop dtype branches. Used on all Nano-95B and Flash-422B single-seq prefills and decode. */
__global__ __launch_bounds__(128) void gdp_recurrence_split_bf16_dk128_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ adec, const uint16_t* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ accepted, uint16_t* __restrict__ o, GdpRecMeta m) {
    const int lane = (int)threadIdx.x;
    const int wave = (int)threadIdx.y;
    const int h    = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;
    const int vi   = (int)blockIdx.z * 4 + wave;
    if (vi >= m.dv) return;

    const int t0 = cu[(long)s * m.cu_s];
    const int t1 = cu[(long)(s + 1) * m.cu_s];
    if (t1 <= t0) return;
    int na = (!m.anchor && m.verify && accepted) ? accepted[(long)s * m.acc_s] : 1;
    if (na < 1) na = 1;
    if (na > m.pitch) na = m.pitch;
    const int slot = slots[(long)s * m.sl_s + ((!m.anchor && m.verify) ? (long)(na - 1) * m.sl_c : 0L)];
    const int b_slot = m.anchor ? slots[(long)s * m.sl_s + (long)(m.pitch / 2) * m.sl_c] : -1;
    if (slot < 0 || slot >= m.n_slots) return;
    if (m.anchor && (b_slot < 0 || b_slot >= m.n_slots || b_slot == slot)) return;
    const bool is_head_leader = (blockIdx.z == 0 && wave == 0);

    const float a_exp = expf(A_log[(long)h * m.al_s]);
    const float dt_b  = dt_bias[(long)h * m.dt_s];
    constexpr float kL2Eps = 1e-6f;
    const int ki0 = lane * 4;

    const long st_base = (long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + ki0;
    float4 sv;
    __builtin_memcpy(&sv, state + st_base, 16);
    float S0 = sv.x, S1 = sv.y, S2 = sv.z, S3 = sv.w;

    for (int t = t0; t < t1; ++t) {
        const int p = pos[(long)t * m.pos_s];
        if (p == 0) {
            S0 = 0.0f; S1 = 0.0f; S2 = 0.0f; S3 = 0.0f;
        }

        const float av = bf16_to_f32(adec[(long)t * m.ar + h]);
        const float x_sp = av + dt_b;
        float g = -a_exp * (x_sp > 20.0f ? x_sp : log1pf(expf(x_sp)));
        if (m.has_lb && g < m.lb) g = m.lb;
        const float decay = expf(g);
        S0 *= decay; S1 *= decay; S2 *= decay; S3 *= decay;

        const int step_i = t - t0;
        const bool rec_store = (m.anchor && m.verify && step_i < m.tmax);
        const int rec_base = rec_store ? (1 + step_i * m.fstr) : 0;
        if (rec_store && is_head_leader && lane == 0)
            state[gdp_factor_off(b_slot, h, rec_base, m)] = (p == 0) ? -1.0f : decay;

        for (int j = 0; j < m.nh; ++j) {
            const long kb = (long)t * m.kr + (long)(h * m.nh + j) * 128L + ki0;
            uint2 kw;
            __builtin_memcpy(&kw, k + kb, 8);
            float k0 = bf16_to_f32((uint16_t)(kw.x & 0xFFFFu));
            float k1 = bf16_to_f32((uint16_t)(kw.x >> 16));
            float k2 = bf16_to_f32((uint16_t)(kw.y & 0xFFFFu));
            float k3 = bf16_to_f32((uint16_t)(kw.y >> 16));
            float kn2 = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
            kn2 = r2d_wave_sum(kn2);
            const float kinv = rsqrtf(kn2 + kL2Eps);
            k0 *= kinv; k1 *= kinv; k2 *= kinv; k3 *= kinv;

            const float beta = nc_sigmoid(bf16_to_f32(b[(long)t * m.br + (h * m.nh + j)]));
            const float vv   = bf16_to_f32(v[(long)t * m.vr + (long)(h * m.nh + j) * m.dv + vi]);
            if (rec_store) {
                const int fj = rec_base + 1 + j * m.fstep;
                if (is_head_leader) {
                    state[gdp_factor_off(b_slot, h, fj + ki0 + 0, m)] = k0;
                    state[gdp_factor_off(b_slot, h, fj + ki0 + 1, m)] = k1;
                    state[gdp_factor_off(b_slot, h, fj + ki0 + 2, m)] = k2;
                    state[gdp_factor_off(b_slot, h, fj + ki0 + 3, m)] = k3;
                    if (lane == 0) state[gdp_factor_off(b_slot, h, fj + 128 + m.dv, m)] = beta;
                }
                if (lane == 0) state[gdp_factor_off(b_slot, h, fj + 128 + vi, m)] = vv;
            }
            float sk = fmaf(S0, k0, fmaf(S1, k1, fmaf(S2, k2, S3 * k3)));
            sk = r2d_wave_sum(sk);
            const float delta = beta * (vv - sk);
            S0 = fmaf(delta, k0, S0);
            S1 = fmaf(delta, k1, S1);
            S2 = fmaf(delta, k2, S2);
            S3 = fmaf(delta, k3, S3);
        }

        const long qb = (long)t * m.qr + (long)h * 128L + ki0;
        uint2 qw;
        __builtin_memcpy(&qw, q + qb, 8);
        const float q0 = bf16_to_f32((uint16_t)(qw.x & 0xFFFFu));
        const float q1 = bf16_to_f32((uint16_t)(qw.x >> 16));
        const float q2 = bf16_to_f32((uint16_t)(qw.y & 0xFFFFu));
        const float q3 = bf16_to_f32((uint16_t)(qw.y >> 16));
        float qn2 = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
        qn2 = r2d_wave_sum(qn2);
        const float qinv = m.q_scale * rsqrtf(qn2 + kL2Eps);

        float acc = fmaf(S0, q0 * qinv, fmaf(S1, q1 * qinv, fmaf(S2, q2 * qinv, S3 * (q3 * qinv))));
        acc = r2d_wave_sum(acc);
        if (lane == 0) o[(long)t * m.or_ + (long)h * m.dv + vi] = f32_to_bf16(acc);

        if (!m.anchor && m.verify) {
            if (step_i < m.pitch) {
                const int w_slot = slots[(long)s * m.sl_s + (long)step_i * m.sl_c];
                if (w_slot >= 0 && w_slot < m.n_slots) {
                    const long wb = (long)w_slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + ki0;
                    const float4 out_v = make_float4(S0, S1, S2, S3);
                    __builtin_memcpy(state + wb, &out_v, 16);
                }
            }
        }
    }

    if (!m.verify) {
        const float4 out_v = make_float4(S0, S1, S2, S3);
        __builtin_memcpy(state + st_base, &out_v, 16);
        if (m.anchor && is_head_leader && lane == 0)
            state[gdp_factor_off(b_slot, h, 0, m)] = 0.0f;
    } else if (m.anchor && is_head_leader && lane == 0) {
        const int n_rec = (t1 - t0) < m.tmax ? (t1 - t0) : m.tmax;
        state[gdp_factor_off(b_slot, h, 0, m)] = (float)n_rec;
    }
}

/* Full-head wave32 GDP recurrence (8 waves = full dv per block):
 * Used for large multi-sequence prefill where H * n_seqs already saturates the CUs, reading
 * k/q once per head instead of 16x. */
template <int MAX_VR, int MAX_KC>
__global__ __launch_bounds__(256) void gdp_recurrence_full_kernel(
    const void* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
    const void* __restrict__ adec, const void* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ state, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ accepted, void* __restrict__ o, GdpRecMeta m) {
    const int lane = (int)threadIdx.x;
    const int wave = (int)threadIdx.y;
    const int h    = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;

    const int t0 = cu[(long)s * m.cu_s];
    const int t1 = cu[(long)(s + 1) * m.cu_s];
    if (t1 <= t0) return;
    int na = (m.verify && accepted) ? accepted[(long)s * m.acc_s] : 1;
    if (na < 1) na = 1;
    if (!m.anchor && na > m.pitch) na = m.pitch;
    const int slot = slots[(long)s * m.sl_s + ((!m.anchor && m.verify) ? (long)(na - 1) * m.sl_c : 0L)];
    const int b_slot = m.anchor ? slots[(long)s * m.sl_s + (long)(m.pitch / 2) * m.sl_c] : -1;
    if (slot < 0 || slot >= m.n_slots) return;
    if (m.anchor && (b_slot < 0 || b_slot >= m.n_slots || b_slot == slot)) return;

    const float a_exp = expf(A_log[(long)h * m.al_s]);
    const float dt_b  = dt_bias[(long)h * m.dt_s];
    constexpr float kL2Eps = 1e-6f;

    float S[MAX_VR][MAX_KC];
#pragma unroll
    for (int r = 0; r < MAX_VR; ++r) {
        const int vi = wave + 8 * r;
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) {
            const int ki = lane + 32 * c;
            S[r][c] = (vi < m.dv && ki < m.dk)
                ? state[(long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + (long)ki * m.st3]
                : 0.0f;
        }
    }

    if (m.anchor && m.verify) {
        const int cnt = (int)state[gdp_factor_off(b_slot, h, 0, m)];
        int n_rep = (cnt > 0) ? (na < cnt ? na : cnt) : 0;
        if (n_rep > m.tmax) n_rep = m.tmax;
        for (int rep = 0; rep < n_rep; ++rep) {
            const int f = 1 + rep * m.fstr;
            const float dec = state[gdp_factor_off(b_slot, h, f, m)];
            if (dec < 0.0f) {
#pragma unroll
                for (int r = 0; r < MAX_VR; ++r)
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) S[r][c] = 0.0f;
            } else {
#pragma unroll
                for (int r = 0; r < MAX_VR; ++r)
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) S[r][c] *= dec;
            }
            for (int j = 0; j < m.nh; ++j) {
                const int fj = f + 1 + j * m.fstep;
                float kr[MAX_KC];
#pragma unroll
                for (int c = 0; c < MAX_KC; ++c) {
                    const int ki = lane + 32 * c;
                    kr[c] = (ki < m.dk) ? state[gdp_factor_off(b_slot, h, fj + ki, m)] : 0.0f;
                }
                const float beta = state[gdp_factor_off(b_slot, h, fj + m.dk + m.dv, m)];
#pragma unroll
                for (int r = 0; r < MAX_VR; ++r) {
                    const int vi = wave + 8 * r;
                    if (vi < m.dv) {
                        float sk = 0.0f;
#pragma unroll
                        for (int c = 0; c < MAX_KC; ++c) sk += S[r][c] * kr[c];
                        sk = r2d_wave_sum(sk);
                        const float vv = state[gdp_factor_off(b_slot, h, fj + m.dk + vi, m)];
                        const float delta = beta * (vv - sk);
#pragma unroll
                        for (int c = 0; c < MAX_KC; ++c) S[r][c] = fmaf(delta, kr[c], S[r][c]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MAX_VR; ++r) {
            const int vi = wave + 8 * r;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                if (vi < m.dv && ki < m.dk)
                    state[(long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + (long)ki * m.st3] =
                        S[r][c];
            }
        }
        __syncthreads();
    }

    for (int t = t0; t < t1; ++t) {
        const int p = pos[(long)t * m.pos_s];
        if (p == 0) {
#pragma unroll
            for (int r = 0; r < MAX_VR; ++r)
#pragma unroll
                for (int c = 0; c < MAX_KC; ++c) S[r][c] = 0.0f;
        }

        const float av = nc_ld(adec, (long)t * m.ar + (long)h * m.ac, m.a_bf16 != 0);
        const float x_sp = av + dt_b;
        float g = -a_exp * (x_sp > 20.0f ? x_sp : log1pf(expf(x_sp)));
        if (m.has_lb && g < m.lb) g = m.lb;
        const float decay = expf(g);
#pragma unroll
        for (int r = 0; r < MAX_VR; ++r)
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) S[r][c] *= decay;

        const int step_i = t - t0;
        const bool rec_store = (m.anchor && m.verify && step_i < m.tmax);
        const int rec_base = rec_store ? (1 + step_i * m.fstr) : 0;
        if (rec_store && wave == 0 && lane == 0)
            state[gdp_factor_off(b_slot, h, rec_base, m)] = (p == 0) ? -1.0f : decay;

        for (int j = 0; j < m.nh; ++j) {
            float kr[MAX_KC];
            float kn2 = 0.0f;
            const long kb = (long)t * m.kr + (long)((h * m.nh + j) * m.dk) * m.kc;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                const float kv = (ki < m.dk) ? nc_ld(k, kb + (long)ki * m.kc, m.k_bf16 != 0) : 0.0f;
                kr[c] = kv;
                kn2 += kv * kv;
            }
            kn2 = r2d_wave_sum(kn2);
            const float kinv = rsqrtf(kn2 + kL2Eps);
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) kr[c] *= kinv;

            const float bv = nc_ld(b, (long)t * m.br + (long)(h * m.nh + j) * m.bc, m.b_bf16 != 0);
            const float beta = nc_sigmoid(bv);
            const long vb = (long)t * m.vr + (long)((h * m.nh + j) * m.dv) * m.vc;
            const int fj = rec_store ? (rec_base + 1 + j * m.fstep) : 0;
            if (rec_store && wave == 0) {
#pragma unroll
                for (int c = 0; c < MAX_KC; ++c) {
                    const int ki = lane + 32 * c;
                    if (ki < m.dk) state[gdp_factor_off(b_slot, h, fj + ki, m)] = kr[c];
                }
                if (lane == 0) state[gdp_factor_off(b_slot, h, fj + m.dk + m.dv, m)] = beta;
            }

#pragma unroll
            for (int r = 0; r < MAX_VR; ++r) {
                const int vi = wave + 8 * r;
                if (vi < m.dv) {
                    float sk = 0.0f;
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) sk += S[r][c] * kr[c];
                    sk = r2d_wave_sum(sk);
                    const float vv = nc_ld(v, vb + (long)vi * m.vc, m.v_bf16 != 0);
                    if (rec_store && lane == 0) state[gdp_factor_off(b_slot, h, fj + m.dk + vi, m)] = vv;
                    const float delta = beta * (vv - sk);
#pragma unroll
                    for (int c = 0; c < MAX_KC; ++c) S[r][c] = fmaf(delta, kr[c], S[r][c]);
                }
            }
        }

        float qr[MAX_KC];
        float qn2 = 0.0f;
        const long qb = (long)t * m.qr + (long)(h * m.dk) * m.qc;
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) {
            const int ki = lane + 32 * c;
            const float qv = (ki < m.dk) ? nc_ld(q, qb + (long)ki * m.qc, m.q_bf16 != 0) : 0.0f;
            qr[c] = qv;
            qn2 += qv * qv;
        }
        qn2 = r2d_wave_sum(qn2);
        const float qinv = m.q_scale * rsqrtf(qn2 + kL2Eps);
#pragma unroll
        for (int c = 0; c < MAX_KC; ++c) qr[c] *= qinv;

        const long ob = (long)t * m.or_ + (long)(h * m.dv) * m.oc;
#pragma unroll
        for (int r = 0; r < MAX_VR; ++r) {
            const int vi = wave + 8 * r;
            if (vi < m.dv) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < MAX_KC; ++c) acc = fmaf(S[r][c], qr[c], acc);
                acc = r2d_wave_sum(acc);
                if (lane == 0) nc_st(o, ob + (long)vi * m.oc, acc, m.o_bf16 != 0);
            }
        }
        if (!m.anchor && m.verify) {
            if (step_i < m.pitch) {
                const int w_slot = slots[(long)s * m.sl_s + (long)step_i * m.sl_c];
                if (w_slot >= 0 && w_slot < m.n_slots) {
#pragma unroll
                    for (int r = 0; r < MAX_VR; ++r) {
                        const int vi = wave + 8 * r;
#pragma unroll
                        for (int c = 0; c < MAX_KC; ++c) {
                            const int ki = lane + 32 * c;
                            if (vi < m.dv && ki < m.dk)
                                state[(long)w_slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 +
                                      (long)ki * m.st3] = S[r][c];
                        }
                    }
                }
            }
        }
    }

    if (!m.verify) {
#pragma unroll
        for (int r = 0; r < MAX_VR; ++r) {
            const int vi = wave + 8 * r;
#pragma unroll
            for (int c = 0; c < MAX_KC; ++c) {
                const int ki = lane + 32 * c;
                if (vi < m.dv && ki < m.dk)
                    state[(long)slot * m.st0 + (long)h * m.st1 + (long)vi * m.st2 + (long)ki * m.st3] =
                        S[r][c];
            }
        }
        if (m.anchor && wave == 0 && lane == 0)
            state[gdp_factor_off(b_slot, h, 0, m)] = 0.0f;
    } else if (m.anchor && wave == 0 && lane == 0) {
        const int n_rec = (t1 - t0) < m.tmax ? (t1 - t0) : m.tmax;
        state[gdp_factor_off(b_slot, h, 0, m)] = (float)n_rec;
    }
}

/* ========================================================================== gdp_rmsnorm_gated */

template <int MAX_DC>
__global__ __launch_bounds__(128) void gdp_rmsnorm_gated_kernel(
    const void* __restrict__ o, const void* __restrict__ z,
    const void* __restrict__ w, void* __restrict__ y,
    int H, int D, float eps,
    long or_, long oc, long zr, long zc, long ws, long yr, long yc,
    int o_bf16, int z_bf16, int w_bf16, int y_bf16) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int h    = (int)blockIdx.x * 4 + wave;
    const int m    = (int)blockIdx.y;
    if (h >= H) return;

    const long off = (long)h * D;
    float g[MAX_DC];
    float ss = 0.0f;
#pragma unroll
    for (int c = 0; c < MAX_DC; ++c) {
        const int d = lane + 32 * c;
        if (d < D) {
            const float ov = nc_ld(o, (long)m * or_ + (off + d) * oc, o_bf16 != 0);
            const float zv = nc_ld(z, (long)m * zr + (off + d) * zc, z_bf16 != 0);
            const float gv = ov * nc_silu(zv);
            g[c] = gv;
            ss += gv * gv;
        } else {
            g[c] = 0.0f;
        }
    }
    ss = r2d_wave_sum(ss);
    const float inv = rsqrtf(ss / (float)D + eps);
#pragma unroll
    for (int c = 0; c < MAX_DC; ++c) {
        const int d = lane + 32 * c;
        if (d < D) {
            const float wv = nc_ld(w, (off + d) * ws, w_bf16 != 0);
            nc_st(y, (long)m * yr + (off + d) * yc, g[c] * inv * wv, y_bf16 != 0);
        }
    }
}

/* ========================================================================== quant_fp8_pow2 */

__global__ __launch_bounds__(128) void quant_fp8_pow2_kernel(
    const void* __restrict__ x, uint8_t* __restrict__ q, float* __restrict__ s,
    int M, int n, long xr, long xc, long qr, long qc, long sr, int x_bf16) {
    const int lane = (int)threadIdx.x & 31;
    const int r    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (r >= M) return;

    float am = 0.0f;
    for (int d = lane; d < n; d += 32)
        am = fmaxf(am, fabsf(nc_ld(x, (long)r * xr + (long)d * xc, x_bf16 != 0)));
    am = nc_wave_max(am);

    float sc = 0.0f;
    float inv = 0.0f;
    if (am > 0.0f) {
        if (isfinite(am)) {
            int exponent = 0;
            const float frac = frexpf(am * (1.0f / 448.0f), &exponent);
            sc = ldexpf(1.0f, exponent - (frac == 0.5f ? 1 : 0));
            inv = 1.0f / sc;
        } else {
            sc = am;
            inv = 0.0f;
        }
    }
    if (lane == 0) s[(long)r * sr] = sc;

    for (int d = lane; d < n; d += 32) {
        const float raw = nc_ld(x, (long)r * xr + (long)d * xc, x_bf16 != 0);
        float v = (am > 0.0f) ? (raw * inv) : (isnan(raw) ? raw : 0.0f);
        if (isnan(v)) v = fabsf(v);
        else if (v > 448.0f) v = 448.0f;
        else if (v < -448.0f) v = -448.0f;
        q[(long)r * qr + (long)d * qc] = (uint8_t)r2d_fp8::f32_to_e4m3(v);
    }
}

/* ========================================================================== dsa_index_store */

__global__ __launch_bounds__(128) void dsa_index_store_kernel(
    const uint8_t* __restrict__ k, const float* __restrict__ ks,
    const int32_t* __restrict__ sm, uint8_t* __restrict__ cache,
    int M, int n, int bs, long pages, long kp, long ksp, long smp, long cp, long ct) {
    const int lane = (int)threadIdx.x & 31;
    const int m    = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
    if (m >= M) return;

    const int32_t slot = sm[(long)m * smp];
    if (slot < 0 || (long)slot >= pages * bs) return;

    const long page = (long)(slot / bs), off = (long)(slot % bs);
    uint8_t* dst = cache + page * cp + off * ct;
    for (int d = lane * 4; d < n; d += 128)
        *(uint32_t*)(dst + d) = nc_bytes4(k + (long)m * kp + d);
    if (lane == 0) *(float*)(dst + n) = ks[(long)m * ksp];
}

/* ========================================================================== dsa_token_score */

struct DsaScoreMeta {
    long qr, qh, qsr, qsc, gr, gc, kp, kt, btr, btc, cur, pos_s, op;
    int  rows, cols, seqs, pages, bs, window, row0, heads, n;
    float norm;
};

__global__ __launch_bounds__(64) void dsa_rebase_cu_kernel(
    const int32_t* __restrict__ cu, int32_t* __restrict__ out,
    long cs, long os, int count, int row0) {
    for (int i = (int)threadIdx.x; i < count; i += (int)blockDim.x)
        out[(long)i * os] = cu[(long)i * cs] - row0;
}

/* Wave32 software-E4M3 Lightning Indexer scoring:
 * 4 waves per block, 1 block handles 32 key tokens of one query row (8 keys/wave).
 * Query row [heads, n] + combined head coefficients [heads] are staged once in LDS. */
__global__ __launch_bounds__(128) void dsa_token_score_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    constexpr int kKeysPerWave = 8;
    constexpr int kBlockKeys   = 4 * kKeysPerWave;
    __shared__ float coeffs[64];
    __shared__ float sh_e4m3[256];
    __shared__ int   sh_seq, sh_rem;
    extern __shared__ uint8_t qa[]; /* m.heads * m.n bytes */

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int o_r  = (int)blockIdx.y;
    const int r    = m.row0 + o_r;
    const int tb   = (int)blockIdx.x * kBlockKeys;

    sh_e4m3[tid]       = r2d_fp8::e4m3((uint32_t)tid);
    sh_e4m3[tid + 128] = r2d_fp8::e4m3((uint32_t)(tid + 128));

    if (tid == 0) {
        int s = -1;
        for (int i = 0; i < m.seqs; ++i) {
            if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) {
                s = i;
                break;
            }
        }
        sh_seq = s;
        const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
        sh_rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
    }
    __syncthreads();

    const int seq = sh_seq;
    const int rem = sh_rem;
    if (tb >= rem || seq < 0) {
        for (int i = tid; i < kBlockKeys; i += 128)
            if (tb + i < m.cols) out[(long)o_r * m.op + tb + i] = -INFINITY;
        return;
    }

    if (tid < m.heads)
        coeffs[tid] = qs[(long)r * m.qsr + (long)tid * m.qsc] *
                      gate[(long)r * m.gr + (long)tid * m.gc];

    const int n4 = m.n >> 2;
    const int total_q4 = m.heads * n4;
    for (int j = tid; j < total_q4; j += 128) {
        const int h = j / n4;
        const int d = (j % n4) << 2;
        *(uint32_t*)(qa + h * m.n + d) = nc_bytes4(q + (long)r * m.qr + (long)h * m.qh + d);
    }
    __syncthreads();

    for (int ki = 0; ki < kKeysPerWave; ++ki) {
        const int tok = tb + wave * kKeysPerWave + ki;
        if (tok >= m.cols) continue;
        if (tok >= rem) {
            if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
            continue;
        }
        const int pg = bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc];
        if (pg < 0 || pg >= m.pages) {
            if (lane == 0) out[(long)o_r * m.op + tok] = -INFINITY;
            continue;
        }
        const uint8_t* kp = cache + (long)pg * m.kp + (long)(tok % m.bs) * m.kt;
        const float k_sc = *(const float*)(kp + m.n);

        if (m.n <= 128) {
            const int d = lane << 2;
            const uint32_t kw = (d < m.n) ? nc_bytes4(kp + d) : 0u;
            const float k0 = (d < m.n) ? sh_e4m3[kw & 0xffu] : 0.0f;
            const float k1 = (d < m.n) ? sh_e4m3[(kw >> 8) & 0xffu] : 0.0f;
            const float k2 = (d < m.n) ? sh_e4m3[(kw >> 16) & 0xffu] : 0.0f;
            const float k3 = (d < m.n) ? sh_e4m3[(kw >> 24) & 0xffu] : 0.0f;

            float sum = 0.0f;
            for (int h = 0; h < m.heads; ++h) {
                const uint32_t qw = (d < m.n) ? *(const uint32_t*)(qa + h * m.n + d) : 0u;
                float dot = 0.0f;
                if (d < m.n) {
                    dot = fmaf(k0, sh_e4m3[qw & 0xffu],
                          fmaf(k1, sh_e4m3[(qw >> 8) & 0xffu],
                          fmaf(k2, sh_e4m3[(qw >> 16) & 0xffu],
                               k3 * sh_e4m3[(qw >> 24) & 0xffu])));
                }
                dot = r2d_wave_sum(dot);
                sum += fmaxf(dot, 0.0f) * coeffs[h];
            }
            if (lane == 0) out[(long)o_r * m.op + tok] = sum * k_sc * m.norm;
        } else {
            float sum = 0.0f;
            for (int h = 0; h < m.heads; ++h) {
                float dot = 0.0f;
                for (int d = lane << 2; d < m.n; d += 128) {
                    const uint32_t kw = nc_bytes4(kp + d);
                    const uint32_t qw = *(const uint32_t*)(qa + h * m.n + d);
                    dot += sh_e4m3[kw & 0xffu] * sh_e4m3[qw & 0xffu]
                         + sh_e4m3[(kw >> 8) & 0xffu] * sh_e4m3[(qw >> 8) & 0xffu]
                         + sh_e4m3[(kw >> 16) & 0xffu] * sh_e4m3[(qw >> 16) & 0xffu]
                         + sh_e4m3[(kw >> 24) & 0xffu] * sh_e4m3[(qw >> 24) & 0xffu];
                }
                dot = r2d_wave_sum(dot);
                sum += fmaxf(dot, 0.0f) * coeffs[h];
            }
            if (lane == 0) out[(long)o_r * m.op + tok] = sum * k_sc * m.norm;
        }
    }
}

/* Tiled prefill variant of dsa_token_score (n == 128, heads <= 4).
 *
 * The per-key kernel above spends one wave reduction per (query, key, head) and re-reads every
 * key once per query row, so a chunked prefill of T rows over C cached keys costs T * C key
 * loads and T * C * heads wave reductions -- the term that turns quadratic at long context.
 *
 * Here a 128-thread block owns 16 query rows x 32 keys. Query and key bytes are decoded once
 * into LDS as fp16 pairs (E4M3 is exact in fp16), and each thread accumulates a 2-row x 2-key
 * register tile with v_dot2_f32_f16 (fp32 accumulate, exact products), so no cross-lane
 * reduction is needed and each key is read once per 16 rows. A block whose rows belong to more
 * than one sequence takes the scalar path below, which follows the reference semantics.
 * Masking, ReLU, head coefficients, key scale and norm follow dsa_token_score_kernel. */
constexpr int kScRows = 16;   /* query rows per block          */
constexpr int kScKeys = 32;   /* keys per block                */
constexpr int kScN    = 128;  /* indexer head dim (fp8 bytes)  */
constexpr int kScH    = 4;    /* max indexer heads             */
constexpr int kScRowW = kScN / 2 + 4; /* u32 (fp16 pairs) per LDS row, 16-B aligned, padded */

typedef _Float16 sc_f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float sc_fdot2(float acc, uint32_t a, uint32_t b) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(sc_f16x2, a), __builtin_bit_cast(sc_f16x2, b),
                                  acc, false);
}

__global__ __launch_bounds__(128) void dsa_token_score_tiled_kernel(
    const uint8_t* __restrict__ q, const float* __restrict__ qs,
    const float* __restrict__ gate, const uint8_t* __restrict__ cache,
    const int32_t* __restrict__ bt, const int32_t* __restrict__ pos,
    const int32_t* __restrict__ cu, float* __restrict__ out, DsaScoreMeta m) {
    __shared__ uint16_t sh_h[256];                                   /* E4M3 -> fp16 bits    */
    __shared__ float    sh_f[256];                                   /* E4M3 -> f32          */
    __shared__ __attribute__((aligned(16))) uint32_t sq[kScRows * kScH][kScRowW];
    __shared__ __attribute__((aligned(16))) uint32_t sk[kScKeys][kScRowW];
    __shared__ float sh_coef[kScRows][kScH];
    __shared__ float sh_ksc[kScKeys];
    __shared__ int   sh_kok[kScKeys];
    __shared__ int   sh_seq[kScRows], sh_rem[kScRows];
    __shared__ int   sh_mixed, sh_maxrem;

    const int tid = (int)threadIdx.x;
    const int tb  = (int)blockIdx.x * kScKeys;
    const int rb  = (int)blockIdx.y * kScRows;

    {
        const float f0 = r2d_fp8::e4m3((uint32_t)tid);
        const float f1 = r2d_fp8::e4m3((uint32_t)(tid + 128));
        sh_f[tid] = f0;
        sh_f[tid + 128] = f1;
        const uint32_t p = __builtin_bit_cast(uint32_t, (sc_f16x2)__builtin_amdgcn_cvt_pkrtz(f0, f1));
        sh_h[tid] = (uint16_t)(p & 0xFFFFu);
        sh_h[tid + 128] = (uint16_t)(p >> 16);
    }
    if (tid < kScRows) {
        const int o_r = rb + tid;
        int s = -1, rem = 0;
        if (o_r < m.rows) {
            const int r = m.row0 + o_r;
            for (int i = 0; i < m.seqs; ++i)
                if (r >= cu[(long)i * m.cur] && r < cu[(long)(i + 1) * m.cur]) { s = i; break; }
            const int p = (s >= 0) ? pos[(long)r * m.pos_s] : -1;
            rem = (s >= 0 && p >= 0) ? max(0, p - m.window + 1) : 0;
        }
        sh_seq[tid] = s;
        sh_rem[tid] = rem;
    }
    __syncthreads();
    if (tid == 0) {
        int s0 = -1, mixed = 0, mr = 0;
        for (int i = 0; i < kScRows; ++i) {
            const int s = sh_seq[i];
            if (s < 0) continue;
            if (s0 < 0) s0 = s; else if (s != s0) mixed = 1;
            mr = max(mr, sh_rem[i]);
        }
        sh_mixed = mixed;
        sh_maxrem = (s0 < 0) ? 0 : mr;
    }
    __syncthreads();

    /* Nothing in this tile is a live (row, key) pair: write the reference -inf and leave. */
    if (tb >= sh_maxrem) {
        for (int i = tid; i < kScRows * kScKeys; i += 128) {
            const int o_r = rb + i / kScKeys, tok = tb + i % kScKeys;
            if (o_r < m.rows && tok < m.cols) out[(long)o_r * m.op + tok] = -INFINITY;
        }
        return;
    }

    if (tid < kScRows * kScH) {
        const int ri = tid / kScH, h = tid % kScH;
        const int o_r = rb + ri;
        float cf = 0.f;
        if (o_r < m.rows && h < m.heads && sh_seq[ri] >= 0) {
            const int r = m.row0 + o_r;
            cf = qs[(long)r * m.qsr + (long)h * m.qsc] * gate[(long)r * m.gr + (long)h * m.gc];
        }
        sh_coef[ri][h] = cf;
    }

    if (sh_mixed) {
        /* Rows of more than one sequence (batched prefill boundary): reference-order scalar path. */
        __syncthreads();
        for (int i = tid; i < kScRows * kScKeys; i += 128) {
            const int ri = i / kScKeys, o_r = rb + ri, tok = tb + i % kScKeys;
            if (o_r >= m.rows || tok >= m.cols) continue;
            const int seq = sh_seq[ri];
            float res = -INFINITY;
            if (seq >= 0 && tok < sh_rem[ri]) {
                const int pg = bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc];
                if (pg >= 0 && pg < m.pages) {
                    const uint8_t* kp = cache + (long)pg * m.kp + (long)(tok % m.bs) * m.kt;
                    const int r = m.row0 + o_r;
                    float sum = 0.f;
                    for (int h = 0; h < m.heads; ++h) {
                        const uint8_t* qp = q + (long)r * m.qr + (long)h * m.qh;
                        float dot = 0.f;
                        for (int d = 0; d < m.n; ++d) dot = fmaf(sh_f[kp[d]], sh_f[qp[d]], dot);
                        sum += fmaxf(dot, 0.f) * sh_coef[ri][h];
                    }
                    res = sum * (*(const float*)(kp + m.n)) * m.norm;
                }
            }
            out[(long)o_r * m.op + tok] = res;
        }
        return;
    }

    /* Stage the query tile: [row][head][128 bytes] -> fp16 pairs. 16 rows x 4 heads x 32 words. */
    for (int j = tid; j < kScRows * kScH * (kScN / 4); j += 128) {
        const int w = j % (kScN / 4), rh = j / (kScN / 4);
        const int ri = rh / kScH, h = rh % kScH, o_r = rb + ri;
        uint32_t b = 0u;
        if (o_r < m.rows && h < m.heads && sh_seq[ri] >= 0)
            b = nc_bytes4(q + (long)(m.row0 + o_r) * m.qr + (long)h * m.qh + 4 * w);
        sq[rh][2 * w]     = (uint32_t)sh_h[b & 0xFFu] | ((uint32_t)sh_h[(b >> 8) & 0xFFu] << 16);
        sq[rh][2 * w + 1] = (uint32_t)sh_h[(b >> 16) & 0xFFu] | ((uint32_t)sh_h[b >> 24] << 16);
    }
    /* Stage the key tile of the tile's sequence. */
    int seq = -1;
    for (int i = 0; i < kScRows; ++i) if (sh_seq[i] >= 0) { seq = sh_seq[i]; break; }
    if (tid < kScKeys) {
        const int tok = tb + tid;
        int ok = 0;
        float ksc = 0.f;
        if (tok < m.cols && tok < sh_maxrem) {
            const int pg = bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc];
            if (pg >= 0 && pg < m.pages) {
                ok = 1;
                ksc = *(const float*)(cache + (long)pg * m.kp + (long)(tok % m.bs) * m.kt + m.n);
            }
        }
        sh_kok[tid] = ok;
        sh_ksc[tid] = ksc;
    }
    __syncthreads();
    for (int j = tid; j < kScKeys * (kScN / 4); j += 128) {
        const int w = j % (kScN / 4), kk = j / (kScN / 4), tok = tb + kk;
        uint32_t b = 0u;
        if (sh_kok[kk]) {
            const int pg = bt[(long)seq * m.btr + (long)(tok / m.bs) * m.btc];
            b = nc_bytes4(cache + (long)pg * m.kp + (long)(tok % m.bs) * m.kt + 4 * w);
        }
        sk[kk][2 * w]     = (uint32_t)sh_h[b & 0xFFu] | ((uint32_t)sh_h[(b >> 8) & 0xFFu] << 16);
        sk[kk][2 * w + 1] = (uint32_t)sh_h[(b >> 16) & 0xFFu] | ((uint32_t)sh_h[b >> 24] << 16);
    }
    __syncthreads();

    /* Thread tile: rows rg*2 + {0,1}, keys kg + 16 * {0,1}. */
    const int rg = tid >> 4, kg = tid & 15;
    const int r0 = rg * 2, k0 = kg, k1 = kg + 16;
    float score[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    for (int h = 0; h < m.heads; ++h) {
        float acc[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll 4
        for (int w4 = 0; w4 < kScN / 2; w4 += 4) {
            const uint4 qa = *reinterpret_cast<const uint4*>(&sq[(r0 + 0) * kScH + h][w4]);
            const uint4 qb = *reinterpret_cast<const uint4*>(&sq[(r0 + 1) * kScH + h][w4]);
            const uint4 ka = *reinterpret_cast<const uint4*>(&sk[k0][w4]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&sk[k1][w4]);
            acc[0][0] = sc_fdot2(sc_fdot2(sc_fdot2(sc_fdot2(acc[0][0], qa.x, ka.x), qa.y, ka.y), qa.z, ka.z), qa.w, ka.w);
            acc[0][1] = sc_fdot2(sc_fdot2(sc_fdot2(sc_fdot2(acc[0][1], qa.x, kb.x), qa.y, kb.y), qa.z, kb.z), qa.w, kb.w);
            acc[1][0] = sc_fdot2(sc_fdot2(sc_fdot2(sc_fdot2(acc[1][0], qb.x, ka.x), qb.y, ka.y), qb.z, ka.z), qb.w, ka.w);
            acc[1][1] = sc_fdot2(sc_fdot2(sc_fdot2(sc_fdot2(acc[1][1], qb.x, kb.x), qb.y, kb.y), qb.z, kb.z), qb.w, kb.w);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) score[i][j] += fmaxf(acc[i][j], 0.f) * sh_coef[r0 + i][h];
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int ri = r0 + i, o_r = rb + ri;
        if (o_r >= m.rows) continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int kk = j ? k1 : k0, tok = tb + kk;
            if (tok >= m.cols) continue;
            const bool live = sh_seq[ri] >= 0 && tok < sh_rem[ri] && sh_kok[kk];
            out[(long)o_r * m.op + tok] = live ? score[i][j] * sh_ksc[kk] * m.norm : -INFINITY;
        }
    }
}

/* ========================================================================== dsa_token_select */

constexpr int kSelThreads = 256;
constexpr int kSelWave    = 32;
constexpr int kSelWaves   = kSelThreads / kSelWave;
constexpr int kSelBins    = 256;
constexpr int kSelLdsCap  = 8192;

static inline int select_lds_cap() {
    static const int cap = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return 0;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0;
        const size_t stat = 4096;
        if (pr.sharedMemPerBlock <= stat) return 0;
        const size_t room = (pr.sharedMemPerBlock - stat) / sizeof(uint32_t);
        return (int)(room < (size_t)kSelLdsCap ? room : (size_t)kSelLdsCap);
    }();
    return cap;
}

__device__ __forceinline__ uint32_t dsa_keyof(float v, int32_t slot) {
    if (slot < 0 || !__builtin_isfinite(v)) return 0u;
    const uint32_t bits = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void sel_bin_suffix(const uint32_t* hist, uint32_t* suf, uint32_t* wt) {
    const int t = (int)threadIdx.x, lane = t & 31, wave = t >> 5;
    uint32_t x = 0;
    if (t < kSelBins) {
        x = nc_wave_suffix_u32(hist[t], lane);
        if (lane == 0) wt[wave] = x;
    }
    __syncthreads();
    if (t < kSelBins) {
        uint32_t above = 0;
        for (int w = wave + 1; w < kSelBins / kSelWave; ++w) above += wt[w];
        suf[t] = x + above;
    }
    __syncthreads();
}

__device__ __forceinline__ void sel_counts_before(const uint32_t* wsum, int lane, int wave,
                                                  uint32_t* before, uint32_t* total) {
    const uint32_t c   = lane < kSelWaves ? wsum[lane] : 0u;
    const uint32_t inc = nc_wave_prefix_u32(c, lane);
    const int w        = __builtin_amdgcn_readfirstlane(wave);
    *before = (uint32_t)__builtin_amdgcn_readlane((int)(inc - c), w);
    *total  = (uint32_t)__builtin_amdgcn_readlane((int)inc, kSelWaves - 1);
}

__global__ __launch_bounds__(kSelThreads) void dsa_token_select_kernel(
    const float* __restrict__ scores, const int32_t* __restrict__ bt,
    const int32_t* __restrict__ pos, const int32_t* __restrict__ cu,
    int32_t* __restrict__ slots, int32_t* __restrict__ length,
    int nb, int bs, int topk, int win, int nseq, int s_cols,
    long s_ld, long bt_rs, long bt_cs, long o_ld, long pos_s, long cu_s, long len_s, int cap) {
    __shared__ uint32_t hist[kSelBins];
    __shared__ uint32_t suf[kSelBins];
    __shared__ uint32_t wsum[kSelWaves];
    __shared__ uint32_t sh_T, sh_need, sh_out;
    __shared__ int      sh_seq;
    extern __shared__ uint32_t sh_key[];

    const int m    = (int)blockIdx.x;
    const int t    = (int)threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;

    if (t == 0) sh_seq = -1;
    __syncthreads();
    for (int i = t; i < nseq; i += kSelThreads)
        if (m >= cu[(long)i * cu_s] && m < cu[(long)(i + 1) * cu_s]) sh_seq = i;
    __syncthreads();

    const int seq = sh_seq;
    const int p   = (seq >= 0) ? pos[(long)m * pos_s] : -1;
    int32_t* ou   = slots + (size_t)m * o_ld;

    if (seq < 0 || p < 0) {
        for (int i = t; i < topk + win; i += kSelThreads) ou[i] = -1;
        if (t == 0) length[(long)m * len_s] = 0;
        return;
    }

    const int max_tok = nb * bs;
    const int win_lo  = max(0, p - win + 1);
    const int win_hi  = min(p + 1, max_tok);
    const int sc_lim  = scores ? min(s_cols, max_tok) : max_tok;
    const int rem_end = min(win_lo, sc_lim);

    const float*   sc = scores ? (scores + (size_t)m * s_ld) : nullptr;
    const int32_t* tb = bt + (size_t)seq * bt_rs;

    auto slot_at = [&](int tok) -> int32_t {
        const int32_t pg = tb[(long)(tok / bs) * bt_cs];
        return (pg >= 0) ? (int32_t)(pg * bs + (tok % bs)) : -1;
    };
    auto key_at = [&](int tok) -> uint32_t {
        return dsa_keyof(sc ? sc[tok] : 0.0f, slot_at(tok));
    };

    const bool cached = (cap > 0 && rem_end <= cap);
    if (cached) {
        for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
            const int b = b0 + t;
            if (b < rem_end) sh_key[b] = key_at(b);
        }
        __syncthreads();
    }

    uint32_t T = 0, need = 0;
    if (rem_end > topk) {
        uint32_t fixed = 0, want = (uint32_t)topk;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int i = t; i < kSelBins; i += kSelThreads) hist[i] = 0;
            __syncthreads();
            const uint32_t mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            for (int b = t; b < rem_end; b += kSelThreads) {
                const uint32_t k = cached ? sh_key[b] : key_at(b);
                if (k != 0u && (k & mask) == (fixed & mask))
                    atomicAdd(&hist[(k >> shift) & 255u], 1u);
            }
            __syncthreads();
            sel_bin_suffix(hist, suf, wsum);
            if (t == 0) { sh_T = fixed; sh_need = want - suf[0]; }
            __syncthreads();
            {
                const uint32_t after = (t + 1 < kSelBins) ? suf[t + 1] : 0u;
                if (suf[t] >= want && after < want) {
                    sh_T    = fixed | ((uint32_t)t << shift);
                    sh_need = want - after;
                }
            }
            __syncthreads();
            const bool every = (shift == 24) && (suf[0] <= want);
            fixed = every ? 0u : sh_T;
            want  = sh_need;
            if (every) break;
        }
        T    = fixed;
        need = want;
    }

    __syncthreads();
    if (t == 0) sh_out = 0;
    __syncthreads();

    uint32_t taken_eq = 0;
    for (int b0 = 0; b0 < rem_end; b0 += kSelThreads) {
        const int b = b0 + t;
        uint32_t k = 0;
        if (b < rem_end) k = cached ? sh_key[b] : key_at(b);
        const bool hi = (k != 0u) && (rem_end <= topk || k > T);
        const bool eq = (k != 0u) && (rem_end > topk) && (k == T);

        const unsigned long long mh = __ballot(hi), me = __ballot(eq);
        const uint32_t rh = (uint32_t)__popcll(mh & ((1ull << lane) - 1ull));
        const uint32_t re = (uint32_t)__popcll(me & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mh);
        __syncthreads();
        uint32_t before_h = 0, tot_h = 0;
        sel_counts_before(wsum, lane, wave, &before_h, &tot_h);
        const uint32_t base_h = sh_out + before_h;
        __syncthreads();
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(me);
        __syncthreads();
        uint32_t before_e = 0, tot_e = 0;
        sel_counts_before(wsum, lane, wave, &before_e, &tot_e);
        const uint32_t base_e = taken_eq + before_e;

        if (hi) {
            const uint32_t sl_idx = base_h + rh;
            if (sl_idx < (uint32_t)topk) ou[sl_idx] = slot_at(b);
        }
        if (eq) {
            const uint32_t rnk = base_e + re;
            if (rnk < need) {
                const uint32_t sl_idx = (uint32_t)topk - need + rnk;
                ou[sl_idx] = slot_at(b);
            }
        }
        __syncthreads();
        if (t == 0) sh_out += tot_h;
        taken_eq += tot_e;
        __syncthreads();
    }

    if (t == 0) {
        if (rem_end > topk && T != 0u) sh_out = (uint32_t)topk;
    }
    __syncthreads();

    for (int b0 = win_lo; b0 < win_hi; b0 += kSelThreads) {
        const int b = b0 + t;
        int32_t sl = -1;
        if (b < win_hi) sl = slot_at(b);
        const bool valid = (b < win_hi) && (sl >= 0);
        const unsigned long long mv = __ballot(valid);
        const uint32_t rv = (uint32_t)__popcll(mv & ((1ull << lane) - 1ull));
        if (lane == 0) wsum[wave] = (uint32_t)__popcll(mv);
        __syncthreads();
        uint32_t before_v = 0, tot_v = 0;
        sel_counts_before(wsum, lane, wave, &before_v, &tot_v);
        const uint32_t base_v = sh_out + before_v;
        if (valid) ou[base_v + rv] = sl;
        __syncthreads();
        if (t == 0) sh_out += tot_v;
        __syncthreads();
    }

    const uint32_t total_out = sh_out;
    for (int i = t + (int)total_out; i < topk + win; i += kSelThreads) ou[i] = -1;
    if (t == 0) length[(long)m * len_s] = (int32_t)total_out;
}

/* ========================================================================== sparse_mqa_attn */

template <int MAX_DC, bool KV_FP8>
__global__ __launch_bounds__(128) void sparse_mqa_attn_kernel(
    const void* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ len,
    void* __restrict__ o,
    int H, int D, int max_sel, int bs, long max_slots, float scale,
    long qr, long qc, long kp0, long kp2, long kp3, long sl_r, long sl_c,
    long ln_s, long or_, long oc, int q_bf16, int o_bf16) {
    const int lane = (int)threadIdx.x & 31;
    const int wave = (int)threadIdx.x >> 5;
    const int h    = (int)blockIdx.x * 4 + wave;
    const int m    = (int)blockIdx.y;
    if (h >= H) return;

    const int raw_cnt = len[(long)m * ln_s];
    const int cnt = raw_cnt < 0 ? 0 : (raw_cnt > max_sel ? max_sel : raw_cnt);

    float qv[MAX_DC];
    float acc[MAX_DC];
    const long qb = (long)m * qr + (long)(h * D) * qc;
#pragma unroll
    for (int c = 0; c < MAX_DC; ++c) {
        const int d = lane + 32 * c;
        qv[c] = (d < D) ? nc_ld(q, qb + (long)d * qc, q_bf16 != 0) : 0.0f;
        acc[c] = 0.0f;
    }

    float max_s = -INFINITY;
    float denom = 0.0f;
    const int32_t* srow = slots + (long)m * sl_r;

    for (int i = 0; i < cnt; ++i) {
        const int32_t sl = srow[(long)i * sl_c];
        if (sl < 0 || (long)sl >= max_slots) continue;
        const long pg = (long)(sl / bs), off = (long)(sl % bs);
        const long ko = pg * kp0 + off * kp2;
        const long vo = ko + (long)D * kp3;

        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_DC; ++c) {
            const int d = lane + 32 * c;
            if (d < D) {
                const float kv_k = KV_FP8
                    ? r2d_fp8::e4m3(((const uint8_t*)kv)[ko + (long)d * kp3])
                    : bf16_to_f32(((const uint16_t*)kv)[ko + (long)d * kp3]);
                dot += qv[c] * kv_k;
            }
        }
        dot = r2d_wave_sum(dot);
        const float sc = dot * scale;

        if (sc > max_s) {
            const float corr = __builtin_isfinite(max_s) ? expf(max_s - sc) : 0.0f;
            denom = denom * corr + 1.0f;
#pragma unroll
            for (int c = 0; c < MAX_DC; ++c) {
                const int d = lane + 32 * c;
                if (d < D) {
                    const float kv_v = KV_FP8
                        ? r2d_fp8::e4m3(((const uint8_t*)kv)[vo + (long)d * kp3])
                        : bf16_to_f32(((const uint16_t*)kv)[vo + (long)d * kp3]);
                    acc[c] = acc[c] * corr + kv_v;
                }
            }
            max_s = sc;
        } else {
            const float p = expf(sc - max_s);
            denom += p;
#pragma unroll
            for (int c = 0; c < MAX_DC; ++c) {
                const int d = lane + 32 * c;
                if (d < D) {
                    const float kv_v = KV_FP8
                        ? r2d_fp8::e4m3(((const uint8_t*)kv)[vo + (long)d * kp3])
                        : bf16_to_f32(((const uint16_t*)kv)[vo + (long)d * kp3]);
                    acc[c] += p * kv_v;
                }
            }
        }
    }

    const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
    const long ob = (long)m * or_ + (long)(h * D) * oc;
#pragma unroll
    for (int c = 0; c < MAX_DC; ++c) {
        const int d = lane + 32 * c;
        if (d < D) nc_st(o, ob + (long)d * oc, acc[c] * inv, o_bf16 != 0);
    }
}

/* Fast D==256 Sparse MQA kernel with 4-head LDS K/V reuse, 128-bit/64-bit coalesced loads,
 * and optional Split-KV across blockIdx.z for small M (decode / small batch).
 * Layout per lane: d = lane * 8 + c (c = 0..7) -> 8 consecutive elements = 1x uint4 (BF16) or
 * 1x uint2 (FP8 E4M3). 4 waves cooperatively load 4 selected slots per tile into bank-conflict-free
 * LDS, so K & V are loaded once from HBM2 and shared across all 4 query heads in the block. */
constexpr int kMqaPartStride = 258; /* 256 acc floats + max_s + denom */

template <bool KV_FP8, bool SPLIT>
__global__ __launch_bounds__(128) void sparse_mqa_d256_kernel(
    const void* __restrict__ q, const void* __restrict__ kv,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ len,
    void* __restrict__ o, float* __restrict__ partials,
    int H, int max_sel, int bs, long max_slots, float scale,
    long qr, long kp0, long kp2, long sl_r, long ln_s, long or_,
    int q_bf16, int o_bf16, int n_splits) {
    __shared__ uint4 sh_k_bf16[KV_FP8 ? 1 : 4][32];
    __shared__ uint4 sh_v_bf16[KV_FP8 ? 1 : 4][32];
    __shared__ uint2 sh_k_fp8 [KV_FP8 ? 4 : 1][32];
    __shared__ uint2 sh_v_fp8 [KV_FP8 ? 4 : 1][32];
    __shared__ float sh_e4m3  [KV_FP8 ? 256 : 1];
    __shared__ int   sh_ok[4];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int h    = (int)blockIdx.x * 4 + wave;
    const int m    = (int)blockIdx.y;
    const int sp   = SPLIT ? (int)blockIdx.z : 0;

    if constexpr (KV_FP8) {
        sh_e4m3[tid]       = r2d_fp8::e4m3((uint32_t)tid);
        sh_e4m3[tid + 128] = r2d_fp8::e4m3((uint32_t)(tid + 128));
        __syncthreads();
    }

    const int raw_cnt = len[(long)m * ln_s];
    const int cnt = raw_cnt < 0 ? 0 : (raw_cnt > max_sel ? max_sel : raw_cnt);

    int i0 = 0, i1 = cnt;
    if constexpr (SPLIT) {
        const int chunk = (cnt + n_splits - 1) / n_splits;
        i0 = sp * chunk;
        i1 = min(cnt, i0 + chunk);
    }

    float qv[8];
    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    if (h < H) {
        const long qb = (long)m * qr + (long)h * 256 + (long)lane * 8;
        if (q_bf16) {
            uint4 qw;
            __builtin_memcpy(&qw, (const uint16_t*)q + qb, 16);
            const uint32_t u[4] = { qw.x, qw.y, qw.z, qw.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                qv[2 * j]     = bf16_to_f32((uint16_t)(u[j] & 0xFFFFu)) * scale;
                qv[2 * j + 1] = bf16_to_f32((uint16_t)(u[j] >> 16)) * scale;
            }
        } else {
            const float* qp = (const float*)q + qb;
#pragma unroll
            for (int c = 0; c < 8; ++c) qv[c] = qp[c] * scale;
        }
    }

    float max_s = -INFINITY;
    float denom = 0.0f;
    const int32_t* srow = slots + (long)m * sl_r;

    for (int base = i0; base < i1; base += 4) {
        const int idx = base + wave;
        int ok = 0;
        if (idx < i1) {
            const int32_t sl = srow[idx];
            if (sl >= 0 && (long)sl < max_slots) {
                ok = 1;
                const long pg  = (long)(sl / bs);
                const long off = (long)(sl % bs);
                const long ko  = pg * kp0 + off * kp2 + (long)lane * 8;
                const long vo  = ko + 256;
                if constexpr (KV_FP8) {
                    uint2 kk, vv;
                    __builtin_memcpy(&kk, (const uint8_t*)kv + ko, 8);
                    __builtin_memcpy(&vv, (const uint8_t*)kv + vo, 8);
                    sh_k_fp8[wave][lane] = kk;
                    sh_v_fp8[wave][lane] = vv;
                } else {
                    uint4 kk, vv;
                    __builtin_memcpy(&kk, (const uint16_t*)kv + ko, 16);
                    __builtin_memcpy(&vv, (const uint16_t*)kv + vo, 16);
                    sh_k_bf16[wave][lane] = kk;
                    sh_v_bf16[wave][lane] = vv;
                }
            }
        }
        if (lane == 0) sh_ok[wave] = ok;
        __syncthreads();

        if (h < H) {
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (!sh_ok[t]) continue;
                float dot = 0.0f;
                if constexpr (KV_FP8) {
                    const uint2 kk = sh_k_fp8[t][lane];
                    const uint32_t k0 = kk.x, k1 = kk.y;
                    dot = fmaf(qv[0], sh_e4m3[k0 & 0xFFu], dot);
                    dot = fmaf(qv[1], sh_e4m3[(k0 >> 8) & 0xFFu], dot);
                    dot = fmaf(qv[2], sh_e4m3[(k0 >> 16) & 0xFFu], dot);
                    dot = fmaf(qv[3], sh_e4m3[(k0 >> 24) & 0xFFu], dot);
                    dot = fmaf(qv[4], sh_e4m3[k1 & 0xFFu], dot);
                    dot = fmaf(qv[5], sh_e4m3[(k1 >> 8) & 0xFFu], dot);
                    dot = fmaf(qv[6], sh_e4m3[(k1 >> 16) & 0xFFu], dot);
                    dot = fmaf(qv[7], sh_e4m3[(k1 >> 24) & 0xFFu], dot);
                } else {
                    const uint4 kk = sh_k_bf16[t][lane];
                    const uint32_t u[4] = { kk.x, kk.y, kk.z, kk.w };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dot = fmaf(qv[2 * j],     bf16_to_f32((uint16_t)(u[j] & 0xFFFFu)), dot);
                        dot = fmaf(qv[2 * j + 1], bf16_to_f32((uint16_t)(u[j] >> 16)), dot);
                    }
                }
                const float sc = r2d_wave_sum(dot);

                float vv_f[8];
                if constexpr (KV_FP8) {
                    const uint2 vv = sh_v_fp8[t][lane];
                    const uint32_t v0 = vv.x, v1 = vv.y;
                    vv_f[0] = sh_e4m3[v0 & 0xFFu];
                    vv_f[1] = sh_e4m3[(v0 >> 8) & 0xFFu];
                    vv_f[2] = sh_e4m3[(v0 >> 16) & 0xFFu];
                    vv_f[3] = sh_e4m3[(v0 >> 24) & 0xFFu];
                    vv_f[4] = sh_e4m3[v1 & 0xFFu];
                    vv_f[5] = sh_e4m3[(v1 >> 8) & 0xFFu];
                    vv_f[6] = sh_e4m3[(v1 >> 16) & 0xFFu];
                    vv_f[7] = sh_e4m3[(v1 >> 24) & 0xFFu];
                } else {
                    const uint4 vv = sh_v_bf16[t][lane];
                    const uint32_t u[4] = { vv.x, vv.y, vv.z, vv.w };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        vv_f[2 * j]     = bf16_to_f32((uint16_t)(u[j] & 0xFFFFu));
                        vv_f[2 * j + 1] = bf16_to_f32((uint16_t)(u[j] >> 16));
                    }
                }

                if (sc > max_s) {
                    const float corr = __builtin_isfinite(max_s) ? expf(max_s - sc) : 0.0f;
                    denom = denom * corr + 1.0f;
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[c] = fmaf(acc[c], corr, vv_f[c]);
                    max_s = sc;
                } else {
                    const float p = expf(sc - max_s);
                    denom += p;
#pragma unroll
                    for (int c = 0; c < 8; ++c) acc[c] = fmaf(p, vv_f[c], acc[c]);
                }
            }
        }
        __syncthreads();
    }

    if (h >= H) return;
    if constexpr (SPLIT) {
        float* dst = partials + ((long)m * H * n_splits + (long)h * n_splits + sp) * kMqaPartStride;
#pragma unroll
        for (int c = 0; c < 8; ++c) dst[lane * 8 + c] = acc[c];
        if (lane == 0) {
            dst[256] = max_s;
            dst[257] = denom;
        }
    } else {
        const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
        const long ob = (long)m * or_ + (long)h * 256 + (long)lane * 8;
        if (o_bf16) {
            uint32_t u[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t lo = (uint32_t)f32_to_bf16(acc[2 * j] * inv);
                const uint32_t hi = (uint32_t)f32_to_bf16(acc[2 * j + 1] * inv);
                u[j] = lo | (hi << 16);
            }
            const uint4 ow = make_uint4(u[0], u[1], u[2], u[3]);
            __builtin_memcpy((uint16_t*)o + ob, &ow, 16);
        } else {
            float* op = (float*)o + ob;
#pragma unroll
            for (int c = 0; c < 8; ++c) op[c] = acc[c] * inv;
        }
    }
}

__global__ __launch_bounds__(32) void sparse_mqa_reduce_d256_kernel(
    const float* __restrict__ partials, void* __restrict__ o,
    int H, int n_splits, long or_, int o_bf16) {
    const int lane = (int)threadIdx.x;
    const int h    = (int)blockIdx.x;
    const int m    = (int)blockIdx.y;
    const float* base = partials + ((long)m * H + h) * n_splits * kMqaPartStride;

    float m_glob = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float ms = base[(long)sp * kMqaPartStride + 256];
        const float ds = base[(long)sp * kMqaPartStride + 257];
        if (ds > 0.0f) m_glob = fmaxf(m_glob, ms);
    }

    float acc[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    float d_glob = 0.0f;
    if (__builtin_isfinite(m_glob)) {
        for (int sp = 0; sp < n_splits; ++sp) {
            const float* src = base + (long)sp * kMqaPartStride;
            const float ds = src[257];
            if (ds <= 0.0f) continue;
            const float w = expf(src[256] - m_glob);
            d_glob += ds * w;
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[c] = fmaf(w, src[lane * 8 + c], acc[c]);
        }
    }

    const float inv = d_glob > 0.0f ? (1.0f / d_glob) : 0.0f;
    const long ob = (long)m * or_ + (long)h * 256 + (long)lane * 8;
    if (o_bf16) {
        uint32_t u[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t lo = (uint32_t)f32_to_bf16(acc[2 * j] * inv);
            const uint32_t hi = (uint32_t)f32_to_bf16(acc[2 * j + 1] * inv);
            u[j] = lo | (hi << 16);
        }
        const uint4 ow = make_uint4(u[0], u[1], u[2], u[3]);
        __builtin_memcpy((uint16_t*)o + ob, &ow, 16);
    } else {
        float* op = (float*)o + ob;
#pragma unroll
        for (int c = 0; c < 8; ++c) op[c] = acc[c] * inv;
    }
}

}  /* namespace */

/* ========================================================================== C ABI entry points */

extern "C" int r2d_rad_wide_res_init(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return R2D_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &r = a->t[1];
    const long n = r2d_geti_or(a, "n", 0), S = r2d_geti_or(a, "streams", 3);
    if (!is_bf16_or_f32(x.dtype) || !is_bf16_or_f32(r.dtype)) return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || S < 1 || S > 8 || !x.data || !r.data ||
        x.rank != 2 || r.rank != 2 || x.shape[0] < 1 || r.shape[0] != x.shape[0] ||
        x.shape[1] != n || r.shape[1] != S * n)
        return R2D_NO(RAD_E_SHAPE);
    const long total = x.shape[0] * n;
    const dim3 grid((unsigned)((total + 255) / 256));
    return R2D_EMIT(stream, wide_res_init_kernel, grid, dim3(256), 0,
                    x.data, r.data, (int)x.shape[0], (int)n, (int)S,
                    x.stride[0], x.stride[1], r.stride[0], r.stride[1],
                    x.dtype == RAD_BF16 ? 1 : 0, r.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_wide_res_read_rmsnorm(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R2D_NO(RAD_E_INVAL);
    const RadTensor &r = a->t[0], &rl = a->t[1], &nw = a->t[2], &y = a->t[3];
    const long n = r2d_geti_or(a, "n", 0), S = r2d_geti_or(a, "streams", 3);
    const float eps = (float)r2d_getf(a, "eps", 1e-5);
    if (!is_bf16_or_f32(r.dtype) || rl.dtype != RAD_F32 ||
        !is_bf16_or_f32(nw.dtype) || !is_bf16_or_f32(y.dtype))
        return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || S < 1 || S > 8 || !std::isfinite(eps) || eps <= 0.0f ||
        !r.data || !rl.data || !nw.data || !y.data ||
        r.rank != 2 || y.rank != 2 || rl.rank != 1 || nw.rank != 1 ||
        r.shape[0] < 1 || y.shape[0] != r.shape[0] || r.shape[1] != S * n ||
        y.shape[1] != n || rl.shape[0] != S || nw.shape[0] != n)
        return R2D_NO(RAD_E_SHAPE);
    return R2D_EMIT(stream, wide_res_read_rmsnorm_kernel, dim3((unsigned)r.shape[0]), dim3(256), 0,
                    r.data, (const float*)rl.data, nw.data, y.data,
                    (int)n, (int)S, eps,
                    r.stride[0], r.stride[1], rl.stride[0], nw.stride[0],
                    y.stride[0], y.stride[1],
                    r.dtype == RAD_BF16 ? 1 : 0, nw.dtype == RAD_BF16 ? 1 : 0,
                    y.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_wide_res_write(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R2D_NO(RAD_E_INVAL);
    const RadTensor &r = a->t[0], &u = a->t[1], &wl = a->t[2], &ret = a->t[3];
    const long n = r2d_geti_or(a, "n", 0), S = r2d_geti_or(a, "streams", 3);
    const float max_forget = (float)r2d_getf(a, "max_forget", 0.1);
    if (!is_bf16_or_f32(r.dtype) || !is_bf16_or_f32(u.dtype) ||
        wl.dtype != RAD_F32 || ret.dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || S < 1 || S > 8 || !std::isfinite(max_forget) ||
        !r.data || !u.data || !wl.data || !ret.data ||
        r.rank != 2 || u.rank != 2 || wl.rank != 1 || ret.rank != 1 ||
        r.shape[0] < 1 || u.shape[0] != r.shape[0] || r.shape[1] != S * n ||
        u.shape[1] != n || wl.shape[0] != S || ret.shape[0] != S)
        return R2D_NO(RAD_E_SHAPE);
    const long total = r.shape[0] * n;
    const dim3 grid((unsigned)((total + 255) / 256));
    return R2D_EMIT(stream, wide_res_write_kernel, grid, dim3(256), 0,
                    r.data, u.data, (const float*)wl.data, (const float*)ret.data,
                    (int)r.shape[0], (int)n, (int)S, max_forget,
                    r.stride[0], r.stride[1], u.stride[0], u.stride[1],
                    wl.stride[0], ret.stride[0],
                    r.dtype == RAD_BF16 ? 1 : 0, u.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_clamped_relu2(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return R2D_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &y = a->t[1];
    const long n = r2d_geti_or(a, "n", 0);
    const float C = (float)r2d_getf(a, "clamp_scale", 16.0);
    if (!is_bf16_or_f32(x.dtype) || !is_bf16_or_f32(y.dtype)) return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || !std::isfinite(C) || C <= 0.0f || !x.data || !y.data ||
        x.rank != 2 || y.rank != 2 || x.shape[0] < 1 || x.shape[0] != y.shape[0] ||
        x.shape[1] != n || y.shape[1] != n)
        return R2D_NO(RAD_E_SHAPE);
    const long total = x.shape[0] * n;
    const dim3 grid((unsigned)((total + 255) / 256));
    return R2D_EMIT(stream, clamped_relu2_kernel, grid, dim3(256), 0,
                    x.data, y.data, (int)x.shape[0], (int)n, C, 1.0f / C,
                    x.stride[0], x.stride[1], y.stride[0], y.stride[1],
                    x.dtype == RAD_BF16 ? 1 : 0, y.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_gdp_conv_step(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R2D_NO(RAD_E_INVAL);
    const RadTensor &x = a->t[0], &w = a->t[1], &state = a->t[2];
    const RadTensor &cu = a->t[3], &slots = a->t[4], &pos = a->t[5], &y = a->t[6];
    const long C = r2d_geti_or(a, "channels", 0), width = r2d_geti_or(a, "width", 4);
    if (!is_bf16_or_f32(x.dtype) || !is_bf16_or_f32(w.dtype) ||
        !is_bf16_or_f32(state.dtype) || !is_bf16_or_f32(y.dtype) ||
        cu.dtype != RAD_I32 || slots.dtype != RAD_I32 || pos.dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    if (C < 1 || width < 2 || width > 16 || !x.data || !w.data || !state.data ||
        !cu.data || !slots.data || !pos.data || !y.data ||
        x.rank != 2 || y.rank != 2 || x.shape[0] < 1 || x.shape[0] != y.shape[0] ||
        x.shape[1] != C || y.shape[1] != C ||
        w.rank != 2 || w.shape[0] != C || w.shape[1] != width ||
        state.rank != 3 || state.shape[0] < 1 || state.shape[1] != C || state.shape[2] != width - 1 ||
        cu.rank != 1 || cu.shape[0] < 2 || (slots.rank != 1 && slots.rank != 2) ||
        slots.shape[0] < cu.shape[0] - 1 || pos.rank != 1 || pos.shape[0] < x.shape[0])
        return R2D_NO(RAD_E_SHAPE);
    const long n_seqs = cu.shape[0] - 1;
    if (n_seqs < 1 || n_seqs > 65535) return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((C + 255) / 256), (unsigned)n_seqs);
    return R2D_EMIT(stream, gdp_conv_step_kernel, grid, dim3(256), 0,
                    x.data, w.data, state.data, (const int32_t*)cu.data,
                    (const int32_t*)slots.data, (const int32_t*)pos.data, y.data,
                    (int)C, (int)width, (int)state.shape[0],
                    x.stride[0], x.stride[1], w.stride[0], w.stride[1],
                    state.stride[0], state.stride[1], state.stride[2],
                    cu.stride[0], slots.stride[0], pos.stride[0],
                    y.stride[0], y.stride[1],
                    x.dtype == RAD_BF16 ? 1 : 0, w.dtype == RAD_BF16 ? 1 : 0,
                    state.dtype == RAD_BF16 ? 1 : 0, y.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_gdp_recurrence(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 12) return R2D_NO(RAD_E_INVAL);
    const RadTensor &q = a->t[0], &k = a->t[1], &v = a->t[2], &adec = a->t[3], &b = a->t[4];
    const RadTensor &A_log = a->t[5], &dt_bias = a->t[6], &state = a->t[7];
    const RadTensor &cu = a->t[8], &slots = a->t[9], &pos = a->t[10], &o = a->t[11];

    const long H  = r2d_geti_or(a, "n_heads", 0);
    const long dk = r2d_geti_or(a, "k_dim", 0);
    const long dv = r2d_geti_or(a, "v_dim", 0);
    const long nh = r2d_geti_or(a, "num_householder", 3);
    const int has_lb = (int)(r2d_geti_or(a, "has_lower_bound", 0) != 0);
    const float lb   = (float)r2d_getf(a, "lower_bound", -20.0);
    const char* sf   = r2d_gets(a, "state_form");
    const bool anchor = sf && std::strcmp(sf, "anchor") == 0;
    if (sf && !anchor && std::strcmp(sf, "per_candidate") != 0)
        return R2D_NO(RAD_E_INVAL);

    if (!is_bf16_or_f32(q.dtype) || !is_bf16_or_f32(k.dtype) || !is_bf16_or_f32(v.dtype) ||
        !is_bf16_or_f32(adec.dtype) || !is_bf16_or_f32(b.dtype) || !is_bf16_or_f32(o.dtype) ||
        A_log.dtype != RAD_F32 || dt_bias.dtype != RAD_F32 || state.dtype != RAD_F32 ||
        cu.dtype != RAD_I32 || slots.dtype != RAD_I32 || pos.dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);

    for (int i = 0; i < 12; ++i)
        if (!a->t[i].data) return R2D_NO(RAD_E_INVAL);
    const long M = q.shape[0];
    if (H < 1 || dk < 1 || dk > 128 || dv < 1 || dv > 64 || nh < 1 || nh > 8 ||
        q.rank != 2 || M < 1 || q.shape[1] != H * dk ||
        k.rank != 2 || k.shape[0] != M || k.shape[1] != H * nh * dk ||
        v.rank != 2 || v.shape[0] != M || v.shape[1] != H * nh * dv ||
        adec.rank != 2 || adec.shape[0] != M || adec.shape[1] != H ||
        b.rank != 2 || b.shape[0] != M || b.shape[1] != H * nh ||
        A_log.rank != 1 || A_log.shape[0] != H ||
        dt_bias.rank != 1 || dt_bias.shape[0] != H ||
        state.rank != 4 || state.shape[0] < 1 || state.shape[1] != H ||
        state.shape[2] != dv || state.shape[3] != dk ||
        cu.rank != 1 || cu.shape[0] < 2 || (slots.rank != 1 && slots.rank != 2) ||
        slots.shape[0] < cu.shape[0] - 1 || pos.rank != 1 || pos.shape[0] < M ||
        o.rank != 2 || o.shape[0] != M || o.shape[1] != H * dv)
        return R2D_NO(RAD_E_SHAPE);

    GdpRecMeta meta{};
    meta.qr = q.stride[0]; meta.qc = q.stride[1];
    meta.kr = k.stride[0]; meta.kc = k.stride[1];
    meta.vr = v.stride[0]; meta.vc = v.stride[1];
    meta.ar = adec.stride[0]; meta.ac = adec.stride[1];
    meta.br = b.stride[0]; meta.bc = b.stride[1];
    meta.al_s = A_log.stride[0]; meta.dt_s = dt_bias.stride[0];
    meta.st0 = state.stride[0]; meta.st1 = state.stride[1];
    meta.st2 = state.stride[2]; meta.st3 = state.stride[3];
    const long n_seqs = cu.shape[0] - 1;
    if (n_seqs < 1 || n_seqs > 65535) return R2D_NO(RAD_E_SHAPE);
    const RadTensor* acc_t = (a->n_t >= 13 && a->t[12].data) ? &a->t[12] : nullptr;
    if (acc_t && (acc_t->dtype != RAD_I32 || acc_t->shape[0] < n_seqs))
        return R2D_NO(RAD_E_SHAPE);
    const int pitch = (slots.rank == 2) ? (int)slots.shape[1] : 1;
    const int fstep = (int)(dk + dv + 1);
    const int fstr  = (int)(1 + nh * fstep);
    const int tmax  = anchor ? (int)std::min<long>(32, (dv * dk - 1) / fstr) : 0;
    if (anchor && (pitch < 2 || tmax < 1)) return R2D_NO(RAD_E_SHAPE);
    meta.cu_s = cu.stride[0]; meta.sl_s = slots.stride[0];
    meta.sl_c = (slots.rank == 2) ? slots.stride[1] : 0;
    meta.acc_s = acc_t ? acc_t->stride[0] : 0;
    meta.pos_s = pos.stride[0];
    meta.or_ = o.stride[0]; meta.oc = o.stride[1];
    meta.H = (int)H; meta.dk = (int)dk; meta.dv = (int)dv; meta.nh = (int)nh;
    meta.n_slots = (int)state.shape[0];
    meta.has_lb = has_lb; meta.lb = lb;
    meta.pitch = pitch;
    meta.verify = (acc_t != nullptr && pitch > 1) ? 1 : 0;
    meta.anchor = anchor ? 1 : 0;
    meta.fstr = fstr; meta.fstep = fstep; meta.tmax = tmax;
    meta.q_scale = 1.0f / std::sqrt((float)dk);
    meta.q_bf16 = q.dtype == RAD_BF16 ? 1 : 0;
    meta.k_bf16 = k.dtype == RAD_BF16 ? 1 : 0;
    meta.v_bf16 = v.dtype == RAD_BF16 ? 1 : 0;
    meta.a_bf16 = adec.dtype == RAD_BF16 ? 1 : 0;
    meta.b_bf16 = b.dtype == RAD_BF16 ? 1 : 0;
    meta.o_bf16 = o.dtype == RAD_BF16 ? 1 : 0;

    const int32_t* acc_ptr = acc_t ? (const int32_t*)acc_t->data : nullptr;
    const bool use_full = (H * n_seqs >= 32) && (q.shape[0] > n_seqs * 8);
    if (use_full) {
        const dim3 grid((unsigned)H, (unsigned)n_seqs);
        const dim3 blk(32, 8);
        if (dv <= 16 && dk <= 32)
            return R2D_EMIT(stream, (gdp_recurrence_full_kernel<2, 1>), grid, blk, 0,
                            q.data, k.data, v.data, adec.data, b.data,
                            (const float*)A_log.data, (const float*)dt_bias.data,
                            (float*)state.data, (const int32_t*)cu.data,
                            (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
        if (dv <= 64 && dk <= 128)
            return R2D_EMIT(stream, (gdp_recurrence_full_kernel<8, 4>), grid, blk, 0,
                            q.data, k.data, v.data, adec.data, b.data,
                            (const float*)A_log.data, (const float*)dt_bias.data,
                            (float*)state.data, (const int32_t*)cu.data,
                            (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
        return R2D_EMIT(stream, (gdp_recurrence_full_kernel<16, 4>), grid, blk, 0,
                        q.data, k.data, v.data, adec.data, b.data,
                        (const float*)A_log.data, (const float*)dt_bias.data,
                        (float*)state.data, (const int32_t*)cu.data,
                        (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
    }
    const dim3 grid((unsigned)H, (unsigned)n_seqs, (unsigned)((dv + 3) / 4));
    const dim3 blk(32, 4);
    if (meta.anchor && meta.verify) {
        int rc = RAD_OK;
        if (dk <= 32)
            rc = R2D_EMIT(stream, (gdp_anchor_replay_split_kernel<1>), grid, blk, 0,
                          (float*)state.data, (const int32_t*)cu.data,
                          (const int32_t*)slots.data, acc_ptr, meta);
        else if (dk <= 64)
            rc = R2D_EMIT(stream, (gdp_anchor_replay_split_kernel<2>), grid, blk, 0,
                          (float*)state.data, (const int32_t*)cu.data,
                          (const int32_t*)slots.data, acc_ptr, meta);
        else
            rc = R2D_EMIT(stream, (gdp_anchor_replay_split_kernel<4>), grid, blk, 0,
                          (float*)state.data, (const int32_t*)cu.data,
                          (const int32_t*)slots.data, acc_ptr, meta);
        if (rc != RAD_OK) return rc;
    }
    const bool vec_aligned =
        (((uintptr_t)state.data & 15u) == 0) &&
        ((meta.st0 & 3) == 0) && ((meta.st1 & 3) == 0) && ((meta.st2 & 3) == 0) && (meta.st3 == 1) &&
        (((uintptr_t)q.data & 7u) == 0) && ((meta.qr & 3) == 0) && (meta.qc == 1) &&
        (((uintptr_t)k.data & 7u) == 0) && ((meta.kr & 3) == 0) && (meta.kc == 1);
    if (dk == 128 && vec_aligned && meta.q_bf16 && meta.k_bf16 && meta.v_bf16 && meta.a_bf16 &&
        meta.b_bf16 && meta.o_bf16 && meta.vc == 1 && meta.ac == 1 && meta.bc == 1 && meta.oc == 1)
        return R2D_EMIT(stream, gdp_recurrence_split_bf16_dk128_kernel, grid, blk, 0,
                        (const uint16_t*)q.data, (const uint16_t*)k.data, (const uint16_t*)v.data,
                        (const uint16_t*)adec.data, (const uint16_t*)b.data,
                        (const float*)A_log.data, (const float*)dt_bias.data,
                        (float*)state.data, (const int32_t*)cu.data,
                        (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr,
                        (uint16_t*)o.data, meta);
    if (dk <= 32)
        return R2D_EMIT(stream, (gdp_recurrence_split_kernel<1>), grid, blk, 0,
                        q.data, k.data, v.data, adec.data, b.data,
                        (const float*)A_log.data, (const float*)dt_bias.data,
                        (float*)state.data, (const int32_t*)cu.data,
                        (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
    if (dk <= 64)
        return R2D_EMIT(stream, (gdp_recurrence_split_kernel<2>), grid, blk, 0,
                        q.data, k.data, v.data, adec.data, b.data,
                        (const float*)A_log.data, (const float*)dt_bias.data,
                        (float*)state.data, (const int32_t*)cu.data,
                        (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
    return R2D_EMIT(stream, (gdp_recurrence_split_kernel<4>), grid, blk, 0,
                    q.data, k.data, v.data, adec.data, b.data,
                    (const float*)A_log.data, (const float*)dt_bias.data,
                    (float*)state.data, (const int32_t*)cu.data,
                    (const int32_t*)slots.data, (const int32_t*)pos.data, acc_ptr, o.data, meta);
}

extern "C" int r2d_rad_gdp_rmsnorm_gated(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R2D_NO(RAD_E_INVAL);
    const RadTensor &o = a->t[0], &z = a->t[1], &w = a->t[2], &y = a->t[3];
    const long H = r2d_geti_or(a, "n_heads", 0), D = r2d_geti_or(a, "head_dim", 0);
    const float eps = (float)r2d_getf(a, "eps", 1e-5);
    if (!is_bf16_or_f32(o.dtype) || !is_bf16_or_f32(z.dtype) ||
        !is_bf16_or_f32(w.dtype) || !is_bf16_or_f32(y.dtype))
        return R2D_NO(RAD_E_DTYPE);
    const long N = H * D;
    if (H < 1 || D < 1 || D > 256 || !std::isfinite(eps) || eps <= 0.0f ||
        !o.data || !z.data || !w.data || !y.data ||
        o.rank != 2 || z.rank != 2 || y.rank != 2 || w.rank != 1 ||
        o.shape[0] < 1 || o.shape[0] > 65535 || z.shape[0] != o.shape[0] || y.shape[0] != o.shape[0] ||
        o.shape[1] != N || z.shape[1] != N || y.shape[1] != N || w.shape[0] != N)
        return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((H + 3) / 4), (unsigned)o.shape[0]);
    if (D <= 64)
        return R2D_EMIT(stream, (gdp_rmsnorm_gated_kernel<2>), grid, dim3(128), 0,
                        o.data, z.data, w.data, y.data, (int)H, (int)D, eps,
                        o.stride[0], o.stride[1], z.stride[0], z.stride[1],
                        w.stride[0], y.stride[0], y.stride[1],
                        o.dtype == RAD_BF16 ? 1 : 0, z.dtype == RAD_BF16 ? 1 : 0,
                        w.dtype == RAD_BF16 ? 1 : 0, y.dtype == RAD_BF16 ? 1 : 0);
    return R2D_EMIT(stream, (gdp_rmsnorm_gated_kernel<8>), grid, dim3(128), 0,
                    o.data, z.data, w.data, y.data, (int)H, (int)D, eps,
                    o.stride[0], o.stride[1], z.stride[0], z.stride[1],
                    w.stride[0], y.stride[0], y.stride[1],
                    o.dtype == RAD_BF16 ? 1 : 0, z.dtype == RAD_BF16 ? 1 : 0,
                    w.dtype == RAD_BF16 ? 1 : 0, y.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_quant_fp8_pow2(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return R2D_NO(RAD_E_INVAL);
    RadTensor x = a->t[0];
    const RadTensor &q = a->t[1], &s = a->t[2];
    const long n = r2d_geti_or(a, "n", 0);
    if (!is_bf16_or_f32(x.dtype) || q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    if (n < 1 || !x.data || !q.data || !s.data) return R2D_NO(RAD_E_SHAPE);
    if (x.rank == 2 && x.shape[1] > n && (x.shape[1] % n) == 0 && x.stride[1] == 1 &&
        x.stride[0] == x.shape[1]) {
        x.shape[0] *= x.shape[1] / n;
        x.shape[1] = n;
        x.stride[0] = n;
    }
    if (x.rank != 2 || q.rank != 2 || s.rank != 2 ||
        x.shape[0] < 1 || q.shape[0] != x.shape[0] || s.shape[0] != x.shape[0] ||
        x.shape[1] != n || q.shape[1] != n || s.shape[1] != 1)
        return R2D_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)((x.shape[0] + 3) / 4));
    return R2D_EMIT(stream, quant_fp8_pow2_kernel, grid, dim3(128), 0,
                    x.data, (uint8_t*)q.data, (float*)s.data,
                    (int)x.shape[0], (int)n,
                    x.stride[0], x.stride[1], q.stride[0], q.stride[1], s.stride[0],
                    x.dtype == RAD_BF16 ? 1 : 0);
}

extern "C" int r2d_rad_dsa_index_store(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R2D_NO(RAD_E_INVAL);
    if (r2d_opt(a, 4) || r2d_opt(a, 5) || r2d_opt(a, 6) || r2d_opt(a, 7))
        return R2D_NO(RAD_E_UNSUPPORTED);
    const RadTensor &k = a->t[0], &ks = a->t[1], &sm = a->t[2], &cache = a->t[3];
    if (k.dtype != RAD_F8E4M3 || ks.dtype != RAD_F32 ||
        sm.dtype != RAD_I32 || cache.dtype != RAD_U8)
        return R2D_NO(RAD_E_DTYPE);
    const long M_t = sm.rank >= 1 ? sm.shape[0] : 0;
    const long M_b = (long)r2d_geti_or(a, "M", M_t);
    const long M   = std::min(M_t, M_b);
    const long n   = (long)r2d_geti_or(a, "n", 0);
    const long bs  = (long)r2d_geti_or(a, "block_size", 0);
    if (M_t < 1 || M_b < 1 || M < 1 || n < 4 || (n % 4) != 0 || bs < 1 ||
        !k.data || !ks.data || !sm.data || !cache.data ||
        k.rank != 2 || k.shape[0] < M || k.shape[1] != n || k.stride[1] != 1 || k.stride[0] < n ||
        sm.rank != 1 || sm.shape[0] < M || sm.stride[0] < 1 ||
        cache.rank != 4 || cache.shape[0] < 1 || cache.shape[1] != 1 || cache.shape[2] != bs ||
        cache.shape[3] < n + 4 || (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 ||
        cache.stride[2] < cache.shape[3] || (cache.stride[2] % 4) != 0 ||
        cache.stride[0] < bs * cache.stride[2] || (cache.stride[0] % 4) != 0 ||
        ((uintptr_t)cache.data & 3u) != 0)
        return R2D_NO(RAD_E_SHAPE);
    if (ks.rank == 1) {
        if (ks.shape[0] < M || ks.stride[0] < 1) return R2D_NO(RAD_E_SHAPE);
    } else if (ks.rank == 2) {
        if (ks.shape[0] < M || ks.shape[1] != 1 || ks.stride[0] < 1) return R2D_NO(RAD_E_SHAPE);
    } else {
        return R2D_NO(RAD_E_SHAPE);
    }
    const dim3 grid((unsigned)((M + 3) / 4));
    return R2D_EMIT(stream, dsa_index_store_kernel, grid, dim3(128), 0,
                    (const uint8_t*)k.data, (const float*)ks.data, (const int32_t*)sm.data,
                    (uint8_t*)cache.data, (int)M, (int)n, (int)bs, (long)cache.shape[0],
                    (long)k.stride[0], (long)ks.stride[0], (long)sm.stride[0],
                    (long)cache.stride[0], (long)cache.stride[2]);
}

extern "C" int r2d_rad_dsa_token_score(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 8) return R2D_NO(RAD_E_INVAL);
    RadTensor q = a->t[0], qs = a->t[1];
    const RadTensor &gate = a->t[2], &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = (a->n_t > 8 && a->t[8].data) ? &a->t[8] : nullptr;

    const long n      = (long)r2d_geti_or(a, "n", 0);
    const long h      = (long)r2d_geti_or(a, "heads", 0);
    const long win    = (long)r2d_geti_or(a, "window", -1);
    const long bs     = (long)r2d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r2d_geti_or(a, "seqs", 0);
    const long part   = (long)r2d_geti_or(a, "row_part", -1);
    const long M_t    = out.rank >= 2 ? (long)out.shape[0] : 0;
    const long M_b    = (long)r2d_geti_or(a, "M", M_t);
    const long rows   = std::min(M_t, M_b);
    const long row0   = part > 0 ? part * rows : 0;

    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank = 3;
        q.shape[0] = gate.shape[0];
        q.shape[2] = q.shape[1];
        q.shape[1] = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0] = gate.shape[0];
        qs.shape[1] = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }

    if (q.dtype != RAD_F8E4M3 || qs.dtype != RAD_F32 || gate.dtype != RAD_F32 ||
        cache.dtype != RAD_U8 || bt.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || out.dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    if (cu_part && (part < 0 || cu_part->dtype != RAD_I32)) return R2D_NO(RAD_E_INVAL);
    if (M_t < 1 || M_b < 1 || rows < 1 || rows > 65535 || n < 4 || n > 256 || (n % 4) != 0 ||
        h < 1 || h > 64 || win < 0 || bs < 1 || seqs_p < 1 ||
        !q.data || !qs.data || !gate.data || !cache.data || !bt.data || !pos.data || !cu.data || !out.data ||
        out.rank != 2 || out.shape[0] < rows || out.shape[1] < 1 || out.stride[1] != 1 || out.stride[0] < out.shape[1] ||
        q.rank != 3 || q.shape[0] < row0 + rows || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1] ||
        qs.rank != 2 || qs.shape[0] < row0 + rows || qs.shape[1] != h ||
        qs.stride[1] < 1 || qs.stride[0] < h * qs.stride[1] ||
        gate.rank != 2 || gate.shape[0] < row0 + rows || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1] ||
        pos.rank != 1 || pos.shape[0] < row0 + rows || pos.stride[0] < 1 ||
        cache.rank != 4 || cache.shape[0] < 1 || cache.shape[1] != 1 || cache.shape[2] != bs ||
        cache.shape[3] < n + 4 || (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 ||
        cache.stride[2] < cache.shape[3] || (cache.stride[2] % 4) != 0 ||
        cache.stride[0] < bs * cache.stride[2] || (cache.stride[0] % 4) != 0 ||
        ((uintptr_t)cache.data & 3u) != 0 ||
        bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] ||
        cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1 ||
        out.shape[1] > bt.shape[1] * bs)
        return R2D_NO(RAD_E_SHAPE);
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return R2D_NO(RAD_E_SHAPE);

    if (cu_part) {
        const int rc = R2D_EMIT(stream, dsa_rebase_cu_kernel, dim3(1), dim3(64), 0,
                                (const int32_t*)cu.data, (int32_t*)cu_part->data,
                                (long)cu.stride[0], (long)cu_part->stride[0],
                                (int)cu.shape[0], (int)row0);
        if (rc != RAD_OK) return rc;
    }

    DsaScoreMeta meta{};
    meta.qr = q.stride[0]; meta.qh = q.stride[1];
    meta.qsr = qs.stride[0]; meta.qsc = qs.stride[1];
    meta.gr = gate.stride[0]; meta.gc = gate.stride[1];
    meta.kp = cache.stride[0]; meta.kt = cache.stride[2];
    meta.btr = bt.stride[0]; meta.btc = bt.stride[1];
    meta.cur = cu.stride[0]; meta.pos_s = pos.stride[0];
    meta.op = out.stride[0];
    meta.rows = (int)rows; meta.cols = (int)out.shape[1];
    meta.seqs = (int)bt.shape[0]; meta.pages = (int)cache.shape[0];
    meta.bs = (int)bs; meta.window = (int)win; meta.row0 = (int)row0;
    meta.heads = (int)h; meta.n = (int)n;
    meta.norm = 1.0f / std::sqrt((float)(h * n));

    /* Prefill (>= 16 rows) at NemoChonk's indexer shape takes the tiled kernel. RAD_DSA_SCORE_TILED=0
     * keeps the per-key kernel, for A/B and as an escape hatch. */
    static const bool tiled_ok = [] {
        const char* e = std::getenv("RAD_DSA_SCORE_TILED");
        return !(e && e[0] == '0');
    }();
    /* J181 (V620, 262k cached): tiled wins from 128 rows (1.46-2.06x) and loses below (0.07x at
     * 16-64 rows, where the per-key kernel's early exit is cheaper than the tile set-up). */
    if (tiled_ok && n == kScN && h <= kScH && rows >= 128) {
        const dim3 tgrid((unsigned)((out.shape[1] + kScKeys - 1) / kScKeys),
                         (unsigned)((rows + kScRows - 1) / kScRows));
        return R2D_EMIT(stream, dsa_token_score_tiled_kernel, tgrid, dim3(128), 0,
                        (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                        (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                        (const int32_t*)cu.data, (float*)out.data, meta);
    }

    const uint32_t shmem = (uint32_t)(h * n);
    const dim3 grid((unsigned)((out.shape[1] + 31) / 32), (unsigned)rows);
    return R2D_EMIT(stream, dsa_token_score_kernel, grid, dim3(128), shmem,
                    (const uint8_t*)q.data, (const float*)qs.data, (const float*)gate.data,
                    (const uint8_t*)cache.data, (const int32_t*)bt.data, (const int32_t*)pos.data,
                    (const int32_t*)cu.data, (float*)out.data, meta);
}

extern "C" int r2d_rad_dsa_token_select(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return R2D_NO(RAD_E_INVAL);
    const RadTensor* scores = a->t[0].data ? &a->t[0] : nullptr;
    const RadTensor &bt = a->t[1], &pos = a->t[2], &cu = a->t[3],
                    &slots = a->t[4], &length = a->t[5];
    if ((scores && scores->dtype != RAD_F32) || bt.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || slots.dtype != RAD_I32 || length.dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);

    const long topk   = (long)r2d_geti_or(a, "topk", 0);
    const long win    = (long)r2d_geti_or(a, "window", -1);
    const long bs     = (long)r2d_geti_or(a, "block_size", 0);
    const long seqs_p = (long)r2d_geti_or(a, "seqs", 0);
    const long M_t    = slots.rank >= 2 ? (long)slots.shape[0] : 0;
    const long M_b    = (long)r2d_geti_or(a, "M", M_t);
    const long M      = std::min(M_t, M_b);
    if (M_t < 1 || M_b < 1 || M < 1 || topk < 1 || win < 0 || bs < 1 || seqs_p < 1 ||
        !bt.data || !pos.data || !cu.data || !slots.data || !length.data ||
        bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1] ||
        cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1 ||
        pos.rank != 1 || pos.shape[0] < M || pos.stride[0] < 1 ||
        slots.rank != 2 || slots.shape[0] < M || slots.shape[1] < topk + win ||
        slots.stride[1] != 1 || slots.stride[0] < slots.shape[1] ||
        length.rank != 1 || length.shape[0] < M || length.stride[0] < 1)
        return R2D_NO(RAD_E_SHAPE);
    if (scores && (scores->rank != 2 || scores->shape[0] < M || scores->shape[1] < 1 ||
                   scores->stride[1] != 1 || scores->stride[0] < scores->shape[1]))
        return R2D_NO(RAD_E_SHAPE);

    const int cap = select_lds_cap();
    const int s_cols = scores ? (int)scores->shape[1] : (int)(bt.shape[1] * bs);
    const int max_rem = std::min(s_cols, (int)(bt.shape[1] * bs));
    const int use_cap = (cap > 0 && max_rem <= cap) ? max_rem : 0;
    const uint32_t shmem = (uint32_t)use_cap * (uint32_t)sizeof(uint32_t);
    return R2D_EMIT(stream, dsa_token_select_kernel, dim3((unsigned)M), dim3(kSelThreads), shmem,
                    scores ? (const float*)scores->data : nullptr,
                    (const int32_t*)bt.data, (const int32_t*)pos.data, (const int32_t*)cu.data,
                    (int32_t*)slots.data, (int32_t*)length.data,
                    (int)bt.shape[1], (int)bs, (int)topk, (int)win, (int)bt.shape[0], s_cols,
                    scores ? (long)scores->stride[0] : 0L,
                    (long)bt.stride[0], (long)bt.stride[1], (long)slots.stride[0],
                    (long)pos.stride[0], (long)cu.stride[0], (long)length.stride[0], use_cap);
}

extern "C" int64_t r2d_rad_sparse_mqa_attn_scratch(const RadArgs* a) {
    const long H = r2d_geti_or(a, "n_head", 0);
    const long D = r2d_geti_or(a, "head_dim", 0);
    if (H < 1 || D != 256) return 0;
    /* Enough for up to 64 splits at M=1 (or 64 total blocks across M*H at small M). */
    const long max_partials = std::max<long>(64L * H, 512L);
    return (int64_t)max_partials * kMqaPartStride * (int64_t)sizeof(float);
}

extern "C" int r2d_rad_sparse_mqa_attn(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 5) return R2D_NO(RAD_E_INVAL);
    const RadTensor &q = a->t[0], &kv = a->t[1], &slots = a->t[2], &len = a->t[3], &o = a->t[4];
    const long H       = (long)r2d_geti_or(a, "n_head", 0);
    const long D       = (long)r2d_geti_or(a, "head_dim", 0);
    const long max_sel = (long)r2d_geti_or(a, "max_sel", 0);
    const long bs      = (long)r2d_geti_or(a, "block_size", 0);
    const float scale  = (float)r2d_getf(a, "scale", D > 0 ? 1.0 / std::sqrt((double)D) : 0.0);

    if (!is_bf16_or_f32(q.dtype) || !is_bf16_or_f32(o.dtype) ||
        (kv.dtype != RAD_BF16 && kv.dtype != RAD_F8E4M3) ||
        slots.dtype != RAD_I32 || len.dtype != RAD_I32)
        return R2D_NO(RAD_E_DTYPE);
    for (int i = 0; i < 5; ++i)
        if (!a->t[i].data) return R2D_NO(RAD_E_INVAL);
    const long M = q.shape[0];
    if (H < 1 || D < 1 || D > 512 || max_sel < 1 || bs < 1 || !std::isfinite(scale) || scale <= 0.0f ||
        q.rank != 2 || M < 1 || M > 65535 || q.shape[1] != H * D ||
        o.rank != 2 || o.shape[0] != M || o.shape[1] != H * D ||
        kv.rank != 4 || kv.shape[0] < 1 || kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] < 2 * D ||
        slots.rank != 2 || slots.shape[0] < M || slots.shape[1] < max_sel ||
        len.rank != 1 || len.shape[0] < M)
        return R2D_NO(RAD_E_SHAPE);

    const long max_slots = kv.shape[0] * bs;
    const long n_hblk = (H + 3) / 4;
    const int q_bf16 = q.dtype == RAD_BF16 ? 1 : 0;
    const int o_bf16 = o.dtype == RAD_BF16 ? 1 : 0;
    const bool kv_fp8 = (kv.dtype == RAD_F8E4M3);

    /* Fast path for NemoChonk production shape (D=256, contiguous innermost dims). */
    if (D == 256 && q.stride[1] == 1 && o.stride[1] == 1 &&
        kv.stride[3] == 1 && slots.stride[1] == 1) {
        int n_splits = 1;
        if (a->scratch && a->scratch_bytes > 0 && max_sel >= 128 && M * n_hblk < 64) {
            const long want = (M == 1)
                ? std::min<long>(64, std::max<long>(1, (max_sel + 31) / 32))
                : std::min<long>(32, std::max<long>(1, std::min<long>(64 / (M * n_hblk),
                                                                      (max_sel + 63) / 64)));
            const long bytes_per_split = M * H * kMqaPartStride * (long)sizeof(float);
            const long fit = bytes_per_split > 0 ? (long)(a->scratch_bytes / (size_t)bytes_per_split) : 1;
            n_splits = (int)std::min(want, std::max<long>(1, fit));
        }
        if (n_splits > 1) {
            const dim3 grid((unsigned)n_hblk, (unsigned)M, (unsigned)n_splits);
            const int rc = kv_fp8
                ? R2D_EMIT(stream, (sparse_mqa_d256_kernel<true, true>), grid, dim3(128), 0,
                           q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data,
                           o.data, (float*)a->scratch,
                           (int)H, (int)max_sel, (int)bs, max_slots, scale,
                           q.stride[0], kv.stride[0], kv.stride[2],
                           slots.stride[0], len.stride[0], o.stride[0],
                           q_bf16, o_bf16, n_splits)
                : R2D_EMIT(stream, (sparse_mqa_d256_kernel<false, true>), grid, dim3(128), 0,
                           q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data,
                           o.data, (float*)a->scratch,
                           (int)H, (int)max_sel, (int)bs, max_slots, scale,
                           q.stride[0], kv.stride[0], kv.stride[2],
                           slots.stride[0], len.stride[0], o.stride[0],
                           q_bf16, o_bf16, n_splits);
            if (rc != RAD_OK) return rc;
            return R2D_EMIT(stream, sparse_mqa_reduce_d256_kernel,
                            dim3((unsigned)H, (unsigned)M), dim3(32), 0,
                            (const float*)a->scratch, o.data,
                            (int)H, n_splits, o.stride[0], o_bf16);
        }
        const dim3 grid((unsigned)n_hblk, (unsigned)M);
        return kv_fp8
            ? R2D_EMIT(stream, (sparse_mqa_d256_kernel<true, false>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data,
                       o.data, (float*)nullptr,
                       (int)H, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], kv.stride[0], kv.stride[2],
                       slots.stride[0], len.stride[0], o.stride[0],
                       q_bf16, o_bf16, 1)
            : R2D_EMIT(stream, (sparse_mqa_d256_kernel<false, false>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data,
                       o.data, (float*)nullptr,
                       (int)H, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], kv.stride[0], kv.stride[2],
                       slots.stride[0], len.stride[0], o.stride[0],
                       q_bf16, o_bf16, 1);
    }

    const dim3 grid((unsigned)n_hblk, (unsigned)M);

    if (D <= 64) {
        return kv_fp8
            ? R2D_EMIT(stream, (sparse_mqa_attn_kernel<2, true>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                       (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                       slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                       q_bf16, o_bf16)
            : R2D_EMIT(stream, (sparse_mqa_attn_kernel<2, false>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                       (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                       slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                       q_bf16, o_bf16);
    }
    if (D <= 256) {
        return kv_fp8
            ? R2D_EMIT(stream, (sparse_mqa_attn_kernel<8, true>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                       (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                       slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                       q_bf16, o_bf16)
            : R2D_EMIT(stream, (sparse_mqa_attn_kernel<8, false>), grid, dim3(128), 0,
                       q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                       (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                       q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                       slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                       q_bf16, o_bf16);
    }
    return kv_fp8
        ? R2D_EMIT(stream, (sparse_mqa_attn_kernel<16, true>), grid, dim3(128), 0,
                   q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                   (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                   q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                   slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                   q_bf16, o_bf16)
        : R2D_EMIT(stream, (sparse_mqa_attn_kernel<16, false>), grid, dim3(128), 0,
                   q.data, kv.data, (const int32_t*)slots.data, (const int32_t*)len.data, o.data,
                   (int)H, (int)D, (int)max_sel, (int)bs, max_slots, scale,
                   q.stride[0], q.stride[1], kv.stride[0], kv.stride[2], kv.stride[3],
                   slots.stride[0], slots.stride[1], len.stride[0], o.stride[0], o.stride[1],
                   q_bf16, o_bf16);
}
