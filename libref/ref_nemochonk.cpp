/* ref_nemochonk.cpp -- CPU reference implementations for Mistral 5 / NemoChonk ops:
 *   - clamped_relu2:         y = (max(0, C * tanh(x / C)))^2
 *   - gdp_conv_step:         causal depthwise conv1d (width=4, no bias) + SiLU with rolling state
 *   - gdp_recurrence:        N_H-step Householder Gated DeltaProduct recurrence (FP32 state)
 *   - gdp_rmsnorm_gated:     Mamba2-order gated RMSNorm: RMSNorm(o * SiLU(z), eps) * w
 *   - quant_fp8_pow2:        per-row E4M3 quantization with upward power-of-two scale (no WHT)
 *   - sparse_mqa_attn:       NoPE Sparse MQA (H_kv=1) over selected physical token slots
 *   - wide_res_init:         broadcast [M, n] -> [M, streams * n] FP32 wide residual streams
 *   - wide_res_read_rmsnorm: sigmoid-weighted sum of streams + RMSNorm
 *   - wide_res_write:        in-place wide residual update with retention discount and write scale
 */
#include "ref_common.h"
#include "ref_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace ref;

namespace {

static inline float nc_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float nc_silu(float x) {
    return x * nc_sigmoid(x);
}

static inline float nc_softplus(float x) {
    return x > 20.0f ? x : std::log1p(std::exp(x));
}

}  /* namespace */

/* -------------------------------------------------------------------------- clamped_relu2 */
int ref_clamped_relu2(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &y = a->t[1];
    const int64_t n = p_int(a, "n", 0);
    const float C = p_f32(a, "clamp_scale", 16.0f);
    if (n < 1 || !std::isfinite(C) || C <= 0.0f || !x.data || !y.data) return RAD_E_SHAPE;
    if (x.rank != 2 || y.rank != 2 || x.shape[0] < 1 || x.shape[0] != y.shape[0] ||
        x.shape[1] != n || y.shape[1] != n)
        return RAD_E_SHAPE;
    const float invC = 1.0f / C;
    const int64_t M = x.shape[0];
    REF_PAR_FOR(M * n)
    for (int64_t r = 0; r < M; ++r) {
        const int64_t xb = rowoff(&x, r, n), xs = laststride(&x);
        const int64_t yb = rowoff(&y, r, n), ys = laststride(&y);
        for (int64_t c = 0; c < n; ++c) {
            const float v = ldt(&x, xb + c * xs);
            const float cl = C * std::tanh(v * invC);
            const float pos = cl > 0.0f ? cl : 0.0f;
            stt(&y, yb + c * ys, pos * pos);
        }
    }
    return RAD_OK;
}

/* -------------------------------------------------------------------------- gdp_conv_step */
int ref_gdp_conv_step(const RadArgs* a, RadStream) {
    if (!have(a, 7)) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &w = a->t[1], &state = a->t[2];
    const RadTensor &cu = a->t[3], &slots = a->t[4], &pos = a->t[5], &y = a->t[6];
    const int64_t C = p_int(a, "channels", 0);
    const int64_t width = p_int(a, "width", 4);
    if (C < 1 || width < 2 || width > 16 || !x.data || !w.data || !state.data ||
        !cu.data || !slots.data || !pos.data || !y.data)
        return RAD_E_SHAPE;
    if (x.rank != 2 || y.rank != 2 || x.shape[0] < 1 || x.shape[0] != y.shape[0] ||
        x.shape[1] != C || y.shape[1] != C)
        return RAD_E_SHAPE;
    if (w.rank != 2 || w.shape[0] != C || w.shape[1] != width) return RAD_E_SHAPE;
    const int64_t hist_len = width - 1;
    if (state.rank != 3 || state.shape[0] < 1 || state.shape[1] != C || state.shape[2] != hist_len)
        return RAD_E_SHAPE;
    if (cu.rank != 1 || cu.shape[0] < 2 || (slots.rank != 1 && slots.rank != 2) ||
        slots.shape[0] < cu.shape[0] - 1 || pos.rank != 1 || pos.shape[0] < x.shape[0])
        return RAD_E_SHAPE;

    const int64_t n_seqs = cu.shape[0] - 1;
    const int64_t n_slots = state.shape[0];
    const int64_t s0 = state.stride[0], s1 = state.stride[1], s2 = state.stride[2];
    const int64_t w0 = w.stride[0], w1 = w.stride[1];
    const int64_t x0 = rowoff(&x, 1, C), x1 = laststride(&x);
    const int64_t y0 = rowoff(&y, 1, C), y1 = laststride(&y);

    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t t0 = cu_at(&cu, s);
        const int64_t t1 = cu_at(&cu, s + 1);
        if (t1 <= t0) continue;
        const int64_t slot = ld_int(slots.dtype, slots.data, s * slots.stride[0]);
        if (slot < 0 || slot >= n_slots) continue;

        REF_PAR_FOR((t1 - t0) * C)
        for (int64_t c = 0; c < C; ++c) {
            float hist[16] = {};
            float wt[16] = {};
            for (int64_t k = 0; k < width; ++k) wt[k] = ldt(&w, c * w0 + k * w1);
            for (int64_t k = 0; k < hist_len; ++k)
                hist[k] = ldt(&state, slot * s0 + c * s1 + k * s2);

            for (int64_t t = t0; t < t1; ++t) {
                const int64_t p = ld_int(pos.dtype, pos.data, t * pos.stride[0]);
                if (p == 0) {
                    for (int64_t k = 0; k < hist_len; ++k) hist[k] = 0.0f;
                }
                const float cur = ldt(&x, t * x0 + c * x1);
                float acc = 0.0f;
                for (int64_t k = 0; k < hist_len; ++k) acc += hist[k] * wt[k];
                acc += cur * wt[width - 1];
                stt(&y, t * y0 + c * y1, nc_silu(acc));
                for (int64_t k = 0; k + 1 < hist_len; ++k) hist[k] = hist[k + 1];
                hist[hist_len - 1] = cur;
            }
            for (int64_t k = 0; k < hist_len; ++k)
                stt(&state, slot * s0 + c * s1 + k * s2, hist[k]);
        }
    }
    return RAD_OK;
}

/* -------------------------------------------------------------------------- gdp_recurrence */
int ref_gdp_recurrence(const RadArgs* a, RadStream) {
    if (!have(a, 12)) return RAD_E_INVAL;
    const RadTensor &q = a->t[0], &k = a->t[1], &v = a->t[2], &adec = a->t[3], &b = a->t[4];
    const RadTensor &A_log = a->t[5], &dt_bias = a->t[6], &state = a->t[7];
    const RadTensor &cu = a->t[8], &slots = a->t[9], &pos = a->t[10], &o = a->t[11];

    const int64_t H = p_int(a, "n_heads", 0);
    const int64_t dk = p_int(a, "k_dim", 0);
    const int64_t dv = p_int(a, "v_dim", 0);
    const int64_t nh = p_int(a, "num_householder", 3);
    const bool has_lb = p_int(a, "has_lower_bound", 0) != 0;
    const float lb = p_f32(a, "lower_bound", -20.0f);
    const char* sf = p_str(a, "state_form", "per_candidate");
    const bool anchor = sf && std::strcmp(sf, "anchor") == 0;
    if (!anchor && sf && std::strcmp(sf, "per_candidate") != 0) return RAD_E_INVAL;

    if (H < 1 || dk < 1 || dv < 1 || nh < 1 || nh > 8) return RAD_E_SHAPE;
    for (int i = 0; i < 12; ++i) if (!a->t[i].data) return RAD_E_INVAL;
    const int64_t M = q.shape[0];
    if (M < 1 || q.rank != 2 || q.shape[1] != H * dk ||
        k.rank != 2 || k.shape[0] != M || k.shape[1] != H * nh * dk ||
        v.rank != 2 || v.shape[0] != M || v.shape[1] != H * nh * dv ||
        adec.rank != 2 || adec.shape[0] != M || adec.shape[1] != H ||
        b.rank != 2 || b.shape[0] != M || b.shape[1] != H * nh ||
        A_log.rank != 1 || A_log.shape[0] != H ||
        dt_bias.rank != 1 || dt_bias.shape[0] != H ||
        state.rank != 4 || state.shape[0] < 1 || state.shape[1] != H ||
        state.shape[2] != dv || state.shape[3] != dk || state.dtype != RAD_F32 ||
        cu.rank != 1 || cu.shape[0] < 2 || (slots.rank != 1 && slots.rank != 2) ||
        slots.shape[0] < cu.shape[0] - 1 || pos.rank != 1 || pos.shape[0] < M ||
        o.rank != 2 || o.shape[0] != M || o.shape[1] != H * dv)
        return RAD_E_SHAPE;

    const int64_t n_seqs = cu.shape[0] - 1;
    const int64_t n_slots = state.shape[0];
    const RadTensor* acc_t = (a->n_t >= 13 && a->t[12].data) ? &a->t[12] : nullptr;
    if (acc_t && (acc_t->dtype != RAD_I32 || numel(acc_t) < n_seqs)) return RAD_E_SHAPE;
    const int64_t pitch = (slots.rank == 2) ? slots.shape[1] : 1;
    const int64_t sl_c  = (slots.rank == 2) ? slots.stride[1] : 0;
    const bool verify   = (acc_t != nullptr) && (pitch > 1);
    const int64_t fstep = dk + dv + 1;
    const int64_t fstr  = 1 + nh * fstep;
    const int64_t tmax  = anchor ? std::min<int64_t>(32, (dv * dk - 1) / fstr) : 0;
    if (anchor && (pitch < 2 || tmax < 1)) return RAD_E_SHAPE;
    const float q_scale = 1.0f / std::sqrt((float)dk);
    constexpr float kL2Eps = 1e-6f;

    const int64_t st0 = state.stride[0], st1 = state.stride[1],
                  st2 = state.stride[2], st3 = state.stride[3];

    if (anchor) {
        for (int64_t s = 0; s < n_seqs; ++s) {
            const int64_t t0 = cu_at(&cu, s);
            const int64_t t1 = cu_at(&cu, s + 1);
            if (t0 < 0 || t1 < t0 || t1 > M) return RAD_E_SHAPE;
            const int64_t a_slot = ld_int(slots.dtype, slots.data, s * slots.stride[0]);
            const int64_t b_slot = ld_int(slots.dtype, slots.data,
                                          s * slots.stride[0] + (pitch / 2) * sl_c);
            if (a_slot >= n_slots || b_slot >= n_slots) return RAD_E_SHAPE;
            if (a_slot >= 0 && (b_slot < 0 || b_slot == a_slot)) return RAD_E_SHAPE;
            if (verify && a_slot >= 0) {
                const int64_t na = ld_int(acc_t->dtype, acc_t->data, offlin(acc_t, s));
                if (na < 1 || na > tmax || (t1 - t0) > tmax) return RAD_E_SHAPE;
                for (int64_t h = 0; h < H; ++h) {
                    const float cnt = ((const float*)state.data)[b_slot * st0 + h * st1];
                    if (!std::isfinite(cnt) || cnt < 0.0f || cnt > (float)tmax ||
                        cnt != std::floor(cnt) || (cnt > 0.0f && na > (int64_t)cnt))
                        return RAD_E_SHAPE;
                }
            }
        }
    }

    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t t0 = cu_at(&cu, s);
        const int64_t t1 = cu_at(&cu, s + 1);
        if (t1 <= t0) continue;
        int64_t na = verify ? ld_int(acc_t->dtype, acc_t->data, offlin(acc_t, s)) : 1;
        if (na < 1) na = 1;
        if (!anchor && na > pitch) na = pitch;
        const int64_t read_slot = ld_int(slots.dtype, slots.data,
                                         s * slots.stride[0] + ((!anchor && verify) ? (na - 1) * sl_c : 0));
        const int64_t scratch_slot = anchor
            ? ld_int(slots.dtype, slots.data, s * slots.stride[0] + (pitch / 2) * sl_c)
            : -1;
        if (read_slot < 0 || read_slot >= n_slots) continue;

        REF_PAR_FOR(H * (t1 - t0) * dv * dk)
        for (int64_t h = 0; h < H; ++h) {
            const float a_exp = std::exp(ldt(&A_log, h * A_log.stride[0]));
            const float dt_b = ldt(&dt_bias, h * dt_bias.stride[0]);
            std::vector<float> S((size_t)(dv * dk));
            std::vector<float> kh((size_t)dk), qh((size_t)dk);
            auto factor_at = [&](int64_t idx) -> float& {
                return ((float*)state.data)[scratch_slot * st0 + h * st1 +
                                            (idx / dk) * st2 + (idx % dk) * st3];
            };

            for (int64_t vi = 0; vi < dv; ++vi)
                for (int64_t ki = 0; ki < dk; ++ki)
                    S[(size_t)(vi * dk + ki)] =
                        ((const float*)state.data)[read_slot * st0 + h * st1 + vi * st2 + ki * st3];

            if (anchor && verify) {
                const int64_t cnt = (int64_t)factor_at(0);
                const int64_t n_rep = cnt > 0 ? std::min<int64_t>(na, cnt) : 0;
                for (int64_t r = 0; r < n_rep; ++r) {
                    const int64_t f = 1 + r * fstr;
                    const float dec = factor_at(f);
                    if (dec < 0.0f) std::fill(S.begin(), S.end(), 0.0f);
                    else for (float& sv : S) sv *= dec;
                    for (int64_t j = 0; j < nh; ++j) {
                        const int64_t fj = f + 1 + j * fstep;
                        for (int64_t ki = 0; ki < dk; ++ki) kh[(size_t)ki] = factor_at(fj + ki);
                        const float beta = factor_at(fj + dk + dv);
                        for (int64_t vi = 0; vi < dv; ++vi) {
                            float* row = S.data() + vi * dk;
                            float sk = 0.0f;
                            for (int64_t ki = 0; ki < dk; ++ki) sk += row[ki] * kh[(size_t)ki];
                            const float vv = factor_at(fj + dk + vi);
                            const float delta = beta * (vv - sk);
                            for (int64_t ki = 0; ki < dk; ++ki) row[ki] += delta * kh[(size_t)ki];
                        }
                    }
                }
                for (int64_t vi = 0; vi < dv; ++vi)
                    for (int64_t ki = 0; ki < dk; ++ki)
                        ((float*)state.data)[read_slot * st0 + h * st1 + vi * st2 + ki * st3] =
                            S[(size_t)(vi * dk + ki)];
            }

            for (int64_t t = t0; t < t1; ++t) {
                const int64_t p = ld_int(pos.dtype, pos.data, t * pos.stride[0]);
                if (p == 0) std::fill(S.begin(), S.end(), 0.0f);

                /* Decay applied once on step j = 0 (gdp.py:130-137). */
                const float av = ldt(&adec, rowoff(&adec, t, H) + h * laststride(&adec));
                float g = -a_exp * nc_softplus(av + dt_b);
                if (has_lb && g < lb) g = lb;
                const float decay = std::exp(g);
                for (float& sv : S) sv *= decay;

                const int64_t rec_base = (anchor && verify) ? (1 + (t - t0) * fstr) : 0;
                if (anchor && verify) factor_at(rec_base) = (p == 0) ? -1.0f : decay;

                /* N_H sequential Householder rank-1 updates. */
                for (int64_t j = 0; j < nh; ++j) {
                    const int64_t kb = rowoff(&k, t, H * nh * dk) +
                                       ((h * nh + j) * dk) * laststride(&k);
                    float kn2 = 0.0f;
                    for (int64_t ki = 0; ki < dk; ++ki) {
                        const float kv = ldt(&k, kb + ki * laststride(&k));
                        kh[(size_t)ki] = kv;
                        kn2 += kv * kv;
                    }
                    const float kinv = 1.0f / std::sqrt(kn2 + kL2Eps);
                    for (int64_t ki = 0; ki < dk; ++ki) kh[(size_t)ki] *= kinv;

                    const float bv = ldt(&b, rowoff(&b, t, H * nh) + (h * nh + j) * laststride(&b));
                    const float beta = nc_sigmoid(bv);
                    const int64_t vb = rowoff(&v, t, H * nh * dv) +
                                       ((h * nh + j) * dv) * laststride(&v);

                    const int64_t fj = (anchor && verify) ? (rec_base + 1 + j * fstep) : 0;
                    if (anchor && verify) {
                        for (int64_t ki = 0; ki < dk; ++ki) factor_at(fj + ki) = kh[(size_t)ki];
                        factor_at(fj + dk + dv) = beta;
                    }

                    for (int64_t vi = 0; vi < dv; ++vi) {
                        float* row = S.data() + vi * dk;
                        float sk = 0.0f;
                        for (int64_t ki = 0; ki < dk; ++ki) sk += row[ki] * kh[(size_t)ki];
                        const float vv = ldt(&v, vb + vi * laststride(&v));
                        if (anchor && verify) factor_at(fj + dk + vi) = vv;
                        const float delta = beta * (vv - sk);
                        for (int64_t ki = 0; ki < dk; ++ki) row[ki] += delta * kh[(size_t)ki];
                    }
                }

                /* Output readout o = S @ q_hat. */
                const int64_t qb = rowoff(&q, t, H * dk) + (h * dk) * laststride(&q);
                float qn2 = 0.0f;
                for (int64_t ki = 0; ki < dk; ++ki) {
                    const float qv = ldt(&q, qb + ki * laststride(&q));
                    qh[(size_t)ki] = qv;
                    qn2 += qv * qv;
                }
                const float qinv = q_scale / std::sqrt(qn2 + kL2Eps);
                for (int64_t ki = 0; ki < dk; ++ki) qh[(size_t)ki] *= qinv;

                const int64_t ob = rowoff(&o, t, H * dv) + (h * dv) * laststride(&o);
                for (int64_t vi = 0; vi < dv; ++vi) {
                    const float* row = S.data() + vi * dk;
                    float acc = 0.0f;
                    for (int64_t ki = 0; ki < dk; ++ki) acc += row[ki] * qh[(size_t)ki];
                    stt(&o, ob + vi * laststride(&o), acc);
                }

                if (!anchor && verify) {
                    const int64_t step_i = t - t0;
                    if (step_i < pitch) {
                        const int64_t w_slot =
                            ld_int(slots.dtype, slots.data, s * slots.stride[0] + step_i * sl_c);
                        if (w_slot >= 0 && w_slot < n_slots) {
                            for (int64_t vi = 0; vi < dv; ++vi)
                                for (int64_t ki = 0; ki < dk; ++ki)
                                    ((float*)state.data)[w_slot * st0 + h * st1 + vi * st2 + ki * st3] =
                                        S[(size_t)(vi * dk + ki)];
                        }
                    }
                }
            }

            if (!verify) {
                for (int64_t vi = 0; vi < dv; ++vi)
                    for (int64_t ki = 0; ki < dk; ++ki)
                        ((float*)state.data)[read_slot * st0 + h * st1 + vi * st2 + ki * st3] =
                            S[(size_t)(vi * dk + ki)];
                if (anchor) factor_at(0) = 0.0f;
            } else if (anchor) {
                factor_at(0) = (float)(t1 - t0);
            }
        }
    }
    return RAD_OK;
}

/* -------------------------------------------------------------------------- gdp_rmsnorm_gated */
int ref_gdp_rmsnorm_gated(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor &o = a->t[0], &z = a->t[1], &w = a->t[2], &y = a->t[3];
    const int64_t H = p_int(a, "n_heads", 0);
    const int64_t D = p_int(a, "head_dim", 0);
    const float eps = p_f32(a, "eps", 1e-5f);
    if (H < 1 || D < 1 || !std::isfinite(eps) || eps <= 0.0f ||
        !o.data || !z.data || !w.data || !y.data)
        return RAD_E_SHAPE;
    const int64_t N = H * D;
    if (o.rank != 2 || z.rank != 2 || y.rank != 2 || w.rank != 1 ||
        o.shape[0] < 1 || z.shape[0] != o.shape[0] || y.shape[0] != o.shape[0] ||
        o.shape[1] != N || z.shape[1] != N || y.shape[1] != N || w.shape[0] != N)
        return RAD_E_SHAPE;

    const int64_t M = o.shape[0];
    REF_PAR_FOR(M * N)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t ob = rowoff(&o, m, N), os = laststride(&o);
        const int64_t zb = rowoff(&z, m, N), zs = laststride(&z);
        const int64_t yb = rowoff(&y, m, N), ys = laststride(&y);
        const int64_t ws = laststride(&w);
        for (int64_t h = 0; h < H; ++h) {
            const int64_t off = h * D;
            float ss = 0.0f;
            std::vector<float> gated((size_t)D);
            for (int64_t d = 0; d < D; ++d) {
                const float g = ldt(&o, ob + (off + d) * os) *
                                nc_silu(ldt(&z, zb + (off + d) * zs));
                gated[(size_t)d] = g;
                ss += g * g;
            }
            const float inv = 1.0f / std::sqrt(ss / (float)D + eps);
            for (int64_t d = 0; d < D; ++d) {
                const float wv = ldt(&w, (off + d) * ws);
                stt(&y, yb + (off + d) * ys, gated[(size_t)d] * inv * wv);
            }
        }
    }
    return RAD_OK;
}

/* -------------------------------------------------------------------------- quant_fp8_pow2 */
int ref_quant_fp8_pow2(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
    RadTensor x = a->t[0];
    const RadTensor &q = a->t[1], &s = a->t[2];
    const int64_t n = p_int(a, "n", 0);
    if (n < 1 || !x.data || !q.data || !s.data) return RAD_E_SHAPE;
    if (x.rank == 2 && x.shape[1] > n && (x.shape[1] % n) == 0 && x.stride[1] == 1 &&
        x.stride[0] == x.shape[1]) {
        x.shape[0] *= x.shape[1] / n;
        x.shape[1] = n;
        x.stride[0] = n;
    }
    if (x.rank != 2 || q.rank != 2 || s.rank != 2 ||
        x.shape[0] < 1 || q.shape[0] != x.shape[0] || s.shape[0] != x.shape[0] ||
        x.shape[1] != n || q.shape[1] != n || s.shape[1] != 1)
        return RAD_E_SHAPE;
    if (q.dtype != RAD_F8E4M3 || s.dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t M = x.shape[0];
    REF_PAR_FOR(M * n)
    for (int64_t r = 0; r < M; ++r) {
        float am = 0.0f;
        for (int64_t d = 0; d < n; ++d) {
            const float m = std::fabs(ldt(&x, r * x.stride[0] + d * x.stride[1]));
            if (m > am) am = m;
        }
        float sc = 0.0f;
        float inv = 0.0f;
        if (am > 0.0f) {
            if (std::isfinite(am)) {
                int exponent = 0;
                const float frac = std::frexp(am * (1.0f / 448.0f), &exponent);
                sc = std::ldexp(1.0f, exponent - (frac == 0.5f));
                inv = 1.0f / sc;
            } else {
                sc = am;
                inv = 0.0f;
            }
        }
        stt(&s, r * s.stride[0], sc);
        for (int64_t d = 0; d < n; ++d) {
            const float raw = ldt(&x, r * x.stride[0] + d * x.stride[1]);
            float v = (am > 0.0f) ? (raw * inv) : (std::isnan(raw) ? raw : 0.0f);
            if (std::isnan(v)) v = std::fabs(v);
            else if (v > 448.0f) v = 448.0f;
            else if (v < -448.0f) v = -448.0f;
            stt(&q, r * q.stride[0] + d * q.stride[1], v);
        }
    }
    return RAD_OK;
}

/* -------------------------------------------------------------------------- sparse_mqa_attn */
int ref_sparse_mqa_attn(const RadArgs* a, RadStream) {
    if (!have(a, 5)) return RAD_E_INVAL;
    const RadTensor &q = a->t[0], &kv = a->t[1];
    const RadTensor &slots = a->t[2], &len = a->t[3], &o = a->t[4];

    const int64_t H = p_int(a, "n_head", 0);
    const int64_t D = p_int(a, "head_dim", 0);
    const int64_t max_sel = p_int(a, "max_sel", 0);
    const int64_t bs = p_int(a, "block_size", 0);
    const float scale = p_f32(a, "scale", D > 0 ? 1.0f / std::sqrt((float)D) : 0.0f);

    if (H < 1 || D < 1 || max_sel < 1 || bs < 1 || !std::isfinite(scale) || scale <= 0.0f)
        return RAD_E_SHAPE;
    for (int i = 0; i < 5; ++i) if (!a->t[i].data) return RAD_E_INVAL;

    const int64_t M = q.shape[0];
    if (q.rank != 2 || q.shape[0] < 1 || q.shape[1] != H * D ||
        o.rank != 2 || o.shape[0] != M || o.shape[1] != H * D ||
        kv.rank != 4 || kv.shape[1] != 1 || kv.shape[2] != bs || kv.shape[3] < 2 * D ||
        slots.rank != 2 || slots.shape[0] < M || slots.shape[1] < max_sel ||
        len.rank != 1 || len.shape[0] < M)
        return RAD_E_SHAPE;
    if (slots.dtype != RAD_I32 || len.dtype != RAD_I32) return RAD_E_DTYPE;

    const int64_t n_pages = kv.shape[0];
    const int64_t kp0 = kv.stride[0], kp2 = kv.stride[2], kp3 = kv.stride[3];

    REF_PAR_FOR(M * H * 64)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t cnt = std::min<int64_t>(max_sel,
            std::max<int64_t>(0, ld_int(RAD_I32, len.data, m * len.stride[0])));
        const int32_t* srow = (const int32_t*)slots.data + m * slots.stride[0];
        const int64_t qb0 = rowoff(&q, m, H * D), qs = laststride(&q);
        const int64_t ob0 = rowoff(&o, m, H * D), os = laststride(&o);

        for (int64_t h = 0; h < H; ++h) {
            std::vector<float> qv((size_t)D), acc((size_t)D, 0.0f);
            for (int64_t d = 0; d < D; ++d) qv[(size_t)d] = ldt(&q, qb0 + (h * D + d) * qs);

            float max_s = -INFINITY;
            float denom = 0.0f;

            for (int64_t i = 0; i < cnt; ++i) {
                const int64_t sl = srow[i * slots.stride[1]];
                if (sl < 0 || sl >= n_pages * bs) continue;
                const int64_t pg = sl / bs, off = sl % bs;
                const int64_t ko = pg * kp0 + off * kp2;
                const int64_t vo = ko + D * kp3;

                float dot = 0.0f;
                for (int64_t d = 0; d < D; ++d) dot += qv[(size_t)d] * ldt(&kv, ko + d * kp3);
                const float sc = dot * scale;

                if (sc > max_s) {
                    const float corr = std::isfinite(max_s) ? std::exp(max_s - sc) : 0.0f;
                    denom = denom * corr + 1.0f;
                    for (int64_t d = 0; d < D; ++d)
                        acc[(size_t)d] = acc[(size_t)d] * corr + ldt(&kv, vo + d * kp3);
                    max_s = sc;
                } else {
                    const float p = std::exp(sc - max_s);
                    denom += p;
                    for (int64_t d = 0; d < D; ++d)
                        acc[(size_t)d] += p * ldt(&kv, vo + d * kp3);
                }
            }

            const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
            for (int64_t d = 0; d < D; ++d)
                stt(&o, ob0 + (h * D + d) * os, acc[(size_t)d] * inv);
        }
    }
    return RAD_OK;
}

/* -------------------------------------------------------------------------- wide_res_init */
int ref_wide_res_init(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor &x = a->t[0], &r = a->t[1];
    const int64_t n = p_int(a, "n", 0);
    const int64_t S = p_int(a, "streams", 3);
    if (n < 1 || S < 1 || S > 8 || !x.data || !r.data) return RAD_E_SHAPE;
    if (x.rank != 2 || r.rank != 2 || x.shape[0] < 1 || r.shape[0] != x.shape[0] ||
        x.shape[1] != n || r.shape[1] != S * n)
        return RAD_E_SHAPE;
    const int64_t M = x.shape[0];
    REF_PAR_FOR(M * S * n)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t xb = rowoff(&x, m, n), xs = laststride(&x);
        const int64_t rb = rowoff(&r, m, S * n), rs = laststride(&r);
        for (int64_t d = 0; d < n; ++d) {
            const float v = ldt(&x, xb + d * xs);
            for (int64_t s = 0; s < S; ++s) stt(&r, rb + (s * n + d) * rs, v);
        }
    }
    return RAD_OK;
}

/* -------------------------------------------------------------------------- wide_res_read_rmsnorm */
int ref_wide_res_read_rmsnorm(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor &r = a->t[0], &rl = a->t[1], &nw = a->t[2], &y = a->t[3];
    const int64_t n = p_int(a, "n", 0);
    const int64_t S = p_int(a, "streams", 3);
    const float eps = p_f32(a, "eps", 1e-5f);
    if (n < 1 || S < 1 || S > 8 || !std::isfinite(eps) || eps <= 0.0f ||
        !r.data || !rl.data || !nw.data || !y.data)
        return RAD_E_SHAPE;
    if (r.rank != 2 || y.rank != 2 || rl.rank != 1 || nw.rank != 1 ||
        r.shape[0] < 1 || y.shape[0] != r.shape[0] || r.shape[1] != S * n ||
        y.shape[1] != n || rl.shape[0] != S || nw.shape[0] != n)
        return RAD_E_SHAPE;

    float f[8];
    for (int64_t s = 0; s < S; ++s) f[s] = nc_sigmoid(ldt(&rl, s * rl.stride[0]));

    const int64_t M = r.shape[0];
    REF_PAR_FOR(M * n)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t rb = rowoff(&r, m, S * n), rs = laststride(&r);
        const int64_t yb = rowoff(&y, m, n), ys = laststride(&y);
        const int64_t ws = laststride(&nw);
        std::vector<float> h((size_t)n);
        float ss = 0.0f;
        for (int64_t d = 0; d < n; ++d) {
            float acc = 0.0f;
            for (int64_t s = 0; s < S; ++s) acc += f[s] * ldt(&r, rb + (s * n + d) * rs);
            h[(size_t)d] = acc;
            ss += acc * acc;
        }
        const float inv = 1.0f / std::sqrt(ss / (float)n + eps);
        for (int64_t d = 0; d < n; ++d)
            stt(&y, yb + d * ys, h[(size_t)d] * inv * ldt(&nw, d * ws));
    }
    return RAD_OK;
}

/* -------------------------------------------------------------------------- wide_res_write */
int ref_wide_res_write(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor &r = a->t[0], &u = a->t[1], &wl = a->t[2], &ret = a->t[3];
    const int64_t n = p_int(a, "n", 0);
    const int64_t S = p_int(a, "streams", 3);
    const float max_forget = p_f32(a, "max_forget", 0.1f);
    if (n < 1 || S < 1 || S > 8 || !std::isfinite(max_forget) ||
        !r.data || !u.data || !wl.data || !ret.data)
        return RAD_E_SHAPE;
    if (r.rank != 2 || u.rank != 2 || wl.rank != 1 || ret.rank != 1 ||
        r.shape[0] < 1 || u.shape[0] != r.shape[0] || r.shape[1] != S * n ||
        u.shape[1] != n || wl.shape[0] != S || ret.shape[0] != S)
        return RAD_E_SHAPE;

    float w[8], rho[8];
    for (int64_t s = 0; s < S; ++s) {
        w[s]   = 2.0f * nc_sigmoid(ldt(&wl, s * wl.stride[0]));
        rho[s] = 1.0f - max_forget * nc_sigmoid(-ldt(&ret, s * ret.stride[0]));
    }

    const int64_t M = r.shape[0];
    REF_PAR_FOR(M * S * n)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t rb = rowoff(&r, m, S * n), rs = laststride(&r);
        const int64_t ub = rowoff(&u, m, n), us = laststride(&u);
        for (int64_t d = 0; d < n; ++d) {
            const float uv = ldt(&u, ub + d * us);
            for (int64_t s = 0; s < S; ++s) {
                const int64_t idx = rb + (s * n + d) * rs;
                stt(&r, idx, rho[s] * ldt(&r, idx) + w[s] * uv);
            }
        }
    }
    return RAD_OK;
}
