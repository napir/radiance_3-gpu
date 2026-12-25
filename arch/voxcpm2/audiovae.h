/* audiovae.h -- VoxCPM2 AudioVAE V2 (causal 16 kHz encoder + causal 48 kHz super-resolution
 * decoder), in f32 to match OpenBMB/VoxCPM's reference inference.
 *
 * Decoder (6.25 Hz patches -> 48 kHz mono, 4 latents/patch x 1920 samples/latent = 7680 samples):
 *   model.0: depthwise WNCausalConv1d(64, 64, k=7)
 *   model.1: WNCausalConv1d(64, 2048, k=1)
 *   model.2..7: 6 stages of rates {8, 6, 5, 2, 2, 2}, channels 2048 -> 1024 -> ... -> 32:
 *     - SampleRateConditionLayer (bucket 3 = 48 kHz constant scale/bias)
 *     - Snake1d -> WNCausalTransposeConv1d(cin, cout, k=2*s, stride=s, pad=0)
 *     - 3x CausalResidualUnit (Snake1d -> depthwise k=7 dil={1,3,9} -> Snake1d -> pointwise k=1 + res)
 *   model.8: Snake1d(32)
 *   model.9: WNCausalConv1d(32, 1, k=7, act="tanh")
 *
 * Encoder (16 kHz mono -> 6.25 Hz patches, 2560 samples/patch = 4 latents x 640 hop):
 *   block.0: WNCausalConv1d(1, 128, k=7)
 *   block.1..4: 4 stages of rates {2, 5, 8, 8}, channels 128 -> 256 -> 512 -> 1024 -> 2048:
 *     - 3x CausalResidualUnit (depthwise k=7 dil={1,3,9} + pointwise k=1 + res)
 *     - Snake1d -> strided WNCausalConv1d(cin, cout, k=2*s, stride=s)
 *   fc_mu: WNCausalConv1d(2048, 64, k=3)
 */
#pragma once

#include <arch/rad_arch.h>

#include <cstdio>
#include <cstring>

namespace voxcpm2 {

using namespace rad::arch;

constexpr int64_t kVaeLatent = 64;
constexpr int64_t kVaeDecStages = 6;
constexpr int64_t kVaeEncStages = 4;
static constexpr int64_t kVaeDecRates[kVaeDecStages] = { 8, 6, 5, 2, 2, 2 };
static constexpr int64_t kVaeEncRates[kVaeEncStages] = { 2, 5, 8, 8 };
static constexpr int64_t kVaeDils[3] = { 1, 3, 9 };

struct VaeConv {
    rad_weight w = 0, b = 0;
    rad_op     op = 0;
};

struct VaeRes {
    rad_weight a1 = 0, a2 = 0;
    rad_op     op_s1 = 0, op_s2 = 0;
    VaeConv    dw{}, pw{};
};

struct VaeDecStage {
    int64_t    cin = 0, cout = 0, stride = 1;
    rad_weight sr_s = 0, sr_b = 0, a = 0, wt = 0, bt = 0;
    rad_op     op_srs = 0, op_srb = 0, op_s = 0, op_t = 0;
    VaeRes     res[3]{};
};

struct VaeEncStage {
    int64_t    cin = 0, cout = 0, stride = 1;
    VaeRes     res[3]{};
    rad_weight a = 0;
    rad_op     op_s = 0;
    VaeConv    down{};
};

struct AudioVaeDec {
    int64_t     max_lat = 0;
    VaeConv     in_dw{}, in_pw{}, fin{};
    rad_weight  fin_a = 0;
    rad_op      op_fin_s = 0, op_cast_in = 0, op_crop = 0;
    VaeDecStage st[kVaeDecStages]{};
    rad_op      op_cu[kVaeDecStages + 1]{};
    rad_buf     b_cu[kVaeDecStages + 1]{};
    rad_buf     b_lat = 0, b_dw = 0;
    /* Per-stage f32 planes: x[s] holds stage s input (s=0: [max_lat, 2048], s=6: [max_lat*1920, 32]);
     * t0/t1 hold residual intermediates at stage s+1's shape. */
    rad_buf     b_x[kVaeDecStages + 1]{};
    rad_buf     b_t0[kVaeDecStages + 1]{};
    rad_buf     b_t1[kVaeDecStages + 1]{};
    rad_buf     b_wav = 0;
};

struct AudioVaeEnc {
    int64_t     max_samples = 0;
    VaeConv     in_c{}, fc_mu{};
    VaeEncStage st[kVaeEncStages]{};
    rad_op      op_cu[kVaeEncStages + 1]{};
    rad_buf     b_cu[kVaeEncStages + 1]{};
    rad_buf     b_x[kVaeEncStages + 1]{};
    rad_buf     b_t0[kVaeEncStages + 1]{};
    rad_buf     b_t1[kVaeEncStages + 1]{};
    rad_buf     b_mu = 0;
    rad_op      op_cast_out = 0;
};

inline rad_weight vae_wcopy(RadBuilder* b, const char* dn, const char* src, uint32_t dt,
                            std::initializer_list<int64_t> sh, int grp) {
    if (map_copy(b, dn, src) < 0) return 0;
    return decl_w(b, dn, dt, sh, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(grp));
}

inline int vae_wnorm_w(RadBuilder* b, Names& nm, const char* dn, const char* src,
                       std::initializer_list<int64_t> sh, int grp, rad_weight* w_out,
                       rad_weight* b_out, int64_t cout) {
    const char* wn = nm.f("%s.weight", dn);
    RAD_ARCH_TRY(map_wnorm(b, wn, nm.ckpt("%s.weight_g", src), nm.ckpt("%s.weight_v", src)));
    *w_out = decl_w(b, wn, RAD_F32, sh, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(grp));
    *b_out = vae_wcopy(b, nm.f("%s.bias", dn), nm.ckpt("%s.bias", src), RAD_F32, { cout }, grp);
    return (*w_out && *b_out) ? RAD_OK : RAD_E_INVAL;
}

inline int vae_decl_conv_f32(RadBuilder* b, Names& nm, VaeConv& c, const char* dn, const char* src,
                             int64_t cin, int64_t cout, int64_t k, int64_t stride, int64_t rows,
                             rad_buf x, rad_buf res, rad_buf y, rad_buf cu, int grp,
                             const char* act = "none") {
    RAD_ARCH_TRY(vae_wnorm_w(b, nm, dn, src, { cout, cin, k }, grp, &c.w, &c.b, cout));
    const RadParam ps[] = { RAD_RANGE("M", 1, rows), RAD_INT("cin", cin), RAD_INT("cout", cout),
                            RAD_INT("k", k), RAD_INT("dil", 1), RAD_STR("act", act),
                            RAD_STR("dtype", "f32"), RAD_INT("causal", 1),
                            RAD_INT("stride", stride) };
    const int np = stride > 1 ? 9 : 8;
    const rad_weight ws[] = { c.w, c.b };
    c.op = res ? rw(b, rad_decl_op(b, "conv1d", ps, np, ws, 2), { x, cu, res }, { y })
               : rw(b, rad_decl_op(b, "conv1d", ps, np, ws, 2), { x, cu }, { y });
    return c.op ? RAD_OK : RAD_E_INVAL;
}

inline int vae_decl_dw_f32(RadBuilder* b, Names& nm, VaeConv& c, const char* dn, const char* src,
                           int64_t ch, int64_t k, int64_t dil, int64_t rows, rad_buf x, rad_buf y,
                           rad_buf cu, int grp) {
    RAD_ARCH_TRY(vae_wnorm_w(b, nm, dn, src, { ch, 1, k }, grp, &c.w, &c.b, ch));
    const RadParam ps[] = { RAD_RANGE("M", 1, rows), RAD_INT("n", ch), RAD_INT("k", k),
                            RAD_INT("dil", dil), RAD_STR("dtype", "f32") };
    const rad_weight ws[] = { c.w, c.b };
    c.op = rw(b, rad_decl_op(b, "conv1d_dw", ps, 5, ws, 2), { x, cu }, { y });
    return c.op ? RAD_OK : RAD_E_INVAL;
}

inline int vae_decl_snake_f32(RadBuilder* b, Names& nm, const char* dn, const char* src,
                              int64_t ch, int64_t rows, rad_buf x, rad_buf y, int grp,
                              rad_weight* a_out, rad_op* op_out) {
    *a_out = vae_wcopy(b, nm.f("%s.alpha", dn), nm.ckpt("%s.alpha", src), RAD_F32, { 1, ch, 1 },
                       grp);
    if (!*a_out) return RAD_E_INVAL;
    *op_out = rw(b, RAD_OP(b, "snake",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", ch),
                                      RAD_STR("dtype", "f32")),
                           RAD_WEIGHTS(*a_out)),
                 { x }, { y });
    return *op_out ? RAD_OK : RAD_E_INVAL;
}

inline int vae_decl_res_f32(RadBuilder* b, Names& nm, VaeRes& r, const char* dn, const char* src,
                            int64_t ch, int64_t dil, int64_t rows, rad_buf x, rad_buf t0,
                            rad_buf t1, rad_buf cu, int grp) {
    RAD_ARCH_TRY(vae_decl_snake_f32(b, nm, nm.f("%s.s1", dn), nm.ckpt("%s.block.0", src),
                                    ch, rows, x, t0, grp, &r.a1, &r.op_s1));
    RAD_ARCH_TRY(vae_decl_dw_f32(b, nm, r.dw, nm.f("%s.dw", dn), nm.ckpt("%s.block.1", src),
                                 ch, 7, dil, rows, t0, t1, cu, grp));
    RAD_ARCH_TRY(vae_decl_snake_f32(b, nm, nm.f("%s.s2", dn), nm.ckpt("%s.block.2", src),
                                    ch, rows, t1, t0, grp, &r.a2, &r.op_s2));
    RAD_ARCH_TRY(vae_decl_conv_f32(b, nm, r.pw, nm.f("%s.pw", dn), nm.ckpt("%s.block.3", src),
                                   ch, ch, 1, 1, rows, t0, x, x, cu, grp));
    return RAD_OK;
}

inline void vae_step_res_f32(RadCtx* c, const VaeRes& r, int64_t R, rad_buf x, rad_buf t0,
                             rad_buf t1, rad_buf cu) {
    RAD_ISSUE_N(c, r.op_s1, R, brows(x, R), RAD_W(r.a1), brows(t0, R), RAD_NONE);
    RAD_ISSUE_N(c, r.dw.op, R, brows(t0, R), RAD_W(r.dw.w), brows(cu, 2), brows(t1, R),
                RAD_W(r.dw.b));
    RAD_ISSUE_N(c, r.op_s2, R, brows(t1, R), RAD_W(r.a2), brows(t0, R), RAD_NONE);
    RAD_ISSUE_N(c, r.pw.op, R, brows(t0, R), RAD_W(r.pw.w), brows(cu, 2), brows(x, R),
                brows(x, R), RAD_W(r.pw.b));
}

inline int declare_vae_dec(RadBuilder* b, Names& nm, AudioVaeDec& v, int64_t max_lat,
                           int64_t max_out_samples, rad_buf b_lat_bf16, rad_buf b_audio_out,
                           int grp) {
    v.max_lat = max_lat;
    const char* pre = "audiovae.state_dict.decoder";

    int64_t rate = 1;
    int64_t ch = 2048;
    for (int s = 0; s <= kVaeDecStages; ++s) {
        const int64_t R = max_lat * rate;
        v.b_cu[s] = decl_b(b, nm.f("voc.cu.%d", s), RAD_I32, { 2 });
        v.op_cu[s] = rw(b, RAD_OP(b, "cu_repeat",
                                  RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("mult", rate)),
                                  RAD_NOWEIGHTS),
                        {}, { v.b_cu[s] });
        v.b_x[s]  = decl_b(b, nm.f("voc.x.%d", s), RAD_F32, { R, ch });
        v.b_t0[s] = decl_b(b, nm.f("voc.t0.%d", s), RAD_F32, { R, ch });
        v.b_t1[s] = decl_b(b, nm.f("voc.t1.%d", s), RAD_F32, { R, ch });
        if (!v.b_cu[s] || !v.op_cu[s] || !v.b_x[s] || !v.b_t0[s] || !v.b_t1[s])
            return RAD_E_INVAL;
        if (s < kVaeDecStages) {
            rate *= kVaeDecRates[s];
            ch /= 2;
        }
    }
    const int64_t max_wav = max_lat * rate; /* max_lat * 1920 */
    v.b_lat = decl_b(b, nm.f("voc.lat32"), RAD_F32, { max_lat, kVaeLatent });
    v.b_dw  = decl_b(b, nm.f("voc.dw0"), RAD_F32, { max_lat, kVaeLatent });
    v.b_wav = decl_b(b, nm.f("voc.wav"), RAD_F32, { max_wav, 1 });
    if (!v.b_lat || !v.b_dw || !v.b_wav) return RAD_E_INVAL;

    v.op_cast_in = rw(b, RAD_OP(b, "cast",
                                RAD_PARAMS(RAD_RANGE("M", 1, max_lat), RAD_INT("n", kVaeLatent),
                                           RAD_STR("from", "bf16"), RAD_STR("to", "f32")),
                                RAD_NOWEIGHTS),
                      { b_lat_bf16 }, { v.b_lat });
    RAD_ARCH_TRY(vae_decl_dw_f32(b, nm, v.in_dw, "voc.m0", nm.ckpt("%s.model.0", pre),
                                 kVaeLatent, 7, 1, max_lat, v.b_lat, v.b_dw, v.b_cu[0], grp));
    RAD_ARCH_TRY(vae_decl_conv_f32(b, nm, v.in_pw, "voc.m1", nm.ckpt("%s.model.1", pre),
                                   kVaeLatent, 2048, 1, 1, max_lat, v.b_dw, 0, v.b_x[0],
                                   v.b_cu[0], grp));

    rate = 1;
    ch = 2048;
    for (int s = 0; s < kVaeDecStages; ++s) {
        VaeDecStage& st = v.st[s];
        const int idx = 2 + s;
        const int64_t stride = kVaeDecRates[s];
        const int64_t rin = max_lat * rate;
        const int64_t rout = rin * stride;
        const int64_t cout = ch / 2;
        st.cin = ch;
        st.cout = cout;
        st.stride = stride;

        st.sr_s = vae_wcopy(b, nm.f("voc.sr.%d.scale", idx),
                            nm.ckpt("voxcpm2.sr_scale.%d", idx), RAD_F32, { ch }, grp);
        st.sr_b = vae_wcopy(b, nm.f("voc.sr.%d.bias", idx),
                            nm.ckpt("voxcpm2.sr_bias.%d", idx), RAD_F32, { ch }, grp);
        if (!st.sr_s || !st.sr_b) return RAD_E_INVAL;
        st.op_srs = rw(b, RAD_OP(b, "mul_weight",
                                 RAD_PARAMS(RAD_RANGE("M", 1, rin), RAD_INT("n", ch),
                                            RAD_STR("dtype", "f32")),
                                 RAD_WEIGHTS(st.sr_s)),
                       { v.b_x[s] }, { v.b_t0[s] });
        st.op_srb = rw(b, RAD_OP(b, "add",
                                 RAD_PARAMS(RAD_RANGE("M", 1, rin), RAD_INT("n", ch),
                                            RAD_STR("dtype", "f32")),
                                 RAD_NOWEIGHTS),
                       { v.b_t0[s] }, { v.b_x[s] });
        RAD_ARCH_TRY(vae_decl_snake_f32(b, nm, nm.f("voc.st%d.s", s),
                                        nm.ckpt("%s.model.%d.block.0", pre, idx),
                                        ch, rin, v.b_x[s], v.b_t0[s], grp, &st.a, &st.op_s));
        RAD_ARCH_TRY(vae_wnorm_w(b, nm, nm.f("voc.st%d.t", s),
                                 nm.ckpt("%s.model.%d.block.1", pre, idx),
                                 { ch, cout, 2 * stride }, grp, &st.wt, &st.bt, cout));
        st.op_t = rw(b, RAD_OP(b, "conv_t1d",
                               RAD_PARAMS(RAD_RANGE("M", 1, rin), RAD_INT("cin", ch),
                                          RAD_INT("cout", cout), RAD_INT("stride", stride),
                                          RAD_STR("dtype", "f32"), RAD_INT("pad", 0),
                                          RAD_INT("k", 2 * stride)),
                               RAD_WEIGHTS(st.wt, st.bt)),
                     { v.b_t0[s], v.b_cu[s] }, { v.b_x[s + 1] });
        if (!st.op_srs || !st.op_srb || !st.op_t) return RAD_E_INVAL;

        for (int u = 0; u < 3; ++u) {
            RAD_ARCH_TRY(vae_decl_res_f32(b, nm, st.res[u], nm.f("voc.st%d.r%d", s, u),
                                          nm.ckpt("%s.model.%d.block.%d", pre, idx, 2 + u),
                                          cout, kVaeDils[u], rout, v.b_x[s + 1], v.b_t0[s + 1],
                                          v.b_t1[s + 1], v.b_cu[s + 1], grp));
        }
        rate *= stride;
        ch = cout;
    }

    RAD_ARCH_TRY(vae_decl_snake_f32(b, nm, "voc.fin.s", nm.ckpt("%s.model.8", pre),
                                    ch, max_wav, v.b_x[kVaeDecStages], v.b_t0[kVaeDecStages],
                                    grp, &v.fin_a, &v.op_fin_s));
    RAD_ARCH_TRY(vae_decl_conv_f32(b, nm, v.fin, "voc.fin.c", nm.ckpt("%s.model.9", pre),
                                   ch, 1, 7, 1, max_wav, v.b_t0[kVaeDecStages], 0, v.b_wav,
                                   v.b_cu[kVaeDecStages], grp, "tanh"));
    v.op_crop = rw(b, RAD_OP(b, "cast",
                             RAD_PARAMS(RAD_RANGE("M", 1, max_out_samples), RAD_INT("n", 1),
                                        RAD_STR("from", "f32"), RAD_STR("to", "f32")),
                             RAD_NOWEIGHTS),
                   { v.b_wav }, { b_audio_out });
    return v.op_cast_in && v.op_crop ? RAD_OK : RAD_E_INVAL;
}

inline void step_vae_dec(RadCtx* c, const AudioVaeDec& v, const RadOperand& lat_bf16,
                         const RadOperand& len_lat, int64_t n_lat, int64_t drop_samples,
                         int64_t emit_samples, rad_buf b_audio_out) {
    RAD_ISSUE_N(c, v.op_cast_in, n_lat, lat_bf16, brows(v.b_lat, n_lat));
    for (int s = 0; s <= kVaeDecStages; ++s)
        RAD_ISSUE_N(c, v.op_cu[s], 2, len_lat, brows(v.b_cu[s], 2));
    RAD_ISSUE_N(c, v.in_dw.op, n_lat, brows(v.b_lat, n_lat), RAD_W(v.in_dw.w),
                brows(v.b_cu[0], 2), brows(v.b_dw, n_lat), RAD_W(v.in_dw.b));
    RAD_ISSUE_N(c, v.in_pw.op, n_lat, brows(v.b_dw, n_lat), RAD_W(v.in_pw.w),
                brows(v.b_cu[0], 2), RAD_NONE, brows(v.b_x[0], n_lat), RAD_W(v.in_pw.b));

    int64_t R = n_lat;
    for (int s = 0; s < kVaeDecStages; ++s) {
        const VaeDecStage& st = v.st[s];
        const int64_t Ro = R * st.stride;
        RAD_ISSUE_N(c, st.op_srs, R, brows(v.b_x[s], R), RAD_W(st.sr_s), brows(v.b_t0[s], R));
        RAD_ISSUE_N(c, st.op_srb, R, brows(v.b_t0[s], R), RAD_W(st.sr_b), brows(v.b_x[s], R));
        RAD_ISSUE_N(c, st.op_s, R, brows(v.b_x[s], R), RAD_W(st.a), brows(v.b_t0[s], R), RAD_NONE);
        RAD_ISSUE_N(c, st.op_t, R, brows(v.b_t0[s], R), RAD_W(st.wt), RAD_W(st.bt),
                    brows(v.b_cu[s], 2), brows(v.b_x[s + 1], Ro));
        for (int u = 0; u < 3; ++u)
            vae_step_res_f32(c, st.res[u], Ro, v.b_x[s + 1], v.b_t0[s + 1], v.b_t1[s + 1],
                             v.b_cu[s + 1]);
        R = Ro;
    }
    RAD_ISSUE_N(c, v.op_fin_s, R, brows(v.b_x[kVaeDecStages], R), RAD_W(v.fin_a),
                brows(v.b_t0[kVaeDecStages], R), RAD_NONE);
    RAD_ISSUE_N(c, v.fin.op, R, brows(v.b_t0[kVaeDecStages], R), RAD_W(v.fin.w),
                brows(v.b_cu[kVaeDecStages], 2), RAD_NONE, brows(v.b_wav, R), RAD_W(v.fin.b));
    RAD_ISSUE_N(c, v.op_crop, emit_samples, brow_slice(v.b_wav, drop_samples, emit_samples, 1),
                brows(b_audio_out, emit_samples));
}

inline int declare_vae_enc(RadBuilder* b, Names& nm, AudioVaeEnc& v, int64_t max_lat,
                           rad_buf b_lat_bf16_out, int grp) {
    /* Total downsample: 2 * 5 * 8 * 8 = 640 samples per latent. */
    int64_t mults[kVaeEncStages + 1];
    mults[kVaeEncStages] = 1;
    for (int s = kVaeEncStages - 1; s >= 0; --s) mults[s] = mults[s + 1] * kVaeEncRates[s];
    v.max_samples = max_lat * mults[0];
    const char* pre = "audiovae.state_dict.encoder";

    int64_t ch = 128;
    for (int s = 0; s <= kVaeEncStages; ++s) {
        const int64_t R = max_lat * mults[s];
        v.b_cu[s] = decl_b(b, nm.f("venc.cu.%d", s), RAD_I32, { 2 });
        v.op_cu[s] = rw(b, RAD_OP(b, "cu_repeat",
                                  RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("mult", mults[s])),
                                  RAD_NOWEIGHTS),
                        {}, { v.b_cu[s] });
        v.b_x[s]  = decl_b(b, nm.f("venc.x.%d", s), RAD_F32, { R, ch });
        v.b_t0[s] = decl_b(b, nm.f("venc.t0.%d", s), RAD_F32, { R, ch });
        v.b_t1[s] = decl_b(b, nm.f("venc.t1.%d", s), RAD_F32, { R, ch });
        if (!v.b_cu[s] || !v.op_cu[s] || !v.b_x[s] || !v.b_t0[s] || !v.b_t1[s])
            return RAD_E_INVAL;
        if (s < kVaeEncStages) ch *= 2;
    }
    v.b_mu = decl_b(b, nm.f("venc.mu"), RAD_F32, { max_lat, kVaeLatent });
    if (!v.b_mu) return RAD_E_INVAL;

    /* Initial 1 -> 128 causal conv reads raw ref_audio (host/device f32 pointer). */
    RAD_ARCH_TRY(vae_wnorm_w(b, nm, "venc.in", nm.ckpt("%s.block.0", pre), { 128, 1, 7 }, grp,
                             &v.in_c.w, &v.in_c.b, 128));
    v.in_c.op = rw(b, RAD_OP(b, "conv1d",
                             RAD_PARAMS(RAD_RANGE("M", 1, v.max_samples), RAD_INT("cin", 1),
                                        RAD_INT("cout", 128), RAD_INT("k", 7), RAD_INT("dil", 1),
                                        RAD_STR("act", "none"), RAD_STR("dtype", "f32"),
                                        RAD_INT("causal", 1)),
                             RAD_WEIGHTS(v.in_c.w, v.in_c.b)),
                   { v.b_cu[0] }, { v.b_x[0] });
    if (!v.in_c.op) return RAD_E_INVAL;

    ch = 128;
    for (int s = 0; s < kVaeEncStages; ++s) {
        VaeEncStage& st = v.st[s];
        const int idx = 1 + s;
        const int64_t stride = kVaeEncRates[s];
        const int64_t rin = max_lat * mults[s];
        const int64_t rout = max_lat * mults[s + 1];
        const int64_t cout = ch * 2;
        st.cin = ch;
        st.cout = cout;
        st.stride = stride;
        for (int u = 0; u < 3; ++u) {
            RAD_ARCH_TRY(vae_decl_res_f32(b, nm, st.res[u], nm.f("venc.st%d.r%d", s, u),
                                          nm.ckpt("%s.block.%d.block.%d", pre, idx, u),
                                          ch, kVaeDils[u], rin, v.b_x[s], v.b_t0[s], v.b_t1[s],
                                          v.b_cu[s], grp));
        }
        RAD_ARCH_TRY(vae_decl_snake_f32(b, nm, nm.f("venc.st%d.s", s),
                                        nm.ckpt("%s.block.%d.block.3", pre, idx),
                                        ch, rin, v.b_x[s], v.b_t0[s], grp, &st.a, &st.op_s));
        RAD_ARCH_TRY(vae_decl_conv_f32(b, nm, st.down, nm.f("venc.st%d.dn", s),
                                       nm.ckpt("%s.block.%d.block.4", pre, idx),
                                       ch, cout, 2 * stride, stride, rout, v.b_t0[s], 0,
                                       v.b_x[s + 1], v.b_cu[s], grp));
        ch = cout;
    }

    RAD_ARCH_TRY(vae_decl_conv_f32(b, nm, v.fc_mu, "venc.fc_mu", nm.ckpt("%s.fc_mu", pre),
                                   ch, kVaeLatent, 3, 1, max_lat, v.b_x[kVaeEncStages], 0,
                                   v.b_mu, v.b_cu[kVaeEncStages], grp));
    v.op_cast_out = rw(b, RAD_OP(b, "cast",
                                 RAD_PARAMS(RAD_RANGE("M", 1, max_lat), RAD_INT("n", kVaeLatent),
                                            RAD_STR("from", "f32"), RAD_STR("to", "bf16")),
                                 RAD_NOWEIGHTS),
                       { v.b_mu }, { b_lat_bf16_out });
    return v.op_cast_out ? RAD_OK : RAD_E_INVAL;
}

inline void step_vae_enc(RadCtx* c, const AudioVaeEnc& v, const RadOperand& pcm_f32,
                         const RadOperand& len_lat, int64_t n_lat, rad_buf b_lat_bf16_out) {
    for (int s = 0; s <= kVaeEncStages; ++s)
        RAD_ISSUE_N(c, v.op_cu[s], 2, len_lat, brows(v.b_cu[s], 2));
    int64_t R = n_lat * 640;
    RAD_ISSUE_N(c, v.in_c.op, R, pcm_f32, RAD_W(v.in_c.w), brows(v.b_cu[0], 2), RAD_NONE,
                brows(v.b_x[0], R), RAD_W(v.in_c.b));
    for (int s = 0; s < kVaeEncStages; ++s) {
        const VaeEncStage& st = v.st[s];
        const int64_t Ro = R / st.stride;
        for (int u = 0; u < 3; ++u)
            vae_step_res_f32(c, st.res[u], R, v.b_x[s], v.b_t0[s], v.b_t1[s], v.b_cu[s]);
        RAD_ISSUE_N(c, st.op_s, R, brows(v.b_x[s], R), RAD_W(st.a), brows(v.b_t0[s], R), RAD_NONE);
        RAD_ISSUE_N(c, st.down.op, Ro, brows(v.b_t0[s], R), RAD_W(st.down.w),
                    brows(v.b_cu[s], 2), RAD_NONE, brows(v.b_x[s + 1], Ro), RAD_W(st.down.b));
        R = Ro;
    }
    RAD_ISSUE_N(c, v.fc_mu.op, n_lat, brows(v.b_x[kVaeEncStages], n_lat), RAD_W(v.fc_mu.w),
                brows(v.b_cu[kVaeEncStages], 2), RAD_NONE, brows(v.b_mu, n_lat), RAD_W(v.fc_mu.b));
    RAD_ISSUE_N(c, v.op_cast_out, n_lat, brows(v.b_mu, n_lat), brows(b_lat_bf16_out, n_lat));
}

}  /* namespace voxcpm2 */
