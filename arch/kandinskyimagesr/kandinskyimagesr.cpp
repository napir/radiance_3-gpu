/* kandinskyimagesr -- Kandinsky ImageSR 2.0 (kandinskylab): a one-step diffusion restorer that
 * upscales a picture 1x (enhance), 2x or 4x. An image filter (abi/rad_builder.h) that reads its
 * tiles PRESCALED and blends them under a Hann window: the core cuts the picture into input tiles
 * of 1024 / scale pixels with a quarter overlap, resizes each up to 1024 x 1024 (torch's bicubic)
 * and runs one pass a tile.
 *
 * ============================== THE MODEL ==============================
 *
 * KandinskyImageSRPipeline, one tile:
 *
 *   encode    the FLUX.1 VAE's encoder (AutoencoderKL, 16 latent channels) on 2 x - 1, its mode:
 *             a 128 x 128 x 16 latent `lq` (times the scaling factor, 0.3611)
 *   predict   Kandinsky 5's DiT without text: lq in 1 x 2 x 2 patches (4096 tokens of 64) through
 *             in_layer to 2560, 50 blocks (47 in Flash), the output layer back to 64 a patch. A block:
 *               h += gate_a attn(LN(h)(1 + scale_a) + shift_a)       (no-affine LayerNorm)
 *               h += xattn_bias                                       (the zero-text cross
 *                                                                      attention, baked)
 *               h += gate_f ffn(LN(h)(1 + scale_f) + shift_f)
 *             4B: full attention over all 4096 tokens, 20 heads of 128, separate q/k/v/out with
 *             biases, FFN 10240. Flash (2B, `transformer.flash_layout` present): 47 blocks with
 *             per-block head counts and FFN widths, fused qkv weights/biases, 31 x 31 sliding
 *             neighborhood attention (`attn_na3d` over 1 x 64 x 64), a residual linear bridge
 *             (`bridge.weight` + `bridge_bias`) before block 35, and 5-level binomial wavelet
 *             colour correction (`wavelet_blur`) against the prescaled tile input after decode.
 *             q and k are RMS-normed (f32 eps) then a 3-axis rotary (32 / 48 / 48 channels for
 *             (0, row, column), adjacent pairs, theta 10000); ffn Linear, GELU, Linear, no biases.
 *             The modulation rows, the cross-attention bias and the output layer's (shift,
 *             scale) are tables over 26 baked timesteps; a pass picks one row
 *   correct   lq - t v, t the timestep: one Euler step to t = 0
 *   decode    the VAE's decoder on that over the scaling factor, clamp(-1, 1), to 0..1
 *
 * The timestep is the request's "creativity" (RadFilterBatch::level, 0..8, 4 by default), one of
 * nine calibrated values per scale (the pipeline's CREATIVITY_TIMESTEPS).
 *
 * rad-convert folds the scaling factor into in_layer and reorders its columns to pixel_unshuffle's
 * channel order, makes the output layer's modulation table from the baked time embeddings, and
 * stores the rotary positions (core/format/checkpoint.cpp, finish_kandinsky_sr). So the encoder's
 * mode goes straight into the patches, and the decoder's input is mode - (t / scaling) v.
 *
 * ============================== WHAT IS QUANTISED ==============================
 *
 * The block linears (q/k/v, out, the two FFN layers) are LinearQ (rad_linear.h): bf16, or rotated
 * int8 (IQ8R, data/recipes/kandinsky-imagesr-iq8r.recipe), their biases added after. in_layer,
 * the output layer, the tables and the VAE stay bf16 (the positions and the cross-attention bias
 * f32).
 */
#include <arch/rad_arch.h>
#include <arch/rad_linear.h>
#include <arch/rad_vae2d.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace kisr {

using namespace rad::arch;

enum : int64_t {
    kTile = 1024,             /* the network's side, in output pixels */
    kLat = 128,               /* its latent side */
    kGrid = 64,               /* patches a side */
    kTok = kGrid * kGrid,     /* 4096 */
    kLatPx = kLat * kLat,     /* 16384 */
    kPx = kTile * kTile,
    kC = 16,                  /* latent channels */
    kHd = 128,
    kLevels = 9,
    kDefaultLevel = 4,
    kMaxBaked = 64,
    kFlashBlocks = 47,
    kFlashBridge = 35,
    kFlashWindow = 31,
    kWaveLevels = 5,
};

static const int32_t kNaGeom[3] = { 1, kGrid, kGrid };
static const int32_t kWaveGeom[kWaveLevels][4] = {
    { 1, kTile, kTile, 1 },
    { 1, kTile, kTile, 2 },
    { 1, kTile, kTile, 4 },
    { 1, kTile, kTile, 8 },
    { 1, kTile, kTile, 16 },
};

/* The pipeline's CREATIVITY_TIMESTEPS: nine calibrated timesteps per scale. */
static const double kCreativity[3][kLevels] = {
    { 0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118 },     /* x1 */
    { 0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30 },        /* x2 */
    { 0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38 },  /* x4 */
};
static int scale_row(int32_t s) { return s == 1 ? 0 : s == 2 ? 1 : s == 4 ? 2 : -1; }

enum : int { kGrpVaeEnc = 1000, kGrpVaeDec = 1100, kGrpTop = 900 };

struct Block {
    int64_t    n_head = 0, inner = 0, ff = 0;
    rad_weight w_mod = 0, w_xb = 0, w_qkvb = 0, w_ob = 0, w_qn = 0, w_kn = 0;
    rad_buf    b_qkv = 0, b_att = 0, b_ff = 0;
    ActQ       a_att{}, a_ff{};
    LinearQ    qkv{}, o{}, up{}, down{};
    QuantAct   q_z1{}, q_att{}, q_z2{}, q_ff{};
    rad_op     op_n1 = 0, op_qkvb = 0, op_qkr = 0, op_attn = 0, op_ob = 0, op_g1 = 0, op_xb = 0,
               op_n2 = 0, op_gelu = 0, op_g2 = 0;
};

struct Model {
    Names   nm{""};
    Geom    g{};
    int64_t D = 2560, ff = 10240, n_blk = 50, n_head = 20;
    double  scaling = 0.3611;
    bool    flash = false;
    bool    i8 = false;
    int64_t g8 = RAD_SCALE_GROUP;
    int     n_baked = 0;
    double  baked[kMaxBaked] = {};
    /* For each (scale, level): its baked row. */
    int     row_of[3][kLevels] = {};
    LinearQ qkv0{};

    rad_buf b_cu_lat = 0, b_cu_tok = 0, b_na_geom = 0, b_vin = 0, b_mean = 0, b_tok = 0, b_h = 0,
            b_z = 0, b_qkv = 0, b_att = 0, b_ao = 0, b_ff = 0, b_pred = 0, b_predl = 0,
            b_dec_in = 0, b_out = 0, b_wdiff = 0, b_wblur = 0, b_wgeom = 0;
    ActQ    a_z{}, a_att{}, a_ff{};
    rad_op  op_cu_lat = 0, op_cu_tok = 0, op_vin = 0, op_mean = 0, op_unshuffle = 0, op_in = 0,
            op_bridge = 0, op_bridge_add = 0, op_bridge_bias = 0, op_on = 0, op_out = 0,
            op_shuffle = 0, op_rgb = 0, op_wsub = 0, op_wblur[2] = {}, op_wadd = 0;
    rad_op  op_correct[kMaxBaked] = {};
    rad_weight w_in = 0, w_inb = 0, w_bridge = 0, w_bridge_b = 0, w_omod = 0, w_out = 0, w_outb = 0,
               w_pos = 0;
    std::vector<Block> blk;
    Vae     enc{}, dec{};
    VImg    enc_out{}, dec_out{};
};

static Model g_model[RAD_MAX_SLOTS];

/* ================================================================== declare */
static rad_weight wt(RadBuilder* b, Model& m, const char* declared, const char* src, uint32_t dt,
                     std::initializer_list<int64_t> shape, int grp) {
    if (map_copy(b, declared, src) < 0) return 0;
    return decl_w(b, declared, dt, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(grp));
}

/* y = x + t's row (a bias over `rows` rows of n), in place when y is x. */
static rad_op bias_add(RadBuilder* b, int64_t rows, int64_t n, rad_weight t, rad_buf x) {
    return rw(b, RAD_OP(b, "table_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_INT("L", 1),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(t)),
              { x }, { x });
}

/* The modulated, no-affine LayerNorm of h into z: rms_mod's layer form, its [shift | scale] a row
 * of a table (a weight view at issue). */
static rad_op mod_norm(RadBuilder* b, const Model& m, rad_buf x, rad_buf z) {
    return rw(b, RAD_OP(b, "rms_mod",
                        RAD_PARAMS(RAD_RANGE("M", 1, kTok), RAD_INT("n", m.D), RAD_F64("eps", 1e-5),
                                   RAD_INT("gated", 0), RAD_STR("dtype", "bf16"),
                                   RAD_STR("norm", "layer")),
                        RAD_NOWEIGHTS),
              { x, m.b_cu_tok }, { x, z });
}

static rad_op gated_add(RadBuilder* b, const Model& m, rad_buf y, rad_buf x) {
    return rw(b, RAD_OP(b, "gate_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, kTok), RAD_INT("n", m.D),
                                   RAD_STR("dtype", "bf16"), RAD_STR("act", "none")),
                        RAD_NOWEIGHTS),
              { y, x, m.b_cu_tok }, { x });
}

static int declare_vae(RadBuilder* b, const RadModelMeta* meta, Model& m, bool is_dec) {
    Names& nm = m.nm;
    std::vector<double> ch = meta_list(meta, "vae.block_out_channels");
    if (ch.empty()) ch = { 128, 256, 512, 512 };
    const int64_t nres = rad_meta_geti(meta, "vae.layers_per_block", 2);
    const int64_t groups = rad_meta_geti(meta, "vae.norm_num_groups", 32);
    const double eps = 1e-6;
    const int64_t nb = (int64_t)ch.size();
    if (nb != 4 || rad_meta_geti(meta, "vae.latent_channels", 16) != kC ||
        rad_meta_geti(meta, "vae.use_quant_conv", 0) || rad_meta_geti(meta, "vae.use_post_quant_conv", 0)) {
        fprintf(stderr, "radiance: kandinskyimagesr: the VAE is not FLUX.1's (4 levels, 16 latent "
                        "channels, no quant convolutions)\n");
        return RAD_E_UNSUPPORTED;
    }
    /* ---- the encoder: 1024^2 pixels in, its 32 channels (mean, log-variance) at 128^2 */
    if (!is_dec) {
        Vae& v = m.enc;
        v.nm = &nm;
        v.b = b;
        v.scope = "venc";
        v.down = true;
        v.first_group = kGrpVaeEnc;
        v.base_px = kPx;
        /* The staged picture is a declared buffer, so its life reaches the first convolution. */
        VImg x = v.conv(VImg{ m.b_vin, 3, 0 }, (int64_t)ch[0], 3, 1, 1, "same",
                        "vae.encoder.conv_in");
        for (int64_t i = 0; i < nb; ++i) {
            for (int64_t r = 0; r < nres; ++r)
                x = v.resblock_gn(x, (int64_t)ch[(size_t)i],
                                  nm.f("vae.encoder.down_blocks.%lld.resnets.%lld", (long long)i,
                                       (long long)r), groups, eps);
            if (i + 1 < nb)
                x = v.conv(x, x.ch, 3, 2, 1, "down",
                           nm.f("vae.encoder.down_blocks.%lld.downsamplers.0.conv", (long long)i));
        }
        x = v.resblock_gn(x, x.ch, "vae.encoder.mid_block.resnets.0", groups, eps);
        x = v.attention_gn(x, "vae.encoder.mid_block.attentions.0", groups, eps);
        x = v.resblock_gn(x, x.ch, "vae.encoder.mid_block.resnets.1", groups, eps);
        x = v.gnorm(x, true, "vae.encoder.conv_norm_out", groups, eps);
        m.enc_out = v.conv(x, 2 * kC, 3, 1, 1, "same", "vae.encoder.conv_out");
        if (!m.enc_out.buf) return RAD_E_INVAL;
        RAD_ARCH_TRY(v.attn_reads(m.b_cu_lat));
        for (const VOp& o : v.ops) if (!o.op) return RAD_E_INVAL;
    }
    /* ---- the decoder: 128^2 latents in, 1024^2 RGB in [-1, 1] out */
    if (is_dec) {
        Vae& v = m.dec;
        v.nm = &nm;
        v.b = b;
        v.scope = "vdec";
        v.down = false;
        v.first_group = kGrpVaeDec;
        v.base_px = kLatPx;
        const int64_t dch[4] = { (int64_t)ch[3], (int64_t)ch[2], (int64_t)ch[1], (int64_t)ch[0] };
        VImg x{ m.b_dec_in, kC, 0 };
        x = v.conv(x, dch[0], 3, 1, 1, "same", "vae.decoder.conv_in");
        x = v.resblock_gn(x, x.ch, "vae.decoder.mid_block.resnets.0", groups, eps);
        x = v.attention_gn(x, "vae.decoder.mid_block.attentions.0", groups, eps);
        x = v.resblock_gn(x, x.ch, "vae.decoder.mid_block.resnets.1", groups, eps);
        for (int i = 0; i < 4; ++i) {
            for (int r = 0; r < nres + 1; ++r)
                x = v.resblock_gn(x, dch[i], nm.f("vae.decoder.up_blocks.%d.resnets.%d", i, r),
                                  groups, eps);
            if (i < 3)
                x = v.conv(x, x.ch, 3, 1, 2, "same",
                           nm.f("vae.decoder.up_blocks.%d.upsamplers.0.conv", i));
        }
        x = v.gnorm(x, true, "vae.decoder.conv_norm_out", groups, eps);
        m.dec_out = v.conv(x, 3, 3, 1, 1, "same", "vae.decoder.conv_out");
        if (!m.dec_out.buf) return RAD_E_INVAL;
        RAD_ARCH_TRY(v.attn_reads(m.b_cu_lat));
        for (const VOp& o : v.ops) if (!o.op) return RAD_E_INVAL;
    }
    return RAD_OK;
}

static int declare_block(RadBuilder* b, Model& m, Block& B, int l) {
    Names& nm = m.nm;
    const Geom& g = m.g;
    const int64_t D = m.D, T = kTok, nh = B.n_head, inner = B.inner, ff = B.ff;
    const char* pre = nm.ckpt("transformer.visual_transformer_blocks.%d", l);
    const char* dn = nm.f("ksr.blk.%d", l);
    const int grp = 1 + l;
    if (m.flash) {
        B.b_qkv = decl_b(b, nm.f("%s.qkv", dn), RAD_BF16, { T, 3 * inner });
        B.b_att = decl_b(b, nm.f("%s.att", dn), RAD_BF16, { T, inner });
        B.b_ff = decl_b(b, nm.f("%s.ff", dn), RAD_BF16, { T, ff });
        if (!B.b_qkv || !B.b_att || !B.b_ff) return RAD_E_INVAL;
        B.a_att.x = B.b_att;
        B.a_ff.x = B.b_ff;
        RAD_ARCH_TRY(B.a_att.declare_pair(b, nm, g, nm.f("%s.att", dn), inner, 0, m.i8, m.g8,
                                          "had_quant_act_i8g"));
        RAD_ARCH_TRY(B.a_ff.declare_pair(b, nm, g, nm.f("%s.ffq", dn), ff, 0, m.i8, m.g8,
                                         "had_quant_act_i8g"));
    } else {
        B.b_qkv = m.b_qkv;
        B.b_att = m.b_att;
        B.b_ff = m.b_ff;
        B.a_att = m.a_att;
        B.a_ff = m.a_ff;
    }
    B.w_mod = wt(b, m, nm.f("%s.mod", dn), nm.ckpt("%s.visual_modulation_table", pre), RAD_BF16,
                 { m.n_baked, 6 * D }, grp);
    B.w_xb = wt(b, m, nm.f("%s.xbias", dn), nm.ckpt("%s.xattn_bias_table", pre), RAD_F32,
                { m.n_baked, D }, grp);
    B.w_qn = wt(b, m, nm.f("%s.q_norm", dn), nm.ckpt("%s.self_attention.query_norm.weight", pre),
                RAD_F32, { kHd }, grp);
    B.w_kn = wt(b, m, nm.f("%s.k_norm", dn), nm.ckpt("%s.self_attention.key_norm.weight", pre),
                RAD_F32, { kHd }, grp);
    if (m.flash) {
        B.w_qkvb = wt(b, m, nm.f("%s.qkv_bias", dn), nm.ckpt("%s.self_attention.qkv.bias", pre),
                      RAD_BF16, { 1, 3 * inner }, grp);
    } else {
        const char* qb = nm.f("%s.qkv_bias", dn);
        RAD_ARCH_TRY(map_concat(b, qb, { nm.ckpt("%s.self_attention.to_query.bias", pre),
                                         nm.ckpt("%s.self_attention.to_key.bias", pre),
                                         nm.ckpt("%s.self_attention.to_value.bias", pre) }));
        B.w_qkvb = decl_w(b, qb, RAD_BF16, { 1, 3 * inner }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                          grp_layer(grp));
    }
    B.w_ob = wt(b, m, nm.f("%s.out_bias", dn), nm.ckpt("%s.self_attention.out_layer.bias", pre),
                RAD_BF16, { 1, D }, grp);
    if (!B.w_mod || !B.w_xb || !B.w_qn || !B.w_kn || !B.w_qkvb || !B.w_ob) return RAD_E_INVAL;

    B.op_n1 = mod_norm(b, m, m.b_h, m.b_z);
    RAD_ARCH_TRY(B.q_z1.declare(b, g, m.a_z, D));
    if (l == 0) B.qkv = m.qkv0;
    if (m.flash) {
        RAD_ARCH_TRY(B.qkv.declare(b, nm, g, nm.f("%s.attn_qkv", dn), 3 * inner, D, RAD_SHARD_ROW,
                                   grp_layer(grp),
                                   { nm.ckpt("%s.self_attention.qkv.weight", pre) }, m.a_z,
                                   B.b_qkv));
    } else {
        RAD_ARCH_TRY(B.qkv.declare(b, nm, g, nm.f("%s.attn_qkv", dn), 3 * inner, D, RAD_SHARD_ROW,
                                   grp_layer(grp),
                                   { nm.ckpt("%s.self_attention.to_query.weight", pre),
                                     nm.ckpt("%s.self_attention.to_key.weight", pre),
                                     nm.ckpt("%s.self_attention.to_value.weight", pre) },
                                   m.a_z, B.b_qkv, 0, { inner, inner, inner }));
    }
    B.op_qkvb = bias_add(b, T, 3 * inner, B.w_qkvb, B.b_qkv);
    B.op_qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHd),
                                       RAD_INT("n_head", nh), RAD_INT("n_head_kv", nh),
                                       RAD_F64("theta", 10000.0),
                                       /* nn.RMSNorm's default over f32: finfo(f32).eps */
                                       RAD_F64("eps", 1.1920928955078125e-07),
                                       RAD_STR("mode", "gptj_blocks"), RAD_INT("rotary_dim", kHd),
                                       RAD_STR("sections", "16 24 24"), RAD_F64("wadd", 0.0)),
                            RAD_WEIGHTS(B.w_qn, B.w_kn)),
                  { B.b_qkv }, { B.b_qkv });
    if (m.flash) {
        B.op_attn = rw(b, RAD_OP(b, "attn_na3d",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHd),
                                            RAD_INT("kt", 1), RAD_INT("kh", kFlashWindow),
                                            RAD_INT("kw", kFlashWindow), RAD_STR("dtype", "bf16"),
                                            RAD_F64("scale", 1.0 / std::sqrt((double)kHd))),
                                 RAD_NOWEIGHTS),
                       { B.b_qkv, m.b_na_geom }, { B.b_att });
    } else {
        B.op_attn = rw(b, RAD_OP(b, "attn_dense",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHd),
                                            RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                            RAD_STR("dtype", "bf16"),
                                            RAD_F64("scale", 1.0 / std::sqrt((double)kHd))),
                                 RAD_NOWEIGHTS),
                       { B.b_qkv, m.b_cu_tok }, { B.b_att });
    }
    RAD_ARCH_TRY(B.q_att.declare(b, g, B.a_att, inner));
    RAD_ARCH_TRY(B.o.declare(b, nm, g, nm.f("%s.attn_out", dn), D, inner, RAD_SHARD_COL,
                             grp_layer(grp), { nm.ckpt("%s.self_attention.out_layer.weight", pre) },
                             B.a_att, m.b_ao));
    B.op_ob = bias_add(b, T, D, B.w_ob, m.b_ao);
    B.op_g1 = gated_add(b, m, m.b_ao, m.b_h);
    B.op_xb = bias_add(b, T, D, B.w_xb, m.b_h);
    B.op_n2 = mod_norm(b, m, m.b_h, m.b_z);
    RAD_ARCH_TRY(B.q_z2.declare(b, g, m.a_z, D));
    RAD_ARCH_TRY(B.up.declare(b, nm, g, nm.f("%s.ffn_in", dn), ff, D, RAD_SHARD_ROW,
                              grp_layer(grp), { nm.ckpt("%s.feed_forward.in_layer.weight", pre) },
                              m.a_z, B.b_ff));
    B.op_gelu = rw(b, RAD_OP(b, "gelu",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", ff),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { B.b_ff }, { B.b_ff });
    RAD_ARCH_TRY(B.q_ff.declare(b, g, B.a_ff, ff));
    RAD_ARCH_TRY(B.down.declare(b, nm, g, nm.f("%s.ffn_out", dn), D, ff, RAD_SHARD_COL,
                                grp_layer(grp), { nm.ckpt("%s.feed_forward.out_layer.weight", pre) },
                                B.a_ff, m.b_ao));
    B.op_g2 = gated_add(b, m, m.b_ao, m.b_h);
    if (!B.op_n1 || !B.op_qkvb || !B.op_qkr || !B.op_attn || !B.op_ob || !B.op_g1 || !B.op_xb ||
        !B.op_n2 || !B.op_gelu || !B.op_g2)
        return RAD_E_INVAL;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || rad_build_slot(ctx) >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: kandinskyimagesr runs on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Names& nm = m.nm;
    m.D = rad_meta_geti(meta, "transformer.model_dim", 2560);
    m.ff = rad_meta_geti(meta, "transformer.ff_dim", 10240);
    m.n_blk = rad_meta_geti(meta, "transformer.num_visual_blocks", 50);
    m.n_head = m.D / kHd;
    m.scaling = rad_meta_getf(meta, "vae.scaling_factor", 0.3611);
    const std::vector<double> ax = meta_list(meta, "transformer.axes_dims");
    const std::vector<double> bk = meta_list(meta, "transformer.baked_timesteps");
    const std::vector<double> fl = meta_list(meta, "transformer.flash_layout");
    m.flash = !fl.empty();
    if (m.D <= 0 || m.D % kHd || m.ff <= 0 || m.scaling <= 0.0 || ax.size() != 3 || ax[0] != 32 ||
        ax[1] != 48 || ax[2] != 48 || rad_meta_geti(meta, "transformer.baked_latent_size", 0) != kLat ||
        rad_meta_geti(meta, "transformer.in_visual_dim", 0) != kC || bk.empty() ||
        bk.size() > (size_t)kMaxBaked || m.n_blk < 1) {
        fprintf(stderr, "radiance: kandinskyimagesr: the container is not the Kandinsky ImageSR "
                        "2.0 bundle this plugin serves (128-latent tiles, 16 channels, rotary axes "
                        "32/48/48, baked timesteps); convert it with rad-convert\n");
        return RAD_E_UNSUPPORTED;
    }
    if (m.flash && (m.n_blk != kFlashBlocks || fl.size() != (size_t)(2 * m.n_blk))) {
        fprintf(stderr, "radiance: kandinskyimagesr: Flash requires %lld blocks and %lld "
                        "flash_layout entries, got %lld blocks and %zu entries\n",
                (long long)kFlashBlocks, (long long)(2 * kFlashBlocks), (long long)m.n_blk,
                fl.size());
        return RAD_E_UNSUPPORTED;
    }
    m.blk.resize((size_t)m.n_blk);
    int64_t min_head = m.n_head, max_head = m.n_head, min_ff = m.ff, max_ff = m.ff;
    if (m.flash) {
        min_head = INT64_MAX;
        max_head = 0;
        min_ff = INT64_MAX;
        max_ff = 0;
        for (int l = 0; l < (int)m.n_blk; ++l) {
            const double hd = fl[(size_t)(2 * l)], fd = fl[(size_t)(2 * l + 1)];
            const int64_t nh = (int64_t)hd, ff = (int64_t)fd;
            if (nh < 1 || (double)nh != hd || ff < 1 || (double)ff != fd) {
                fprintf(stderr, "radiance: kandinskyimagesr: invalid flash_layout entry at block "
                                "%d (%g heads, %g ff)\n", l, hd, fd);
                return RAD_E_UNSUPPORTED;
            }
            m.blk[(size_t)l].n_head = nh;
            m.blk[(size_t)l].inner = nh * kHd;
            m.blk[(size_t)l].ff = ff;
            min_head = std::min(min_head, nh);
            max_head = std::max(max_head, nh);
            min_ff = std::min(min_ff, ff);
            max_ff = std::max(max_ff, ff);
        }
    } else {
        for (Block& B : m.blk) {
            B.n_head = m.n_head;
            B.inner = m.D;
            B.ff = m.ff;
        }
    }
    m.n_baked = (int)bk.size();
    for (int i = 0; i < m.n_baked; ++i) m.baked[i] = bk[(size_t)i];
    for (int s = 0; s < 3; ++s)
        for (int l = 0; l < kLevels; ++l) {
            int row = -1;
            for (int i = 0; i < m.n_baked; ++i)
                if (std::fabs(m.baked[i] - kCreativity[s][l]) <= 1e-6) row = i;
            if (row < 0) {
                fprintf(stderr, "radiance: kandinskyimagesr: creativity timestep %g is not baked "
                                "into this transformer\n", kCreativity[s][l]);
                return RAD_E_UNSUPPORTED;
            }
            m.row_of[s][l] = row;
        }
    Geom& g = m.g;
    g.n_embd = m.D;
    g.head_dim = kHd;
    g.n_head = g.n_head_all = g.n_head_kv = g.n_head_kv_all = max_head;
    g.n_ff = g.n_ff_all = max_ff;
    g.max_tok = kTok;
    g.n_layer = m.n_blk;

    /* ---- bf16 or rotated int8: the first block's q/k/v decides for every block linear */
    {
        LinearQ& probe = m.qkv0;
        if (m.flash) {
            RAD_ARCH_TRY(probe.probe(b, nm, g, "ksr.blk.0.attn_qkv",
                                     { "transformer.visual_transformer_blocks.0.self_attention.qkv.weight" }));
        } else {
            RAD_ARCH_TRY(probe.probe(b, nm, g, "ksr.blk.0.attn_qkv",
                                     { "transformer.visual_transformer_blocks.0.self_attention.to_query.weight",
                                       "transformer.visual_transformer_blocks.0.self_attention.to_key.weight",
                                       "transformer.visual_transformer_blocks.0.self_attention.to_value.weight" }));
        }
        RadEncoding e{};
        const bool known = weight_enc(b, nm.f("ksr.blk.0.attn_qkv.weight"), &e);
        g.w_bf16 = known && rad_enc_is(&e, "plain");
        m.i8 = known && (linear_is_w8h(e) || linear_is_wnh(e));
        if (m.i8) m.g8 = linear_w8h_group(e);
        if (!g.w_bf16 && !m.i8) {
            fprintf(stderr, "radiance: kandinskyimagesr: the block linears are neither bf16 nor "
                            "rotated int8 (IQ8R)\n");
            return RAD_E_UNSUPPORTED;
        }
    }

    /* ---- buffers */
    const int64_t D = m.D, T = kTok;
    m.b_cu_lat = decl_b(b, nm.f("ksr.cu_lat"), RAD_I32, { 2 });
    m.b_cu_tok = decl_b(b, nm.f("ksr.cu_tok"), RAD_I32, { 2 });
    if (m.flash) m.b_na_geom = decl_b(b, nm.f("ksr.na_geom"), RAD_I32, { 3 }, RAD_BUF_PERSIST);
    m.b_vin = decl_b(b, nm.f("ksr.vin"), RAD_BF16, { kPx, 3 });
    m.b_mean = decl_b(b, nm.f("ksr.mean"), RAD_BF16, { kLatPx, kC });
    m.b_tok = decl_b(b, nm.f("ksr.tok"), RAD_BF16, { T, 4 * kC });
    m.b_h = decl_b(b, nm.f("ksr.h"), RAD_BF16, { T, D });
    m.b_z = decl_b(b, nm.f("ksr.z"), RAD_BF16, { T, D });
    m.b_ao = decl_b(b, nm.f("ksr.ao"), RAD_BF16, { T, D });
    m.b_pred = decl_b(b, nm.f("ksr.pred"), RAD_BF16, { T, 4 * kC });
    m.b_predl = decl_b(b, nm.f("ksr.pred_lat"), RAD_BF16, { kLatPx, kC });
    m.b_dec_in = decl_b(b, nm.f("ksr.dec_in"), RAD_BF16, { kLatPx, kC });
    m.b_out = decl_b(b, nm.f("image_out"), RAD_F32, { kPx, 3 }, RAD_BUF_PERSIST);
    m.a_z.x = m.b_z;
    RAD_ARCH_TRY(m.a_z.declare_pair(b, nm, g, "ksr.z", D, 0, m.i8, m.g8, "had_quant_act_i8g"));
    if (!m.flash) {
        m.b_qkv = decl_b(b, nm.f("ksr.qkv"), RAD_BF16, { T, 3 * D });
        m.b_att = decl_b(b, nm.f("ksr.att"), RAD_BF16, { T, D });
        m.b_ff = decl_b(b, nm.f("ksr.ff"), RAD_BF16, { T, m.ff });
        m.a_att.x = m.b_att;
        m.a_ff.x = m.b_ff;
        RAD_ARCH_TRY(m.a_att.declare_pair(b, nm, g, "ksr.att", D, 0, m.i8, m.g8,
                                          "had_quant_act_i8g"));
        RAD_ARCH_TRY(m.a_ff.declare_pair(b, nm, g, "ksr.ffq", m.ff, 0, m.i8, m.g8,
                                         "had_quant_act_i8g"));
    }

    m.op_cu_lat = rw(b, RAD_OP(b, "iota", RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("start", 0),
                                                    RAD_INT("step", kLatPx)),
                               RAD_NOWEIGHTS), {}, { m.b_cu_lat });
    m.op_cu_tok = rw(b, RAD_OP(b, "iota", RAD_PARAMS(RAD_RANGE("M", 1, 2), RAD_INT("start", 0),
                                                    RAD_INT("step", kTok)),
                               RAD_NOWEIGHTS), {}, { m.b_cu_tok });
    m.op_vin = rw(b, RAD_OP(b, "chan_affine",
                            RAD_PARAMS(RAD_RANGE("M", 1, kPx), RAD_INT("n", 3), RAD_STR("mul", "2 2 2"),
                                       RAD_STR("add", "-1 -1 -1"), RAD_STR("mode", "fma"),
                                       RAD_STR("dtype", "f32"), RAD_INT("round", 0)),
                            RAD_NOWEIGHTS), {}, { m.b_vin });
    if (!m.op_cu_lat || !m.op_cu_tok || !m.op_vin) return RAD_E_INVAL;
    RAD_ARCH_TRY(declare_vae(b, meta, m, /*is_dec=*/false));
    /* The mode: the encoder's first 16 channels, dense. */
    m.op_mean = rw(b, RAD_OP(b, "cast",
                             RAD_PARAMS(RAD_RANGE("M", 1, kLatPx), RAD_INT("n", kC),
                                        RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                             RAD_NOWEIGHTS), { m.enc_out.buf }, { m.b_mean });
    m.op_unshuffle = rw(b, RAD_OP(b, "pixel_unshuffle",
                                  RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("C", kC), RAD_INT("r", 2),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS), { m.b_mean }, { m.b_tok });
    m.w_in = wt(b, m, nm.f("ksr.in.weight"), "transformer.visual_embeddings.in_layer.weight",
                RAD_BF16, { D, 4 * kC }, kGrpTop);
    m.w_inb = wt(b, m, nm.f("ksr.in.bias"), "transformer.visual_embeddings.in_layer.bias",
                 RAD_BF16, { D }, kGrpTop);
    m.w_pos = wt(b, m, nm.f("ksr.rope_pos"), "transformer.rope_pos", RAD_F32, { 3, T }, kGrpTop);
    m.w_omod = wt(b, m, nm.f("ksr.out.mod"), "transformer.out_layer.mod_table", RAD_BF16,
                  { m.n_baked, 2 * D }, kGrpTop);
    m.w_out = wt(b, m, nm.f("ksr.out.weight"), "transformer.out_layer.out_layer.weight", RAD_BF16,
                 { 4 * kC, D }, kGrpTop);
    m.w_outb = wt(b, m, nm.f("ksr.out.bias"), "transformer.out_layer.out_layer.bias", RAD_BF16,
                  { 4 * kC }, kGrpTop);
    if (!m.w_in || !m.w_inb || !m.w_pos || !m.w_omod || !m.w_out || !m.w_outb) return RAD_E_INVAL;
    m.op_in = rw(b, RAD_OP(b, "gemm_nt_bias",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", D), RAD_INT("K", 4 * kC),
                                      RAD_STR("dtype", "bf16"), RAD_STR("act", "none")),
                           RAD_WEIGHTS(m.w_in, m.w_inb)), { m.b_tok }, { m.b_h });
    if (!m.op_mean || !m.op_unshuffle || !m.op_in) return RAD_E_INVAL;

    for (int l = 0; l < (int)m.n_blk; ++l) {
        if (m.flash && l == kFlashBridge) {
            const int bgrp = 1 + l;
            m.w_bridge = wt(b, m, nm.f("ksr.bridge.weight"), "transformer.bridge.weight", RAD_BF16,
                            { D, D }, bgrp);
            m.w_bridge_b = wt(b, m, nm.f("ksr.bridge.bias"), "transformer.bridge_bias", RAD_F32,
                              { 1, D }, bgrp);
            if (!m.w_bridge || !m.w_bridge_b) return RAD_E_INVAL;
            m.op_bridge = rw(b, RAD_OP(b, "gemm_nt",
                                       RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", D),
                                                  RAD_INT("K", D), RAD_STR("dtype", "bf16")),
                                       RAD_WEIGHTS(m.w_bridge)),
                             { m.b_h }, { m.b_ao });
            m.op_bridge_add = rw(b, RAD_OP(b, "add",
                                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                                      RAD_STR("dtype", "bf16")),
                                           RAD_NOWEIGHTS),
                                 { m.b_h, m.b_ao }, { m.b_h });
            m.op_bridge_bias = bias_add(b, T, D, m.w_bridge_b, m.b_h);
            if (!m.op_bridge || !m.op_bridge_add || !m.op_bridge_bias) return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(declare_block(b, m, m.blk[(size_t)l], l));
    }

    m.op_on = mod_norm(b, m, m.b_h, m.b_z);
    m.op_out = rw(b, RAD_OP(b, "gemm_nt_bias",
                            RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", 4 * kC), RAD_INT("K", D),
                                       RAD_STR("dtype", "bf16"), RAD_STR("act", "none")),
                            RAD_WEIGHTS(m.w_out, m.w_outb)), { m.b_z }, { m.b_pred });
    m.op_shuffle = rw(b, RAD_OP(b, "pixel_shuffle",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("C", kC), RAD_INT("r", 2),
                                           RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS), { m.b_pred }, { m.b_predl });
    /* The Euler step and the scaling, one op a baked timestep: mode - (t / scaling) v. */
    for (int i = 0; i < m.n_baked; ++i) {
        m.op_correct[i] = rw(b, RAD_OP(b, "add_scaled",
                                       RAD_PARAMS(RAD_RANGE("M", 1, kLatPx), RAD_INT("n", kC),
                                                  RAD_F64("alpha", -m.baked[i] / m.scaling),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS), { m.b_mean, m.b_predl }, { m.b_dec_in });
        if (!m.op_correct[i]) return RAD_E_INVAL;
    }
    RAD_ARCH_TRY(declare_vae(b, meta, m, /*is_dec=*/true));
    /* [-1, 1] to [0, 1]; the core clamps each tile before it blends. */
    m.op_rgb = rw(b, RAD_OP(b, "chan_affine",
                            RAD_PARAMS(RAD_RANGE("M", 1, kPx), RAD_INT("n", 3),
                                       RAD_STR("mul", "0.5 0.5 0.5"), RAD_STR("add", "0.5 0.5 0.5"),
                                       RAD_STR("mode", "fma"), RAD_STR("dtype", "bf16"),
                                       RAD_INT("round", 0)),
                            RAD_NOWEIGHTS), { m.dec_out.buf }, { m.b_out });
    if (!m.op_on || !m.op_out || !m.op_shuffle || !m.op_rgb) return RAD_E_INVAL;
    if (m.flash) {
        m.b_wdiff = decl_b(b, nm.f("ksr.wdiff"), RAD_F32, { kPx, 3 });
        m.b_wblur = decl_b(b, nm.f("ksr.wblur"), RAD_F32, { kPx, 3 });
        m.b_wgeom = decl_b(b, nm.f("ksr.wgeom"), RAD_I32, { kWaveLevels, 4 }, RAD_BUF_PERSIST);
        if (!m.b_wdiff || !m.b_wblur || !m.b_wgeom) return RAD_E_INVAL;
        m.op_wsub = rw(b, RAD_OP(b, "add_scaled",
                                 RAD_PARAMS(RAD_RANGE("M", 1, kPx), RAD_INT("n", 3),
                                            RAD_F64("alpha", -1.0), RAD_STR("dtype", "f32")),
                                 RAD_NOWEIGHTS),
                       { m.b_out }, { m.b_wdiff });
        m.op_wblur[0] = rw(b, RAD_OP(b, "wavelet_blur",
                                     RAD_PARAMS(RAD_RANGE("M", 1, kPx), RAD_INT("n", 3),
                                                RAD_STR("dtype", "f32")),
                                     RAD_NOWEIGHTS),
                           { m.b_wdiff, m.b_wgeom }, { m.b_wblur });
        m.op_wblur[1] = rw(b, RAD_OP(b, "wavelet_blur",
                                     RAD_PARAMS(RAD_RANGE("M", 1, kPx), RAD_INT("n", 3),
                                                RAD_STR("dtype", "f32")),
                                     RAD_NOWEIGHTS),
                           { m.b_wblur, m.b_wgeom }, { m.b_wdiff });
        m.op_wadd = rw(b, RAD_OP(b, "add",
                                 RAD_PARAMS(RAD_RANGE("M", 1, kPx), RAD_INT("n", 3),
                                            RAD_STR("dtype", "f32")),
                                 RAD_NOWEIGHTS),
                       { m.b_out, m.b_wblur }, { m.b_out });
        if (!m.op_wsub || !m.op_wblur[0] || !m.op_wblur[1] || !m.op_wadd) return RAD_E_INVAL;
    }

    RadImageFilterDecl d{};
    d.name = "kandinsky-imagesr";
    d.scale = 4;
    d.scales = (1u << 1) | (1u << 2) | (1u << 4);
    d.tile = (int32_t)kTile;
    d.halo = 0;
    d.max_pixels = 0;
    d.image_out = m.b_out;
    d.input = RAD_FILTER_INPUT_PRESCALED;
    d.blend = RAD_FILTER_BLEND_HANN;
    d.overlap = 25;
    d.levels = (int32_t)kLevels;
    d.default_level = (int32_t)kDefaultLevel;
    RAD_ARCH_TRY(rad_declare_image_filter(b, &d));
    if (m.flash) {
        rad_note(b, "Kandinsky ImageSR Flash: %lld blocks of %lld (%lld..%lld heads, FFN "
                    "%lld..%lld, %lldx%lld neighborhood attention, bridge at %lld), %s linears, "
                    "%d baked timesteps; x1/x2/x4 over 1024-pixel tiles, Hann-blended at 25%%",
                 (long long)m.n_blk, (long long)D, (long long)min_head, (long long)max_head,
                 (long long)min_ff, (long long)max_ff, (long long)kFlashWindow,
                 (long long)kFlashWindow, (long long)kFlashBridge,
                 m.i8 ? "rotated int8" : "bf16", m.n_baked);
    } else {
        rad_note(b, "Kandinsky ImageSR: %lld blocks of %lld (%lld heads, FFN %lld), %s linears, %d "
                    "baked timesteps; x1/x2/x4 over 1024-pixel tiles, Hann-blended at 25%%",
                 (long long)m.n_blk, (long long)D, (long long)m.n_head, (long long)m.ff,
                 m.i8 ? "rotated int8" : "bf16", m.n_baked);
    }
    return RAD_OK;
}

/* ================================================================== the pass */
/* Row `row` of a table weight `w` [rows, width], columns [c0, c0 + n). */
static RadOperand wrow(rad_weight w, int64_t width, int64_t row, int64_t c0, int64_t n) {
    RadOperand o = RAD_W(w);
    o.offset = row * width + c0;
    o.rows = 1;
    if (n != width) o.cols = n;
    return o;
}

static RadOperand img(RadCtx* c, rad_buf h, int64_t side, int64_t ch) {
    return RAD_P_T2(rad_buf_ptr(c, h), RAD_BF16, side, side * ch);
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const RadFilterBatch* F = batch->filt_b;
    if (batch->gen != RAD_GEN_PASS_FILTER || !F) {
        rad_step_fail(c, "kandinskyimagesr is an image filter and runs filter passes only");
        return;
    }
    const int sr = scale_row(F->scale);
    if (F->tile != kTile || sr < 0 || F->level < 0 || F->level >= kLevels) {
        rad_step_fail(c, "kandinskyimagesr: a filter pass of another tile, scale or level than "
                         "declared");
        return;
    }
    const int row = m.row_of[sr][F->level];
    const int64_t D = m.D, T = kTok;
    const RadOperand cu_tok = brows(m.b_cu_tok, 2);
    if (m.flash && rad_memcpy_async(rad_buf_ptr(c, m.b_na_geom), kNaGeom, sizeof(kNaGeom),
                                    rad_stream(c)) < 0) {
        rad_step_fail(c, "kandinskyimagesr: neighborhood geometry upload failed");
        return;
    }
    RAD_ISSUE_N(c, m.op_cu_lat, 2, brows(m.b_cu_lat, 2));
    RAD_ISSUE_N(c, m.op_cu_tok, 2, cu_tok);
    RAD_ISSUE_N(c, m.op_vin, kPx, RAD_P_T2(F->pixels, RAD_F32, kPx, 3), brows(m.b_vin, kPx));
    m.enc.issue(c, kTile, kTile, brows(m.b_cu_lat, 2), nullptr);
    RAD_ISSUE_N(c, m.op_mean, kLatPx, bcol(m.enc_out.buf, 0, kC, kLatPx), brows(m.b_mean, kLatPx));
    RAD_ISSUE_N(c, m.op_unshuffle, T, img(c, m.b_mean, kLat, kC), img(c, m.b_tok, kGrid, 4 * kC));
    RAD_ISSUE_N(c, m.op_in, T, brows(m.b_tok, T), RAD_W(m.w_in), RAD_W(m.w_inb), RAD_NONE,
                brows(m.b_h, T));
    const RadOperand pos = RAD_W(m.w_pos);
    for (int l = 0; l < (int)m.blk.size(); ++l) {
        if (m.flash && l == kFlashBridge) {
            RAD_ISSUE_N(c, m.op_bridge, T, brows(m.b_h, T), RAD_W(m.w_bridge), brows(m.b_ao, T));
            RAD_ISSUE_N(c, m.op_bridge_add, T, brows(m.b_h, T), brows(m.b_ao, T), brows(m.b_h, T));
            RAD_ISSUE_N(c, m.op_bridge_bias, T, brows(m.b_h, T), RAD_W(m.w_bridge_b),
                        brows(m.b_h, T));
        }
        const Block& B = m.blk[(size_t)l];
        const int64_t inner = B.inner;
        RAD_ISSUE_N(c, B.op_n1, T, RAD_NONE, RAD_NONE, wrow(B.w_mod, 6 * D, row, 0, 2 * D),
                    RAD_NONE, cu_tok, brows(m.b_h, T), brows(m.b_z, T));
        B.q_z1.step_n(c, T);
        B.qkv.step(c, m.a_z, B.b_qkv, T);
        RAD_ISSUE_N(c, B.op_qkvb, T, brows(B.b_qkv, T), RAD_W(B.w_qkvb), brows(B.b_qkv, T));
        RAD_ISSUE_N(c, B.op_qkr, T, brows(B.b_qkv, T), pos, RAD_W(B.w_qn), RAD_W(B.w_kn));
        if (m.flash)
            RAD_ISSUE_N(c, B.op_attn, T, bcol(B.b_qkv, 0, inner, T), bcol(B.b_qkv, inner, inner, T),
                        bcol(B.b_qkv, 2 * inner, inner, T), brows(m.b_na_geom, 3),
                        brows(B.b_att, T));
        else
            RAD_ISSUE_N(c, B.op_attn, T, bcol(B.b_qkv, 0, inner, T), bcol(B.b_qkv, inner, inner, T),
                        bcol(B.b_qkv, 2 * inner, inner, T), cu_tok, brows(B.b_att, T));
        B.q_att.step_n(c, T);
        B.o.step(c, B.a_att, m.b_ao, T);
        RAD_ISSUE_N(c, B.op_ob, T, brows(m.b_ao, T), RAD_W(B.w_ob), brows(m.b_ao, T));
        RAD_ISSUE_N(c, B.op_g1, T, brows(m.b_ao, T), wrow(B.w_mod, 6 * D, row, 2 * D, D), cu_tok,
                    brows(m.b_h, T));
        RAD_ISSUE_N(c, B.op_xb, T, brows(m.b_h, T), wrow(B.w_xb, D, row, 0, D), brows(m.b_h, T));
        RAD_ISSUE_N(c, B.op_n2, T, RAD_NONE, RAD_NONE, wrow(B.w_mod, 6 * D, row, 3 * D, 2 * D),
                    RAD_NONE, cu_tok, brows(m.b_h, T), brows(m.b_z, T));
        B.q_z2.step_n(c, T);
        B.up.step(c, m.a_z, B.b_ff, T);
        RAD_ISSUE_N(c, B.op_gelu, T, brows(B.b_ff, T), brows(B.b_ff, T));
        B.q_ff.step_n(c, T);
        B.down.step(c, B.a_ff, m.b_ao, T);
        RAD_ISSUE_N(c, B.op_g2, T, brows(m.b_ao, T), wrow(B.w_mod, 6 * D, row, 5 * D, D), cu_tok,
                    brows(m.b_h, T));
    }
    RAD_ISSUE_N(c, m.op_on, T, RAD_NONE, RAD_NONE, wrow(m.w_omod, 2 * D, row, 0, 2 * D), RAD_NONE,
                cu_tok, brows(m.b_h, T), brows(m.b_z, T));
    RAD_ISSUE_N(c, m.op_out, T, brows(m.b_z, T), RAD_W(m.w_out), RAD_W(m.w_outb), RAD_NONE,
                brows(m.b_pred, T));
    RAD_ISSUE_N(c, m.op_shuffle, T, img(c, m.b_pred, kGrid, 4 * kC), RAD_NONE,
                img(c, m.b_predl, kLat, kC));
    RAD_ISSUE_N(c, m.op_correct[row], kLatPx, brows(m.b_mean, kLatPx), brows(m.b_predl, kLatPx),
                brows(m.b_dec_in, kLatPx));
    m.dec.issue(c, kLat, kLat, brows(m.b_cu_lat, 2), nullptr);
    RAD_ISSUE_N(c, m.op_rgb, kPx, RAD_P_T2(rad_buf_ptr(c, m.dec_out.buf), RAD_BF16, kPx, 3),
                brows(m.b_out, kPx));
    if (m.flash) {
        if (rad_memcpy_async(rad_buf_ptr(c, m.b_wgeom), kWaveGeom, sizeof(kWaveGeom),
                             rad_stream(c)) < 0) {
            rad_step_fail(c, "kandinskyimagesr: wavelet geometry upload failed");
            return;
        }
        RAD_ISSUE_N(c, m.op_wsub, kPx, RAD_P_T2(F->pixels, RAD_F32, kPx, 3), brows(m.b_out, kPx),
                    brows(m.b_wdiff, kPx));
        rad_buf from = m.b_wdiff, to = m.b_wblur;
        for (int i = 0; i < kWaveLevels; ++i) {
            RAD_ISSUE_N(c, m.op_wblur[i & 1], kPx, brows(from, kPx),
                        bcol_at(m.b_wgeom, i, 4, 0, 4, 1), brows(to, kPx));
            std::swap(from, to);
        }
        RAD_ISSUE_N(c, m.op_wadd, kPx, brows(m.b_out, kPx), brows(from, kPx), brows(m.b_out, kPx));
    }
}

/* ================================================================== the probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->gen_rows = kPx;
    out->gen_filter = 1;
    return RAD_OK;
}

}  /* namespace kisr */

RAD_ARCH_PROBE(kisr)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(kisr, "kandinskyimagesr", "", "0.1.0",
                "Kandinsky ImageSR 2.0: one-step diffusion upscaling (x1 enhance, x2, x4) of "
                "Hann-blended 1024-pixel tiles; bf16 or rotated int8 (IQ8R)")
