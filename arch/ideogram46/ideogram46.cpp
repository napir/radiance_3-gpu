/* ideogram46 -- Ideogram 4.6 [dev]: text and up to four reference pictures to an RGB image.
 *
 * ============================== THE MODEL ==============================
 *
 * Three networks behind one prompt (diffusers' Ideogram46Pipeline):
 *
 *   Conditioning network: Qwen3-VL-8B's language model over the prompt in its chat template
 *   (`<|im_start|>user\n{prompt}<|im_end|>\n`, then `<|im_start|>assistant\n` when there are no
 *   pictures), unpadded. The generator reads thirteen hidden states per token (after layers 0, 3,
 *   ..., 33 and 35, the last before the final norm), 53248 values, through an RMS norm and
 *   `llm_cond_proj`.
 *
 *   Denoiser: an 8.7B single-stream diffusion transformer, 34 blocks of 4608 (18 heads of 256)
 *   over one sequence per image: the text, the reference pictures' latents (VAE-encoded at 4 x 4
 *   latent pixels a token, 512 values, through `ref_latent_proj`) and the image (2 x 2, 128
 *   values, through `input_proj`), each row plus two learned role embeddings. A block:
 *
 *     h += tanh(g_msa) RMSNorm2(attn(RMSNorm1(h) (1 + s_msa)))
 *     h += tanh(g_mlp) FFNNorm2(SwiGLU(FFNNorm1(h) (1 + s_mlp)))
 *
 *   the four modulations a linear of the time embedding (no shift), the attention full over the
 *   image's sequence with per-head q/k RMS norms and Qwen3-VL's interleaved three-axis rotary
 *   (sections 24/20/20, theta 5e6): the text at (i, i, i), each picture's grid after it as
 *   Qwen-VL places one, the image at 65536 + (0, h, w) (the core's RAD_GEN_ROPE_QWEN). The time is
 *   1 - sigma: a sinusoid of 1e4 t, an MLP, a projection to 512 and silu, which every
 *   modulation reads; the output layer is a LayerNorm times (1 + a linear of silu of that again).
 *
 *   Since every row changes with the step, nothing is cached as keys: the conditioning pass
 *   leaves each lane's text and reference rows (after their projections and role embeddings) in
 *   its store, and every denoising step runs the blocks over the entries ([text | pictures |
 *   image] each, the core's JOINT_STEP layout).
 *
 *   Decoder: FLUX.2's VAE, 32 channels at 8x; a latent token is 2 x 2 of its pixels, normalised
 *   by the VAE's BatchNorm running statistics.
 *
 * The release samples 12 Euler steps without guidance on a logit-normal schedule whose mean grows
 * with the image's area (the core's ln_* schedule), the model predicting -v.
 *
 * The converter (core/format/checkpoint.cpp, finish_ideogram46) rewrites the pipeline's value
 * orders into the ones these kernels write: latent tokens channel-first (FLUX.2's space-to-depth
 * order, so the VAE's pack and unpack are FLUX.3's), a reference token as two such passes, the
 * thirteen taps side by side, the sinusoid as [cos | sin], and the output layer negated.
 *
 * ============================== WHAT IS QUANTISED ==============================
 *
 * Every linear of the language model and of the DiT's blocks is a LinearQ (rad_linear.h), bf16
 * throughout when the first block's projection is plain, rotated int8 (IQ8R) when it is; the
 * projections, the time MLP, the modulations, the output layer and the VAE stay bf16.
 *
 * ============================== TENSOR PARALLEL ==============================
 *
 * The language model and the DiT blocks split by heads and feed-forward width, one all-reduce
 * after the attention's output and one after the feed-forward (each branch is normed before it is
 * added). Everything else, the VAE included, runs on every rank.
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_text_enc.h>
#include <arch/rad_dit_common.h>
#include <arch/rad_linear.h>
#include <arch/rad_vae2d.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ideogram46 {

using namespace rad::arch;

/* ================================================================== the model's constants */
/* The largest image: 2048 x 2048 pixels, 16384 latent tokens, also the default. The release goes
 * to 4096 x 4096; --image-gen-max-pixels lowers it (Model::max_img), never raises it. */
enum { kMaxImageTokens = 16384 };
/* Reference pictures: four at most, each shrunk to 2048 x 2048 pixels of area when larger
 * (the release allows 20480 reference tokens in all, these 4 x 4096); --image-gen-max-refs
 * lowers the count. A reference token is 32 x 32 pixels. */
enum { kMaxRefs = 4, kRefArea = 2048 * 2048, kRefPx = 32 };
/* The prompt, at most (the release's own bound is 2048). */
enum { kMaxText = 1024 };
/* A reference picture's tokens at most: its area over 32 x 32 and the slack of its sides'
 * rounding. */
static inline int64_t ref_tokens_max() {
    return (int64_t)kRefArea / (kRefPx * kRefPx) * 11 / 10 + 64;
}
static inline int64_t image_tokens(int64_t px) {
    return px > 0 ? std::clamp<int64_t>(px / 256, 1, kMaxImageTokens) : (int64_t)kMaxImageTokens;
}
static inline int64_t cond_rows(int64_t refs) { return kMaxText + refs * ref_tokens_max(); }
/* Images in flight, at most; --max-num-seqs lowers it. Each lane keeps both branches'
 * conditioning (cond_rows() rows apiece). */
enum { kMaxLanes = 2 };
/* The language model's hidden states read: hidden_states[i], the output of layer i - 1. */
static const int kTaps[] = { 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 36 };
enum { kNTaps = 13 };
enum { kText = 0, kRefs = 1, kImage = 2 };
/* Image positions start here on every axis (the pipeline's IMAGE_POSITION_OFFSET). */
enum { kImagePosOffset = 65536 };

/* ================================================================== the model */
struct TeLayer {
    QwenTeLayer base{};
    rad_op op_tap = 0;
    int    tap = -1;
};

struct Block {
    rad_weight w_n1 = 0, w_n2 = 0, w_f1 = 0, w_f2 = 0, w_qn = 0, w_kn = 0, w_mod = 0, b_mod = 0;
    LinearQ    qkv{}, o{}, ff_in{}, ff_out{};
    GateQuant  gq{};
    QuantAct   q_attn{}, q_n{};
    rad_op     op_mod = 0, op_n1 = 0, op_qkr = 0, op_attn = 0, op_ar1 = 0, op_on = 0, op_g1 = 0;
    rad_op     op_n2 = 0, op_ar2 = 0, op_fn = 0, op_g2 = 0;
};

enum : int {
    kGrpCtx    = 1000,
    kGrpVaeEnc = 1100,
    kGrpVaeDec = 1200,
    kGrpDit    = 2000,   /* model-level weights; the blocks kGrpDit + 1.. */
};

struct Model {
    Names nm{""};
    Geom  gt{}, gd{};
    int64_t max_img = kMaxImageTokens, max_refs = kMaxRefs, lanes = kMaxLanes;
    std::string te_pre;
    int64_t adaln = 512;

    /* ---- the language model, the feature norm and projection */
    QwenTeBufs te_buf{};
    rad_weight w_cn = 0, w_cp = 0, b_cp = 0;
    rad_weight w_eimg[2] = {}, w_eref[2] = {};
    rad_op  op_iota = 0, op_cn = 0, op_cp = 0, op_ti0 = 0, op_tr0 = 0, op_store_t = 0;
    rad_buf b_tidx = 0, b_taps = 0, b_ctx = 0;
    std::vector<TeLayer> te;

    /* ---- the reference pictures: the encoder, its mode, two space-to-depth passes with the
     * BatchNorm between them, the projection */
    Vae     enc{};
    VImg    enc_q{};
    rad_weight w_bnm = 0, w_bnv = 0, w_xr = 0, b_xr = 0;
    rad_op  op_enc_mode = 0, op_enc_zero = 0, op_enc_s2d = 0, op_enc_bn = 0, op_enc_zero2 = 0,
            op_enc_s2d2 = 0, op_xr = 0, op_ri0 = 0, op_rr1 = 0, op_store_r = 0, op_ecu = 0;
    rad_buf b_emode = 0, b_epack = 0, b_elat = 0, b_epack2 = 0, b_eemb = 0, b_ecu = 0;
    double  bn_eps = 1e-4;

    /* ---- the time and every modulation */
    rad_weight w_t1 = 0, b_t1 = 0, w_t2 = 0, b_t2 = 0, w_ad = 0, b_ad = 0, w_fs = 0, b_fs = 0;
    rad_op  op_t = 0, op_tp = 0, op_t1 = 0, op_ts = 0, op_t2 = 0, op_ad = 0, op_ads = 0,
            op_ads2 = 0, op_fs = 0, op_sszero = 0, op_ss1 = 0, op_ss2 = 0, op_zero = 0;
    rad_buf b_t = 0, b_tp = 0, b_e1 = 0, b_e1s = 0, b_tc = 0, b_ad0 = 0, b_adin = 0, b_adin2 = 0,
            b_fsc = 0, b_mod = 0, b_ss = 0, b_zero = 0;

    /* ---- the DiT */
    int64_t C = 128;
    rad_weight w_xi = 0, b_xi = 0, w_pout = 0, b_pout = 0;
    rad_op  op_randn = 0, op_lgather = 0, op_xi = 0, op_ii1 = 0, op_ir0 = 0, op_gtxt = 0,
            op_join = 0, op_gimg = 0, op_nout = 0, op_pout = 0, op_euler = 0;
    rad_buf b_lat = 0, b_xc = 0, b_h = 0, b_qkv = 0, b_o = 0, b_on = 0, b_gu = 0, b_f = 0,
            b_hi = 0, b_fz = 0, b_v = 0;
    ActQ  a_hm{}, a_attn{}, a_ffn{};
    std::vector<Block> blocks;
    LinearQ qkv0{};
    bool      i8 = false, norm_i8 = false;
    int64_t   g8 = RAD_SCALE_GROUP;

    /* ---- per-image state and conditioning store (PERSIST) */
    rad_buf b_state = 0, b_prev = 0, b_store = 0;

    /* ---- the decoder */
    Vae     dec{};
    VImg    dec_out{};
    rad_op  op_dbn = 0, op_dzero = 0, op_unpack = 0, op_cu4 = 0, op_rgb = 0;
    rad_buf b_dl = 0, b_decin = 0, b_cu4 = 0, b_img = 0;
};

static Model g_model[MAX_SLOTS];

/* ================================================================== check_format */
static int check_format(const RadModelMeta* meta) {
    const char* arch = rad_meta_gets(meta, "pipeline._class_name", "");
    if (std::strcmp(arch, "Ideogram46Pipeline") != 0) {
        fprintf(stderr, "radiance: ideogram46: the container's pipeline is '%s', not Ideogram "
                        "4.6's\n", arch);
        return RAD_E_UNSUPPORTED;
    }
    if (rad_meta_geti(meta, "transformer.radiance_layout", 0) != 1) {
        fprintf(stderr, "radiance: ideogram46: the container's values are in the pipeline's own "
                        "orders; convert it with this release's rad-convert\n");
        return RAD_E_UNSUPPORTED;
    }
    if (rad_meta_geti(meta, "transformer.in_channels", 128) != 128 ||
        rad_meta_geti(meta, "transformer.ref_in_channels", 512) != 512 ||
        rad_meta_geti(meta, "vae.latent_channels", 32) != 32 ||
        rad_meta_geti(meta, "transformer.text_taps", kNTaps) != kNTaps) {
        fprintf(stderr, "radiance: ideogram46: the DiT must read 128-value image tokens and "
                        "512-value reference tokens of a 32-channel VAE, and 13 text taps\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* A bf16 linear with a bias, replicated, with its access and group. */
static rad_op dense_b(RadBuilder* b, Model& m, const char* dn, const char* src, int64_t N,
                      int64_t K, int64_t rows, rad_buf in, rad_buf out, rad_weight* w,
                      rad_weight* bias, int access, int grp) {
    return dit_dense_bias(b, m.nm, dn, src, N, K, rows, in, out, w, bias, access, grp);
}

/* y = x + t (a [1, n] row of an embedding table), in place over `rows` rows. */
static rad_op row_add(RadBuilder* b, int64_t rows, int64_t n, rad_weight t, rad_buf x) {
    return rw(b, RAD_OP(b, "table_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_INT("L", 1),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(t)),
              { x }, { x });
}

/* One row of an [rows, n] checkpoint table as its own [1, n] weight. */
static rad_weight table_row(RadBuilder* b, Names& nm, const char* dn, const char* src, int row,
                            int64_t n, int access, int grp) {
    if (map_rows(b, dn, { { src, row, 1 } }) < 0) return 0;
    return decl_w(b, dn, RAD_BF16, { 1, n }, access, RAD_SHARD_NONE, grp_layer(grp));
}

/* ================================================================== declare */
static int declare_te(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gt;
    Names& nm = m.nm;
    const int64_t T = kMaxText, E = g.n_embd, F = kNTaps * E, D = m.gd.n_embd;
    char sections[48];
    qwen_te_mrope_sections(meta, sections);
    QwenTeCfg cfg{};
    cfg.ckpt_pre       = m.te_pre.c_str();
    cfg.mrope_sections = sections;
    cfg.max_tok        = T;
    cfg.linear_max_tok = T;
    cfg.use_cross_attn = false;
    cfg.shard_tp       = true;
    cfg.use_pair       = true;
    cfg.i8             = m.i8;
    cfg.g8             = m.g8;
    RAD_ARCH_TRY(m.te_buf.declare(b, nm, g, cfg));
    m.b_taps = decl_b(b, nm.f("te.taps"), RAD_BF16, { T, F });
    m.b_tidx = decl_b(b, nm.f("te.rows"), RAD_I32, { T });
    m.op_iota = iota_op(b, T, 0, 1, m.b_tidx);
    const int n_run = kTaps[kNTaps - 1];
    if (g.n_layer < n_run) {
        fprintf(stderr, "radiance: ideogram46: the text encoder has %lld layers; its last tap is "
                        "after layer %d\n", (long long)g.n_layer, n_run);
        return RAD_E_INVAL;
    }
    if (F != rad_meta_geti(meta, "transformer.llm_features_dim", 53248)) {
        fprintf(stderr, "radiance: ideogram46: the DiT reads %lld-wide text features and %d taps "
                        "of the text encoder are %lld\n",
                (long long)rad_meta_geti(meta, "transformer.llm_features_dim", 0), kNTaps,
                (long long)F);
        return RAD_E_INVAL;
    }
    m.te.resize((size_t)n_run);
    for (int l = 0; l < n_run; ++l) {
        TeLayer& L = m.te[(size_t)l];
        for (int t = 0; t < kNTaps; ++t) if (kTaps[t] == l + 1) L.tap = t;
        RAD_ARCH_TRY(L.base.declare(b, nm, g, m.te_buf, cfg, l));
        if (L.tap >= 0) {
            L.op_tap = rows_op(b, "gather_rows", T, E, { m.te_buf.b_tx, m.b_tidx }, { m.b_taps });
            if (!L.op_tap) return RAD_E_INVAL;
        }
    }
    /* ---- the feature norm (in place), the projection, the role embeddings, into the store */
    m.w_cn = wcopy(b, nm.f("ctx.norm.weight"), nm.ckpt("transformer.llm_cond_norm.weight"),
                   RAD_BF16, { F }, RAD_ACCESS_PER_REQUEST, kGrpCtx);
    if (!m.w_cn) return RAD_E_INVAL;
    m.op_cn = rmsnorm_op(b, T, F, 1e-6, m.w_cn, m.b_taps, m.b_taps);
    m.b_ctx = decl_b(b, nm.f("ctx.out"), RAD_BF16, { T, D });
    m.op_cp = dense_b(b, m, "ctx.proj", "transformer.llm_cond_proj", D, F, T, m.b_taps, m.b_ctx,
                      &m.w_cp, &m.b_cp, RAD_ACCESS_PER_REQUEST, kGrpCtx);
    m.op_ti0 = row_add(b, T, D, m.w_eimg[0], m.b_ctx);
    m.op_tr0 = row_add(b, T, D, m.w_eref[0], m.b_ctx);
    m.op_store_t = dit_lane_store(b, T, D, 2 * cond_rows(m.max_refs), "bf16", m.b_ctx, m.b_store);
    return m.te_buf.op_embed && m.op_iota && m.op_cn && m.op_cp && m.op_ti0 && m.op_tr0 &&
                   m.op_store_t
               ? RAD_OK : RAD_E_INVAL;
}

/* FLUX.2's VAE encoder for the reference pictures, its mode, 2 x 2 tokens, the BatchNorm, 2 x 2
 * of those (a 4 x 4 token), and the reference projection into the store. */
static int declare_encoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Vae& v = m.enc;
    Names& nm = m.nm;
    v.nm = &nm;
    v.b = b;
    v.scope = "venc";
    v.down = true;
    v.first_group = kGrpVaeEnc;
    v.base_px = ref_tokens_max() * kRefPx * kRefPx;
    /* The mid-block attends over the 8x grid: four of the pass's 16x tokens a 16x token (the
     * core's picture bounds are in 16 x 16 pixel tokens). */
    m.b_ecu = decl_b(b, nm.f("venc.cu"), RAD_I32, { 2 });
    m.op_ecu = dit_cu_repeat(b, 4, m.b_ecu);
    if (!m.op_ecu) return RAD_E_INVAL;
    std::vector<double> ch = meta_list(meta, "vae.block_out_channels");
    if (ch.empty()) ch = { 128, 256, 512, 512 };
    const int64_t nres = rad_meta_geti(meta, "vae.layers_per_block", 2);
    const int64_t groups = rad_meta_geti(meta, "vae.norm_num_groups", 32);
    const int64_t zc = rad_meta_geti(meta, "vae.latent_channels", 32);
    const double eps = 1e-6;
    const int64_t nb = (int64_t)ch.size();
    VImg x = v.conv(VImg{ 0, 3, 0 }, (int64_t)ch[0], 3, 1, 1, "same", "vae.encoder.conv_in");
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
    x = v.conv(x, 2 * zc, 3, 1, 1, "same", "vae.encoder.conv_out");
    m.enc_q = v.conv(x, 2 * zc, 1, 1, 1, "same", "vae.quant_conv");
    if (!m.enc_q.buf) return RAD_E_INVAL;
    RAD_ARCH_TRY(v.attn_reads(m.b_ecu));
    /* The mode (the first zc channels) as a dense image; its 2 x 2 tokens (a plain
     * space-to-depth into c 4 + 2 i + j); the BatchNorm in that order; 2 x 2 of those tokens. */
    const int64_t px8 = v.px_at(m.enc_q.lvl), tok16 = (px8 + 3) / 4, tok32 = (tok16 + 3) / 4;
    m.b_emode  = decl_b(b, nm.f("venc.mode"), RAD_BF16, { px8, zc });
    m.b_epack  = decl_b(b, nm.f("venc.pack"), RAD_BF16, { tok16, 4 * zc });
    m.b_elat   = decl_b(b, nm.f("venc.lat"), RAD_BF16, { tok16, 4 * zc });
    m.b_epack2 = decl_b(b, nm.f("venc.pack2"), RAD_BF16, { tok32, 16 * zc });
    m.b_eemb   = decl_b(b, nm.f("venc.emb"), RAD_BF16, { tok32, m.gd.n_embd });
    std::string ones, zeros;
    for (int64_t k = 0; k < zc; ++k) { ones += k ? " 1" : "1"; zeros += k ? " 0" : "0"; }
    static thread_local std::string s_ones, s_zeros;
    s_ones = ones;
    s_zeros = zeros;
    m.op_enc_mode = rw(b, RAD_OP(b, "chan_affine",
                                 RAD_PARAMS(RAD_RANGE("M", 1, px8), RAD_INT("n", zc),
                                            RAD_STR("mul", s_ones.c_str()),
                                            RAD_STR("add", s_zeros.c_str()), RAD_STR("mode", "fma"),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.enc_q.buf }, { m.b_emode });
    m.op_enc_zero = dit_fill(b, tok16, 4 * zc, 0.0, m.b_epack);
    m.op_enc_s2d = dit_s2d_pack(b, tok16, zc, 4 * zc, m.b_emode, m.b_epack);
    m.w_bnm = wcopy(b, nm.f("vae.bn.mean"), nm.ckpt("vae.bn.running_mean"), RAD_BF16, { 4 * zc },
                    RAD_ACCESS_PER_REQUEST, kGrpVaeEnc);
    m.w_bnv = wcopy(b, nm.f("vae.bn.var"), nm.ckpt("vae.bn.running_var"), RAD_BF16, { 4 * zc },
                    RAD_ACCESS_PER_REQUEST, kGrpVaeEnc);
    m.bn_eps = rad_meta_getf(meta, "vae.batch_norm_eps", 1e-4);
    m.op_enc_bn = rw(b, RAD_OP(b, "chan_stats",
                               RAD_PARAMS(RAD_RANGE("M", 1, tok16), RAD_INT("n", 4 * zc),
                                          RAD_STR("mode", "norm"), RAD_INT("var", 1),
                                          RAD_F64("eps", m.bn_eps), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(m.w_bnm, m.w_bnv)),
                     { m.b_epack }, { m.b_elat });
    m.op_enc_zero2 = dit_fill(b, tok32, 16 * zc, 0.0, m.b_epack2);
    m.op_enc_s2d2 = dit_s2d_pack(b, tok32, 4 * zc, 16 * zc, m.b_elat, m.b_epack2);
    const int64_t D = m.gd.n_embd;
    m.op_xr = dense_b(b, m, "dit.x_ref", "transformer.ref_latent_proj", D, 16 * zc, tok32,
                      m.b_epack2, m.b_eemb, &m.w_xr, &m.b_xr, RAD_ACCESS_PER_REQUEST, kGrpDit);
    m.op_ri0 = row_add(b, tok32, D, m.w_eimg[0], m.b_eemb);
    m.op_rr1 = row_add(b, tok32, D, m.w_eref[1], m.b_eemb);
    m.op_store_r = dit_lane_store(b, tok32, D, 2 * cond_rows(m.max_refs), "bf16", m.b_eemb,
                                  m.b_store);
    return m.op_enc_mode && m.op_enc_zero && m.op_enc_s2d && m.w_bnm && m.w_bnv && m.op_enc_bn &&
                   m.op_enc_zero2 && m.op_enc_s2d2 && m.op_xr && m.op_ri0 && m.op_rr1 &&
                   m.op_store_r
               ? RAD_OK : RAD_E_INVAL;
}

/* The modulated norm into the next linear's input: codes for block-fp8 and, where the rotating
 * twin is served, for rotated int8; the bf16 plane for bf16 and for rotated int8 without the twin,
 * whose codes Block::q_n then takes from it. */
static rad_op mod_norm_in(RadBuilder* b, const Model& m, int64_t rows, rad_weight w) {
    const Geom& g = m.gd;
    const bool q = (!g.w_bf16 && !m.i8) || m.norm_i8;
    rad_op op = q ? RAD_OP(b, m.norm_i8 ? "rms_mod_had_quant_i8g" : "rms_mod_quant_fp8",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                      RAD_F64("eps", g.eps),
                                      RAD_INT("group", m.norm_i8 ? m.g8 : (int64_t)RAD_SCALE_GROUP),
                                      RAD_INT("gated", 0), RAD_STR("dtype", "bf16"),
                                      RAD_STR("norm", "rms")),
                           RAD_WEIGHTS(w))
                  : RAD_OP(b, "rms_mod",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", g.n_embd),
                                      RAD_F64("eps", g.eps), RAD_INT("gated", 0),
                                      RAD_STR("dtype", "bf16"), RAD_STR("norm", "rms")),
                           RAD_WEIGHTS(w));
    if (!op) return op;
    return q ? rw(b, op, { m.b_ss, m.b_h }, { m.a_hm.cq(), m.a_hm.cs() })
             : rw(b, op, { m.b_ss, m.b_h }, { m.a_hm.x });
}

/* An RMS norm with a gain times (1 + a sequence's scale row), no shift: rms_mod over a
 * [zero | scale] table, or over an all-zero one for a plain gained norm rounded as the
 * reference's (the norm, then the gain, each rounded). */
static rad_op mod_norm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, rad_buf x,
                       rad_buf table, rad_buf z) {
    return rw(b, RAD_OP(b, "rms_mod",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", m.gd.n_embd),
                                   RAD_F64("eps", m.gd.eps), RAD_INT("gated", 0),
                                   RAD_STR("dtype", "bf16"), RAD_STR("norm", "rms")),
                        RAD_WEIGHTS(w)),
              { x, table }, { z });
}

static int declare_block(RadBuilder* b, Model& m, Block& B, int i, int grp, int64_t rows,
                         const char* sections) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t D = g.n_embd, qd = g.q_dim(), hd = g.head_dim, S = g.max_seqs;
    const char* pre = nm.ckpt("transformer.layers.%d", i);
    const char* dn = nm.f("dit.blk.%d", i);
    auto norm_w = [&](const char* name) {
        return wcopy(b, nm.f("%s.%s.weight", dn, name), nm.ckpt("%s.%s.weight", pre, name),
                     RAD_BF16, { D }, RAD_ACCESS_PER_TOKEN, grp);
    };
    B.w_n1 = norm_w("attention_norm1");
    B.w_n2 = norm_w("attention_norm2");
    B.w_f1 = norm_w("ffn_norm1");
    B.w_f2 = norm_w("ffn_norm2");
    B.w_qn = wcopy(b, nm.f("%s.q_norm.weight", dn), nm.ckpt("%s.attention.norm_q.weight", pre),
                   RAD_F32, { hd }, RAD_ACCESS_PER_TOKEN, grp);
    B.w_kn = wcopy(b, nm.f("%s.k_norm.weight", dn), nm.ckpt("%s.attention.norm_k.weight", pre),
                   RAD_F32, { hd }, RAD_ACCESS_PER_TOKEN, grp);
    if (!B.w_n1 || !B.w_n2 || !B.w_f1 || !B.w_f2 || !B.w_qn || !B.w_kn) return RAD_E_INVAL;
    /* The modulation, block i's S rows of the shared table: (scale_msa, gate_msa, scale_mlp,
     * gate_mlp). */
    B.op_mod = dense_b(b, m, nm.f("%s.mod", dn), nm.ckpt("%s.adaln_modulation", pre), 4 * D,
                       m.adaln, S, m.b_adin, m.b_mod, &B.w_mod, &B.b_mod, RAD_ACCESS_PER_TOKEN,
                       grp);
    B.op_n1 = mod_norm_in(b, m, rows, B.w_n1);
    if (m.i8 && m.a_hm.q8_fed && !m.norm_i8) RAD_ARCH_TRY(B.q_n.declare(b, g, m.a_hm, D));
    RAD_ARCH_TRY(B.qkv.declare(b, nm, g, nm.f("%s.attn_qkv", dn), 3 * qd, D, RAD_SHARD_ROW,
                               grp_layer(grp),
                               { nm.ckpt("%s.attention.to_q.weight", pre),
                                 nm.ckpt("%s.attention.to_k.weight", pre),
                                 nm.ckpt("%s.attention.to_v.weight", pre) },
                               m.a_hm, m.b_qkv, rows, { qd, qd, qd }));
    B.op_qkr = rw(b, RAD_OP(b, "qk_norm_rope",
                            RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", hd),
                                       RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head),
                                       RAD_F64("theta", g.theta), RAD_F64("eps", 1e-5),
                                       RAD_STR("mode", "imrope"), RAD_INT("rotary_dim", hd),
                                       RAD_STR("sections", sections)),
                            RAD_WEIGHTS(B.w_qn, B.w_kn)),
                  { m.b_qkv }, { m.b_qkv });
    /* max_seqlen names the longest entry (the row bound): head 256 past 32 rows is the wide
     * kernel, whose grid it sizes; the blocks past an entry's own length return at once. */
    B.op_attn = dit_attn_dense(b, "attn_dense", rows, hd, 1, 0, { m.b_qkv }, m.a_attn.x, rows);
    RAD_ARCH_TRY(B.q_attn.declare(b, g, m.a_attn, qd));
    RAD_ARCH_TRY(B.o.declare(b, nm, g, nm.f("%s.attn_output", dn), D, qd, RAD_SHARD_COL,
                             grp_layer(grp), { nm.ckpt("%s.attention.to_out.0.weight", pre) },
                             m.a_attn, m.b_o, rows));
    B.op_ar1 = decl_all_reduce_tp(b, g, m.b_o, rows);
    B.op_on = mod_norm(b, m, rows, B.w_n2, m.b_o, m.b_zero, m.b_on);
    B.op_g1 = dit_gate_add(b, rows, D, "tanh", { m.b_on, m.b_mod, m.b_h }, m.b_h);
    B.op_n2 = mod_norm_in(b, m, rows, B.w_f1);
    RAD_ARCH_TRY(B.ff_in.declare(b, nm, g, nm.f("%s.ffn_in", dn), 2 * g.n_ff, D, RAD_SHARD_ROW,
                                 grp_layer(grp),
                                 { nm.ckpt("%s.feed_forward.w1.weight", pre),
                                   nm.ckpt("%s.feed_forward.w3.weight", pre) },
                                 m.a_hm, m.b_gu, rows, { g.n_ff, g.n_ff }));
    RAD_ARCH_TRY(B.gq.declare(b, g, m.b_gu, m.a_ffn, g.n_ff, "silu", rows, true));
    RAD_ARCH_TRY(B.ff_out.declare(b, nm, g, nm.f("%s.ffn_out", dn), D, g.n_ff, RAD_SHARD_COL,
                                  grp_layer(grp), { nm.ckpt("%s.feed_forward.w2.weight", pre) },
                                  m.a_ffn, m.b_f, rows));
    B.op_ar2 = decl_all_reduce_tp(b, g, m.b_f, rows);
    B.op_fn = mod_norm(b, m, rows, B.w_f2, m.b_f, m.b_zero, m.b_on);
    B.op_g2 = dit_gate_add(b, rows, D, "tanh", { m.b_on, m.b_mod, m.b_h }, m.b_h);
    return B.op_mod && B.op_n1 && B.op_qkr && B.op_attn && B.op_on && B.op_g1 && B.op_n2 &&
                   B.op_fn && B.op_g2
               ? RAD_OK : RAD_E_INVAL;
}

static int declare_dit(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, S = g.max_seqs, D = g.n_embd, C = m.C, A = m.adaln;
    const int gx = kGrpDit;
    const int64_t NI = std::min<int64_t>(T, 2 * m.max_img);
    const int64_t nl = rad_meta_geti(meta, "transformer.num_layers", 34);

    /* ---- the role embeddings: rows of the two [2, D] tables */
    for (int k = 0; k < 2; ++k) {
        m.w_eimg[k] = table_row(b, nm, nm.f("dit.e_img.%d", k),
                                nm.ckpt("transformer.embed_image_indicator.weight"), k, D,
                                RAD_ACCESS_PER_TOKEN, gx);
        m.w_eref[k] = table_row(b, nm, nm.f("dit.e_ref.%d", k),
                                nm.ckpt("transformer.reference_latent_indicator.weight"), k, D,
                                RAD_ACCESS_PER_TOKEN, gx);
        if (!m.w_eimg[k] || !m.w_eref[k]) return RAD_E_INVAL;
    }

    /* ---- the time: t = 1 - sigma (f32), its [cos | sin] sinusoid of 1e4 bf16(t) at the
     * pipeline's frequencies exp(-ln(1e4) i / (h - 1)), the MLP, adaln_in = silu(adaln_proj) */
    const int64_t h = D / 2;
    m.b_t    = decl_b(b, nm.f("dit.t"), RAD_F32, { S });
    m.b_tp   = decl_b(b, nm.f("dit.tp"), RAD_BF16, { S, D });
    m.b_e1   = decl_b(b, nm.f("dit.e1"), RAD_BF16, { S, D });
    m.b_e1s  = decl_b(b, nm.f("dit.e1s"), RAD_BF16, { S, D });
    m.b_tc   = decl_b(b, nm.f("dit.tc"), RAD_BF16, { S, D });
    m.b_ad0  = decl_b(b, nm.f("dit.ad0"), RAD_BF16, { S, A });
    m.b_adin = decl_b(b, nm.f("dit.adin"), RAD_BF16, { S, A });
    m.b_adin2 = decl_b(b, nm.f("dit.adin2"), RAD_BF16, { S, A });
    m.b_fsc  = decl_b(b, nm.f("dit.fscale"), RAD_BF16, { S, D });
    m.op_t = rw(b, RAD_OP(b, "chan_affine",
                          RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", 1), RAD_STR("mul", "-1"),
                                     RAD_STR("add", "1"), RAD_STR("mode", "fma"),
                                     RAD_INT("round", 0), RAD_STR("dtype", "f32")),
                          RAD_NOWEIGHTS),
                {}, { m.b_t });
    const double mp = std::exp(std::log(1e4) * (double)h / (double)(h - 1));
    m.op_tp = rw(b, RAD_OP(b, "timestep_embed",
                           RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", D),
                                      RAD_F64("scale", 1e4), RAD_F64("max_period", mp),
                                      RAD_INT("round", 2), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_t }, { m.b_tp });
    m.op_t1 = dense_b(b, m, "dit.t1", "transformer.t_embedding.mlp_in", D, D, S, m.b_tp, m.b_e1,
                      &m.w_t1, &m.b_t1, RAD_ACCESS_PER_TOKEN, gx);
    m.op_ts = unary(b, "silu", S, D, m.b_e1, m.b_e1s);
    m.op_t2 = dense_b(b, m, "dit.t2", "transformer.t_embedding.mlp_out", D, D, S, m.b_e1s, m.b_tc,
                      &m.w_t2, &m.b_t2, RAD_ACCESS_PER_TOKEN, gx);
    m.op_ad = dense_b(b, m, "dit.adaln", "transformer.adaln_proj", A, D, S, m.b_tc, m.b_ad0,
                      &m.w_ad, &m.b_ad, RAD_ACCESS_PER_TOKEN, gx);
    m.op_ads = unary(b, "silu", S, A, m.b_ad0, m.b_adin);
    /* The output layer's scale reads silu of adaln_in again. */
    m.op_ads2 = unary(b, "silu", S, A, m.b_adin, m.b_adin2);
    m.op_fs = dense_b(b, m, "dit.final.mod", "transformer.final_layer.adaln_modulation", D, A, S,
                      m.b_adin2, m.b_fsc, &m.w_fs, &m.b_fs, RAD_ACCESS_PER_TOKEN, gx);
    if (!m.op_t || !m.op_tp || !m.op_t1 || !m.op_ts || !m.op_t2 || !m.op_ad || !m.op_ads ||
        !m.op_ads2 || !m.op_fs)
        return RAD_E_INVAL;

    /* ---- every block's modulation, block i's S rows at i S of `mod`, and the norms' tables:
     * `ss` row (i S + e) is [0 | s_msa | 0 | s_mlp], `zero` is [0 | 0] (an unmodulated norm) */
    m.b_mod  = decl_b(b, nm.f("dit.mod"), RAD_BF16, { nl * S, 4 * D });
    m.b_ss   = decl_b(b, nm.f("dit.ss"), RAD_BF16, { nl * S, 4 * D });
    m.b_zero = decl_b(b, nm.f("dit.zero"), RAD_BF16, { S, 2 * D });
    m.op_sszero = dit_fill(b, nl * S, 4 * D, 0.0, m.b_ss);
    m.op_zero = dit_fill(b, S, 2 * D, 0.0, m.b_zero);
    m.op_ss1 = cast_op(b, nl * S, D, "bf16", "bf16", m.b_mod, m.b_ss);
    m.op_ss2 = cast_op(b, nl * S, D, "bf16", "bf16", m.b_mod, m.b_ss);
    if (!m.op_sszero || !m.op_zero || !m.op_ss1 || !m.op_ss2) return RAD_E_INVAL;

    /* ---- the rows: the store's text and pictures and the image's latents through input_proj
     * (and its role embeddings), mode-major in `xc`, then joined entry by entry into `h` */
    m.b_lat = decl_b(b, nm.f("dit.lat"), RAD_BF16, { NI, C });
    m.b_xc  = decl_b(b, nm.f("dit.xc"), RAD_BF16, { T, D });
    m.b_h   = decl_b(b, nm.f("dit.h"), RAD_BF16, { T, D });
    m.op_randn   = dit_randn_lanes(b, NI, C, m.max_img, m.b_state);
    m.op_lgather = dit_lane_gather(b, NI, C, m.max_img, m.b_state, m.b_lat);
    m.op_xi = dense_b(b, m, "dit.x_img", "transformer.input_proj", D, C, NI, m.b_lat, m.b_xc,
                      &m.w_xi, &m.b_xi, RAD_ACCESS_PER_TOKEN, gx);
    m.op_ii1 = row_add(b, NI, D, m.w_eimg[1], m.b_xc);
    m.op_ir0 = row_add(b, NI, D, m.w_eref[0], m.b_xc);
    m.op_gtxt = rows_op(b, "gather_rows", T, D, { m.b_store }, { m.b_xc });
    m.op_join = rows_op(b, "scatter_rows", T, D, { m.b_xc }, { m.b_h });
    if (!m.op_randn || !m.op_lgather || !m.op_xi || !m.op_ii1 || !m.op_ir0 || !m.op_gtxt ||
        !m.op_join)
        return RAD_E_INVAL;

    /* ---- the blocks' buffers */
    const int64_t qd = g.q_dim();
    m.a_hm.x = decl_b(b, nm.f("dit.hm"), RAD_BF16, { T, D });
    RAD_ARCH_TRY(m.a_hm.declare_pair(b, nm, g, "dit.hm", D, 0, m.i8, m.g8, "had_quant_act_i8g"));
    m.b_qkv = decl_b(b, nm.f("dit.qkv"), RAD_BF16, { T, 3 * qd });
    m.a_attn.x = decl_b(b, nm.f("dit.attn"), RAD_BF16, { T, qd });
    RAD_ARCH_TRY(m.a_attn.declare_pair(b, nm, g, "dit.attn", qd, 0, m.i8, m.g8,
                                       "had_quant_act_i8g"));
    m.b_o   = decl_b(b, nm.f("dit.o"), RAD_BF16, { T, D });
    m.b_on  = decl_b(b, nm.f("dit.on"), RAD_BF16, { T, D });
    m.b_gu  = decl_b(b, nm.f("dit.gate_up"), RAD_BF16, { T, 2 * g.n_ff });
    m.a_ffn.x = decl_b(b, nm.f("dit.ffn"), RAD_BF16, { T, g.n_ff });
    RAD_ARCH_TRY(m.a_ffn.declare_pair(b, nm, g, "dit.ffn", g.n_ff, 0, m.i8, m.g8,
                                      "gated_had_quant_i8g"));
    m.b_f   = decl_b(b, nm.f("dit.f"), RAD_BF16, { T, D });

    m.norm_i8 = m.i8 && m.a_hm.q8_fed && rad_op_declared(b, "rms_mod_had_quant_i8g") != 0;
    const std::vector<double> sec = meta_list(meta, "transformer.mrope_section");
    /* Interleaved (Qwen3-VL): frequency i < 3 s_h with i % 3 == 1 reads the height, i < 3 s_w with
     * i % 3 == 2 the width, every other one of the head's head_dim / 2 the first axis; the
     * release's (24, 20, 20) interleaves the first 60 of 128. */
    if (!sec.empty() && (sec.size() != 3 || sec[1] < 0 || sec[2] < 0 ||
                         3 * (int64_t)std::max(sec[1], sec[2]) > g.head_dim / 2)) {
        fprintf(stderr, "radiance: ideogram46: transformer.mrope_section must be three frequency "
                        "counts whose interleaved height and width fit the head\n");
        return RAD_E_INVAL;
    }
    /* The kernel reads the first count only as the total (the sections cover the rotary half):
     * the first axis takes every frequency the interleave leaves, so it is declared as that rest,
     * 88 of the release's 128 (its own 24 counts only the interleaved ones). */
    const int s_h = sec.empty() ? 20 : (int)sec[1], s_w = sec.empty() ? 20 : (int)sec[2];
    const char* sections = nm.f("%d %d %d", (int)(g.head_dim / 2) - s_h - s_w, s_h, s_w);
    m.blocks.resize((size_t)nl);
    for (int64_t i = 0; i < nl; ++i)
        RAD_ARCH_TRY(declare_block(b, m, m.blocks[(size_t)i], (int)i, kGrpDit + 1 + (int)i, T,
                                   sections));

    /* ---- the output: the image rows, LayerNorm times (1 + scale), the (negated) linear, the
     * step */
    m.b_hi = decl_b(b, nm.f("dit.h_img"), RAD_BF16, { NI, D });
    m.b_fz = decl_b(b, nm.f("dit.fz"), RAD_BF16, { NI, D });
    m.b_v  = decl_b(b, nm.f("dit.v"), RAD_BF16, { NI, C });
    m.op_gimg = rows_op(b, "gather_rows", NI, D, { m.b_h }, { m.b_hi });
    m.op_nout = rw(b, RAD_OP(b, "ln_mod",
                             RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", D),
                                        RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_hi, m.b_fsc }, { m.b_fz });
    m.op_pout = dense_b(b, m, "dit.proj_out", "transformer.final_layer.linear", C, D, NI, m.b_fz,
                        m.b_v, &m.w_pout, &m.b_pout, RAD_ACCESS_PER_TOKEN, gx);
    m.op_euler = dit_flow_euler(b, NI, C, m.max_img, m.b_v, m.b_state, m.b_prev);
    return m.op_gimg && m.op_nout && m.op_pout && m.op_euler ? RAD_OK : RAD_E_INVAL;
}

/* FLUX.2's VAE decoder: the latent denormalised by the BatchNorm, unpacked to 32 channels, then
 * GroupNorm residual blocks, the mid-block attention and nearest-neighbour upsampling, run whole
 * on every rank. */
static int declare_decoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Vae& v = m.dec;
    Names& nm = m.nm;
    v.nm = &nm;
    v.b = b;
    v.scope = "vdec";
    v.down = false;
    v.first_group = kGrpVaeDec;
    v.base_px = m.max_img * 4;
    std::vector<double> ch = meta_list(meta, "vae.decoder_block_out_channels");
    if (ch.empty()) ch = meta_list(meta, "vae.block_out_channels");
    if (ch.empty()) ch = { 128, 256, 512, 512 };
    const int64_t nres = rad_meta_geti(meta, "vae.layers_per_block", 2);
    const int64_t groups = rad_meta_geti(meta, "vae.norm_num_groups", 32);
    const int64_t zc = rad_meta_geti(meta, "vae.latent_channels", 32);
    const double eps = 1e-6;
    const int64_t NT = m.max_img;
    m.b_dl = decl_b(b, nm.f("vdec.lat"), RAD_BF16, { NT, 4 * zc });
    m.b_decin = decl_b(b, nm.f("vdec.in"), RAD_BF16, { 4 * NT, zc });
    m.b_cu4 = decl_b(b, nm.f("vdec.cu"), RAD_I32, { 2 });
    m.op_dbn = rw(b, RAD_OP(b, "chan_stats",
                            RAD_PARAMS(RAD_RANGE("M", 1, NT), RAD_INT("n", 4 * zc),
                                       RAD_STR("mode", "denorm"), RAD_INT("var", 1),
                                       RAD_F64("eps", m.bn_eps), RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(m.w_bnm, m.w_bnv)),
                  { m.b_state, m.b_prev }, { m.b_dl });
    m.op_dzero  = dit_fill(b, 4 * NT, zc, 0.0, m.b_decin);
    m.op_unpack = dit_d2s_unpack(b, 4 * NT, 4 * zc, zc, m.b_dl, m.b_decin);
    m.op_cu4    = dit_cu_repeat(b, 4, m.b_cu4);
    if (!m.op_dbn || !m.op_dzero || !m.op_unpack || !m.op_cu4) return RAD_E_INVAL;
    const std::vector<double> rch(ch.rbegin(), ch.rend());
    VImg x{ m.b_decin, zc, 0 };
    if (rad_meta_geti(meta, "vae.use_post_quant_conv", 1))
        x = v.conv(x, zc, 1, 1, 1, "same", "vae.post_quant_conv");
    x = v.conv(x, (int64_t)rch[0], 3, 1, 1, "same", "vae.decoder.conv_in");
    x = v.resblock_gn(x, x.ch, "vae.decoder.mid_block.resnets.0", groups, eps);
    x = v.attention_gn(x, "vae.decoder.mid_block.attentions.0", groups, eps);
    x = v.resblock_gn(x, x.ch, "vae.decoder.mid_block.resnets.1", groups, eps);
    for (size_t i = 0; i < rch.size(); ++i) {
        for (int64_t r = 0; r < nres + 1; ++r)
            x = v.resblock_gn(x, (int64_t)rch[i],
                              nm.f("vae.decoder.up_blocks.%d.resnets.%d", (int)i, (int)r), groups,
                              eps);
        if (i + 1 < rch.size())
            x = v.conv(x, x.ch, 3, 1, 2, "same", nm.f("vae.decoder.up_blocks.%d.upsamplers.0.conv",
                                                      (int)i));
    }
    x = v.gnorm(x, true, "vae.decoder.conv_norm_out", groups, eps);
    m.dec_out = v.conv(x, 3, 3, 1, 1, "same", "vae.decoder.conv_out");
    if (!m.dec_out.buf) return RAD_E_INVAL;
    RAD_ARCH_TRY(v.attn_reads(m.b_cu4));
    const int64_t px = m.max_img * 256;
    m.b_img = decl_b(b, nm.f("image_out"), RAD_U8, { px * 3 }, RAD_BUF_PERSIST);
    m.op_rgb = dit_to_rgba8(b, px, 3, m.dec_out.buf, m.b_img);
    return m.op_rgb ? RAD_OK : RAD_E_INVAL;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(check_format(meta));
    RAD_ARCH_TRY(geom_from(m.gt, meta, ctx, "bf16", RAD_BF16));
    Names& nm = m.nm;
    m.te_pre = std::strstr(rad_meta_gets(meta, "architectures", ""), "ForConditionalGeneration")
                   ? "model.language_model" : "language_model";
    m.max_img = image_tokens(ctx->gen_max_pixels);
    if (ctx->gen_max_refs > 0) m.max_refs = std::min<int64_t>(ctx->gen_max_refs, kMaxRefs);
    if (ctx->max_seqs > 0) m.lanes = std::min<int64_t>(ctx->max_seqs, kMaxLanes);
    m.adaln = rad_meta_geti(meta, "transformer.adaln_dim", 512);

    Geom& gd = m.gd;
    gd = m.gt;
    gd.head_dim   = rad_meta_geti(meta, "transformer.attention_head_dim", 256);
    gd.n_head_all = rad_meta_geti(meta, "transformer.num_attention_heads", 18);
    gd.n_head_kv_all = gd.n_head_all;
    gd.n_embd     = gd.head_dim * gd.n_head_all;
    gd.n_ff_all   = rad_meta_geti(meta, "transformer.intermediate_size", 12288);
    gd.eps        = (float)rad_meta_getf(meta, "transformer.norm_eps", 1e-5);
    gd.theta      = (float)rad_meta_getf(meta, "transformer.rope_theta", 5000000.0);
    gd.n_layer    = rad_meta_geti(meta, "transformer.num_layers", 34);
    RAD_ARCH_TRY(divide_or_fail(gd.n_head_all, gd.world, "transformer.num_attention_heads",
                                &gd.n_head));
    gd.n_head_kv = gd.n_head;
    gd.kv_off = 0;
    RAD_ARCH_TRY(divide_or_fail(gd.n_ff_all, gd.world, "the DiT's feed-forward width", &gd.n_ff));
    m.C = rad_meta_geti(meta, "transformer.in_channels", 128);
    {
        bool plain = false;
        RAD_ARCH_TRY(dit_probe_quant(b, nm, gd, m.qkv0, "dit.blk.0.attn_qkv",
                                     { "transformer.layers.0.attention.to_q.weight",
                                       "transformer.layers.0.attention.to_k.weight",
                                       "transformer.layers.0.attention.to_v.weight" },
                                     &plain, &m.i8, &m.g8));
        gd.w_bf16 = m.gt.w_bf16 = plain;
    }

    const int64_t lane_rows = m.lanes * m.max_img;
    m.b_state = decl_b(b, nm.f("lat_state"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_prev  = decl_b(b, nm.f("lat_preview"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_store = decl_b(b, nm.f("cond_store"), RAD_BF16,
                       { 2 * m.lanes * cond_rows(m.max_refs), gd.n_embd }, RAD_BUF_PERSIST);
    /* The DiT first: the conditioning pass reads its role embeddings. */
    RAD_ARCH_TRY(declare_dit(b, meta, m));
    RAD_ARCH_TRY(declare_te(b, meta, m));
    RAD_ARCH_TRY(declare_encoder(b, meta, m));
    RAD_ARCH_TRY(declare_decoder(b, meta, m));

    if (!ctx->shape_probe) {
        RadGeneratorDecl d{};
        d.name = "ideogram-4.6-dev";
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
        d.tmpl_text = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
        d.tmpl_edit = "<|im_start|>user\n{prompt}<|im_end|>\n";
        d.drop_prefix = "";
        d.latent_channels = m.C;
        d.latent_scale = 16;
        d.size_multiple = 16;
        d.pixel_channels = 3;
        d.slot_rows = 1;
        d.max_tokens = m.max_img;
        d.max_refs = m.max_refs;
        d.cond_opts = 0;
        d.ref_area = kRefArea;
        d.ref_shrink_only = 1;
        d.ref_latent_scale = kRefPx;
        /* 2048 x 2048, or the largest square under --image-gen-max-pixels. */
        const int64_t side = std::min<int64_t>(128, (int64_t)std::sqrt((double)m.max_img));
        d.default_width = side * 16;
        d.default_height = side * 16;
        d.default_steps = 12;
        dit_fill_scheduler(d, meta, 1.0, 0, 0.5, 1.15, 256, 4096);
        d.ln_mu = rad_meta_getf(meta, "pipeline.mu", 1.25);
        d.ln_std = rad_meta_getf(meta, "pipeline.std", 2.25);
        d.ln_alpha = rad_meta_getf(meta, "pipeline.alpha", 0.25);
        d.ln_base_px = 512 * 512;
        d.ln_logsnr_min = -15.0;
        d.ln_logsnr_max = 18.0;
        d.default_cfg = 1.0;
        d.default_negative = "";
        d.max_lanes = m.lanes;
        d.image_out = m.b_img;
        d.cond_rows = cond_rows(m.max_refs);
        d.rope_scheme = RAD_GEN_ROPE_QWEN;
        d.rope_img_offset = kImagePosOffset;
        d.rope_hw_scale = 1.0;
        d.rope_text_l = 0;
        d.pad_multiple = 0;
        d.pad_token = (int32_t)rad_meta_geti(meta, "pad_token_id",
                                            rad_meta_geti(meta, "text_config.pad_token_id", 151643));
        RAD_ARCH_TRY(rad_declare_generator(b, &d));
        RAD_ARCH_TRY(rad_gen_recommend(b, 12, 12, 1.0, 1.0));
    }
    rad_note(b, "rank %d/%d: Ideogram 4.6 -- text encoder %d of %lld layers, DiT %zu blocks "
                "(%lld heads a rank, ff %lld), %s linears",
             m.gt.rank, m.gt.world, kTaps[kNTaps - 1], (long long)m.gt.n_layer, m.blocks.size(),
             (long long)gd.n_head, (long long)gd.n_ff,
             gd.w_bf16 ? "bf16" : m.i8 ? "rotated int8" : "block-fp8");
    return RAD_OK;
}

/* ================================================================== step */
static void step_te(RadCtx* c, const RadBatch* batch, const Model& m) {
    const Geom& g = m.gt;
    const int64_t T = batch->n_tok, E = g.n_embd;
    m.te_buf.step_embed(c, batch->token_ids, T);
    RAD_ISSUE_N(c, m.op_iota, T, brows(m.b_tidx, T));
    const RadOperand pos = praw2(batch->rope_pos, RAD_I32, 3, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, 2);
    for (const TeLayer& L : m.te) {
        L.base.step(c, g, m.te_buf, T, pos, cu, nullptr);
        if (L.tap >= 0)
            RAD_ISSUE_N(c, L.op_tap, T, brows(m.te_buf.b_tx, T), brows(m.b_tidx, T),
                        bcol(m.b_taps, L.tap * E, E, T));
    }
}

/* One picture through the encoder to its normalised 4 x 4 tokens in `epack2` (n tokens). */
static int64_t step_encode(RadCtx* c, const Model& m, const uint16_t* px, int64_t h, int64_t w,
                           const int32_t* px_cu) {
    RAD_ISSUE_N(c, m.op_ecu, 2, praw(px_cu + 1, RAD_I32, 1), brows(m.b_ecu, 2));
    m.enc.issue(c, h, w, brows(m.b_ecu, 2), px);
    const int64_t zc = m.C / 4;
    const int64_t h8 = h / 8, w8 = w / 8, n8 = h8 * w8;
    const int64_t h16 = h8 / 2, w16 = w8 / 2, n16 = h16 * w16;
    const int64_t h32 = h16 / 2, w32 = w16 / 2, n32 = h32 * w32;
    RAD_ISSUE_N(c, m.op_enc_mode, n8, bcol(m.enc_q.buf, 0, zc, n8), brows(m.b_emode, n8));
    RAD_ISSUE_N(c, m.op_enc_zero, n16, brows(m.b_epack, n16));
    RAD_ISSUE_N(c, m.op_enc_s2d, n16, RAD_P_T2(rad_buf_ptr(c, m.b_emode), RAD_BF16, h8, w8 * zc),
                RAD_P_T2(rad_buf_ptr(c, m.b_epack), RAD_BF16, h16, w16 * 4 * zc));
    RAD_ISSUE_N(c, m.op_enc_bn, n16, brows(m.b_epack, n16), RAD_W(m.w_bnm), RAD_W(m.w_bnv),
                brows(m.b_elat, n16));
    RAD_ISSUE_N(c, m.op_enc_zero2, n32, brows(m.b_epack2, n32));
    RAD_ISSUE_N(c, m.op_enc_s2d2, n32,
                RAD_P_T2(rad_buf_ptr(c, m.b_elat), RAD_BF16, h16, w16 * 4 * zc),
                RAD_P_T2(rad_buf_ptr(c, m.b_epack2), RAD_BF16, h32, w32 * 16 * zc));
    return n32;
}

/* The conditioning: the text through the language model, its feature norm and projection, each
 * reference picture through the encoder and its projection, each with its role embeddings, all
 * into every lane's store at this branch. */
static void step_cond(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t T = batch->n_tok, D = m.gd.n_embd, F = kNTaps * m.gt.n_embd;
    const int64_t base = (int64_t)G->branch * cond_rows(m.max_refs);
    const int64_t store_rows = 2 * m.lanes * cond_rows(m.max_refs);
    const RadOperand lanes = praw(G->lane, RAD_I32, G->n_lane);
    step_te(c, batch, m);
    RAD_ISSUE_N(c, m.op_cn, T, brows(m.b_taps, T), RAD_W(m.w_cn), brows(m.b_taps, T));
    RAD_ISSUE_N(c, m.op_cp, T, brows(m.b_taps, T), RAD_W(m.w_cp), RAD_W(m.b_cp), RAD_NONE,
                brows(m.b_ctx, T));
    RAD_ISSUE_N(c, m.op_ti0, T, brows(m.b_ctx, T), RAD_W(m.w_eimg[0]), brows(m.b_ctx, T));
    RAD_ISSUE_N(c, m.op_tr0, T, brows(m.b_ctx, T), RAD_W(m.w_eref[0]), brows(m.b_ctx, T));
    RAD_ISSUE_N(c, m.op_store_t, T, brows(m.b_ctx, T), lanes,
                brow_slice(m.b_store, base, store_rows - base, D));
    (void)F;
    int64_t row = T;
    for (int64_t i = 0; i < G->n_px; ++i) {
        const int32_t off = G->px_h[3 * i], ph = G->px_h[3 * i + 1], pw = G->px_h[3 * i + 2];
        const uint16_t* px = (const uint16_t*)G->px + (int64_t)off * 3;
        const int64_t n = step_encode(c, m, px, ph, pw, G->px_cu + 2 * i);
        RAD_ISSUE_N(c, m.op_xr, n, brows(m.b_epack2, n), RAD_W(m.w_xr), RAD_W(m.b_xr), RAD_NONE,
                    brows(m.b_eemb, n));
        RAD_ISSUE_N(c, m.op_ri0, n, brows(m.b_eemb, n), RAD_W(m.w_eimg[0]), brows(m.b_eemb, n));
        RAD_ISSUE_N(c, m.op_rr1, n, brows(m.b_eemb, n), RAD_W(m.w_eref[1]), brows(m.b_eemb, n));
        RAD_ISSUE_N(c, m.op_store_r, n, brows(m.b_eemb, n), lanes,
                    brow_slice(m.b_store, base + row, store_rows - base - row, D));
        row += n;
    }
}

static void step_denoise(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gd;
    const int64_t N = batch->n_tok, S = batch->n_seq, NI = G->n_img, D = g.n_embd;
    const int64_t nt = G->n_mode_h[kText], nr = G->n_mode_h[kRefs];
    const int64_t nl = (int64_t)m.blocks.size(), qd = g.q_dim();
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const RadOperand icu = praw(G->img_cu, RAD_I32, S + 1);
    const RadOperand lanes = praw(G->lane, RAD_I32, S);
    const int64_t LR = m.lanes * m.max_img;

    /* ---- the time, adaln_in, the output layer's scale, every block's modulation */
    RAD_ISSUE_N(c, m.op_t, S, praw2(G->sigma, RAD_F32, S, 1),
                brows(m.b_t, S));
    RAD_ISSUE_N(c, m.op_tp, S, brows(m.b_t, S), brows(m.b_tp, S));
    RAD_ISSUE_N(c, m.op_t1, S, brows(m.b_tp, S), RAD_W(m.w_t1), RAD_W(m.b_t1), RAD_NONE, brows(m.b_e1, S));
    RAD_ISSUE_N(c, m.op_ts, S, brows(m.b_e1, S), brows(m.b_e1s, S));
    RAD_ISSUE_N(c, m.op_t2, S, brows(m.b_e1s, S), RAD_W(m.w_t2), RAD_W(m.b_t2), RAD_NONE, brows(m.b_tc, S));
    RAD_ISSUE_N(c, m.op_ad, S, brows(m.b_tc, S), RAD_W(m.w_ad), RAD_W(m.b_ad), RAD_NONE, brows(m.b_ad0, S));
    RAD_ISSUE_N(c, m.op_ads, S, brows(m.b_ad0, S), brows(m.b_adin, S));
    RAD_ISSUE_N(c, m.op_ads2, S, brows(m.b_adin, S), brows(m.b_adin2, S));
    RAD_ISSUE_N(c, m.op_fs, S, brows(m.b_adin2, S), RAD_W(m.w_fs), RAD_W(m.b_fs), RAD_NONE,
                brows(m.b_fsc, S));
    for (int64_t i = 0; i < nl; ++i) {
        const Block& B = m.blocks[(size_t)i];
        RAD_ISSUE_N(c, B.op_mod, S, brows(m.b_adin, S), RAD_W(B.w_mod), RAD_W(B.b_mod), RAD_NONE,
                    brow_slice(m.b_mod, i * S, S, 4 * D));
    }
    RAD_ISSUE_N(c, m.op_sszero, nl * S, brows(m.b_ss, nl * S));
    RAD_ISSUE_N(c, m.op_zero, S, brows(m.b_zero, S));
    RAD_ISSUE_N(c, m.op_ss1, nl * S, bcol(m.b_mod, 0, D, nl * S), bcol(m.b_ss, D, D, nl * S));
    RAD_ISSUE_N(c, m.op_ss2, nl * S, bcol(m.b_mod, 2 * D, D, nl * S),
                bcol(m.b_ss, 3 * D, D, nl * S));

    /* ---- the rows, mode-major in `xc`: the store's text and pictures, the image's latents */
    dit_issue_randn_gather(c, m.op_randn, m.op_lgather, NI, S, G, lanes, icu, m.b_state, LR,
                           m.b_lat);
    const RadOperand xi = brow_slice(m.b_xc, nt + nr, NI, D);
    RAD_ISSUE_N(c, m.op_xi, NI, brows(m.b_lat, NI), RAD_W(m.w_xi), RAD_W(m.b_xi), RAD_NONE, xi);
    RAD_ISSUE_N(c, m.op_ii1, NI, xi, RAD_W(m.w_eimg[1]), xi);
    RAD_ISSUE_N(c, m.op_ir0, NI, xi, RAD_W(m.w_eref[0]), xi);
    if (nt + nr > 0)
        RAD_ISSUE_N(c, m.op_gtxt, nt + nr, brows(m.b_store, 2 * m.lanes * cond_rows(m.max_refs)),
                    praw(G->mode_src, RAD_I32, nt + nr), brows(m.b_xc, nt + nr));
    RAD_ISSUE_N(c, m.op_join, N, brows(m.b_xc, N), praw(G->mode_rows, RAD_I32, N),
                brows(m.b_h, N));

    /* ---- the blocks over every entry's rows */
    const RadOperand pos = praw2(G->rope_f, RAD_F32, 4, N);
    const RadOperand zero = brows(m.b_zero, S);
    const bool qn = (!g.w_bf16 && !m.i8) || m.norm_i8;
    for (int64_t i = 0; i < nl; ++i) {
        const Block& B = m.blocks[(size_t)i];
        const RadOperand s1 = bcol_at(m.b_ss, i * S, 4 * D, 0, 2 * D, S);
        const RadOperand s2 = bcol_at(m.b_ss, i * S, 4 * D, 2 * D, 2 * D, S);
        const RadOperand g1 = bcol_at(m.b_mod, i * S, 4 * D, D, D, S);
        const RadOperand g2 = bcol_at(m.b_mod, i * S, 4 * D, 3 * D, D, S);
        if (qn)
            RAD_ISSUE_N(c, B.op_n1, N, RAD_NONE, RAD_NONE, s1, RAD_W(B.w_n1), cu, brows(m.b_h, N),
                        brows(m.a_hm.cq(), N), brows(m.a_hm.cs(), N), RAD_NONE);
        else
            RAD_ISSUE_N(c, B.op_n1, N, RAD_NONE, RAD_NONE, s1, RAD_W(B.w_n1), cu, brows(m.b_h, N),
                        brows(m.a_hm.x, N));
        B.q_n.step(c, N);
        B.qkv.step(c, m.a_hm, m.b_qkv, N);
        RAD_ISSUE_N(c, B.op_qkr, N, brows(m.b_qkv, N), pos, RAD_W(B.w_qn), RAD_W(B.w_kn));
        RAD_ISSUE_N(c, B.op_attn, N, bcol(m.b_qkv, 0, qd, N), bcol(m.b_qkv, qd, qd, N),
                    bcol(m.b_qkv, 2 * qd, qd, N), cu, brows(m.a_attn.x, N));
        B.q_attn.step(c, N);
        B.o.step(c, m.a_attn, m.b_o, N);
        if (B.op_ar1) RAD_ISSUE_N(c, B.op_ar1, N * D, brows(m.b_o, N), RAD_NONE);
        RAD_ISSUE_N(c, B.op_on, N, RAD_NONE, RAD_NONE, zero, RAD_W(B.w_n2), cu, brows(m.b_o, N),
                    brows(m.b_on, N));
        RAD_ISSUE_N(c, B.op_g1, N, brows(m.b_on, N), g1, cu, brows(m.b_h, N));
        if (qn)
            RAD_ISSUE_N(c, B.op_n2, N, RAD_NONE, RAD_NONE, s2, RAD_W(B.w_f1), cu, brows(m.b_h, N),
                        brows(m.a_hm.cq(), N), brows(m.a_hm.cs(), N), RAD_NONE);
        else
            RAD_ISSUE_N(c, B.op_n2, N, RAD_NONE, RAD_NONE, s2, RAD_W(B.w_f1), cu, brows(m.b_h, N),
                        brows(m.a_hm.x, N));
        B.q_n.step(c, N);
        B.ff_in.step(c, m.a_hm, m.b_gu, N);
        B.gq.step(c, m.b_gu, N);
        B.ff_out.step(c, m.a_ffn, m.b_f, N);
        if (B.op_ar2) RAD_ISSUE_N(c, B.op_ar2, N * D, brows(m.b_f, N), RAD_NONE);
        RAD_ISSUE_N(c, B.op_fn, N, RAD_NONE, RAD_NONE, zero, RAD_W(B.w_f2), cu, brows(m.b_f, N),
                    brows(m.b_on, N));
        RAD_ISSUE_N(c, B.op_g2, N, brows(m.b_on, N), g2, cu, brows(m.b_h, N));
    }

    /* ---- the image rows out */
    RAD_ISSUE_N(c, m.op_gimg, NI, brows(m.b_h, N), praw(G->img_rows, RAD_I32, NI),
                brows(m.b_hi, NI));
    RAD_ISSUE_N(c, m.op_nout, NI, brows(m.b_hi, NI), brows(m.b_fsc, S), icu, brows(m.b_fz, NI));
    RAD_ISSUE_N(c, m.op_pout, NI, brows(m.b_fz, NI), RAD_W(m.w_pout), RAD_W(m.b_pout), RAD_NONE,
                brows(m.b_v, NI));
    dit_issue_flow_euler(c, m.op_euler, NI, S, G, lanes, icu, m.b_v, m.b_state, m.b_prev, LR);
}

static void step_decode(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t H = G->dec_height / 16, W = G->dec_width / 16, n = H * W, C = m.C;
    const rad_buf src = G->dec_preview ? m.b_prev : m.b_state;
    RAD_ISSUE_N(c, m.op_dbn, n, brow_slice(src, (int64_t)G->dec_lane * m.max_img, n, C),
                RAD_W(m.w_bnm), RAD_W(m.w_bnv), brows(m.b_dl, n));
    const int64_t zc = C / 4, H0 = 2 * H, W0 = 2 * W;
    RAD_ISSUE_N(c, m.op_dzero, H0 * W0, brows(m.b_decin, H0 * W0));
    RAD_ISSUE_N(c, m.op_unpack, H0 * W0, RAD_P_T2(rad_buf_ptr(c, m.b_dl), RAD_BF16, H, W * C),
                RAD_P_T2(rad_buf_ptr(c, m.b_decin), RAD_BF16, H0, W0 * zc));
    RAD_ISSUE_N(c, m.op_cu4, 2, praw(batch->cu_seqlens + 1, RAD_I32, 1), brows(m.b_cu4, 2));
    m.dec.issue(c, H0, W0, brows(m.b_cu4, 2), nullptr);
    const int64_t npx = (int64_t)G->dec_height * G->dec_width;
    RAD_ISSUE_N(c, m.op_rgb, npx, RAD_P_T2(rad_buf_ptr(c, m.dec_out.buf), RAD_BF16, npx, 3),
                RAD_P_T2(rad_buf_ptr(c, m.b_img), RAD_U8, npx, 3));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    dit_step_dispatch(c, batch, "ideogram46",
                      [&]() { step_cond(c, batch, m); },
                      [&]() { step_denoise(c, batch, m); },
                      [&]() { step_decode(c, batch, m); });
}

/* ================================================================== the probe */
/* The rows a pass carries: an image at the largest size (under --image-gen-max-pixels) with one
 * reference picture and the longest text, both branches of guidance. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->gen_rows = 2 * (image_tokens(out->gen_max_pixels) + kMaxText + ref_tokens_max());
    out->gen_patches = 0;
    return RAD_OK;
}

}  /* namespace ideogram46 */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(ideogram46)
RAD_ARCH_PLUGIN_CLAIMS(ideogram46, "0.1.0",
                       "Ideogram 4.6 [dev]: Qwen3-VL-8B's tapped layers, an 8.7B single-stream "
                       "diffusion transformer over the text, up to four reference pictures and the "
                       "image, and FLUX.2's VAE; bf16 or rotated int8 linears",
                       { "ideogram46", "", 0, 0 })
#endif
