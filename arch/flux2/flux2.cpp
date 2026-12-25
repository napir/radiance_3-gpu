/* flux2 -- FLUX.2 [klein], 4B and 9B (the step-distilled releases and their bases), and finetunes
 * of them: text and up to ten reference pictures to an RGB image.
 *
 * ============================== THE MODEL ==============================
 *
 * Three networks behind one prompt (diffusers' Flux2KleinPipeline):
 *
 *   Text encoder: Qwen3 (8B for the 9B model, 4B for the 4B one) over the prompt in its chat
 *   template, cut or right-padded to 512 tokens. A padding token sits at its own index and attends
 *   to the prompt alone (`attn_cross`, the core's `valid_cu`). The generator reads three hidden
 *   states per token (after layers 9, 18 and 27) side by side through `context_embedder`.
 *
 *   Denoiser: a diffusion transformer over the text, the reference pictures' latents and the
 *   image. First the double-stream blocks, in which the text is one stream and the pictures and
 *   image the other: each stream has its own weights and modulation, and the two attend jointly.
 *   Then the single-stream blocks over everything, whose attention and SwiGLU read one projection
 *   of one norm and leave through one output matrix, [attention | MLP] columns. A modulation is
 *   one projection of silu(timestep embedding), shared by every block of its kind. A four-axis
 *   rotary (t, h, w, l): text along l, the image at (0, h, w, 0), reference k at t = 10 (1 + k).
 *
 *   The padding tokens take part in the denoiser's attention like any other text.
 *
 *   Decoder: FLUX.2's VAE, 32 channels at 8x with GroupNorm and a single-head mid-block
 *   attention; a latent token is 2 x 2 of its pixels (128 values), normalised by the VAE's
 *   BatchNorm running statistics.
 *
 * The distilled release samples 4 steps without guidance, the base 50 with guidance 4 and an
 * empty negative prompt. The container says which (`pipeline.is_distilled`; `--set
 * transformer.distilled=0/1` overrides it). The shift's mu depends on the image's size and the
 * step count together.
 *
 * ============================== ROWS ==============================
 *
 * The conditioning pass leaves each lane's text and reference rows (after their embedders) in its
 * store. A denoising step lays the batch out mode-major, [all text | all references | all images],
 * so that a double block's two streams are two row ranges of one buffer; its attention scatters
 * q, k and v into the joint order (an entry's [text | pictures | image] together) and gathers the
 * result back. The single blocks run in the joint order throughout.
 *
 * ============================== WHAT IS QUANTISED ==============================
 *
 * Every linear of the text encoder and of the DiT's blocks is a LinearQ (rad_linear.h), bf16
 * throughout when the first double block's projection is plain; the embedders, the timestep MLP,
 * the modulations, the output layer and the VAE stay bf16. A single block's fused matrices are
 * cut into their parts by name map: `to_qkv_mlp_proj` by rows into q|k|v and the MLP's gate|up,
 * `to_out` by columns into the attention's and the MLP's, so that each part splits over tensor
 * parallel ranks the way its operand does.
 *
 * ============================== TENSOR PARALLEL ==============================
 *
 * The text encoder and the DiT blocks split by heads and feed-forward width. A single block's two
 * output products are added before their one all-reduce. Everything else, the VAE included (its
 * GroupNorm reads the whole picture), runs on every rank.
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_text_enc.h>
#include <arch/rad_dit_common.h>
#include <arch/rad_linear.h>
#include <arch/rad_block_flux2_vae.h>
#include <arch/rad_vae2d.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace flux2 {

using namespace rad::arch;

/* ================================================================== the model's constants */
/* The largest image: 2048 x 2048 pixels, 16384 latent tokens; 1024 x 1024 is the default.
 * --image-gen-max-pixels lowers it (Model::max_img), and the buffers sized for it with it. */
enum { kMaxImageTokens = 16384 };
/* Reference pictures: ten at most, each shrunk to 1024 x 1024 pixels of area when larger;
 * --image-gen-max-refs lowers the count (Model::max_refs, three by default). */
enum { kMaxRefs = 10, kDefaultRefs = 3, kRefArea = 1024 * 1024 };
/* The prompt in its template: cut to this many tokens, and padded up to it. */
enum { kMaxText = 512 };
/* A reference picture's latent tokens at most: its area over 16 x 16 and the slack of its sides'
 * rounding (the driver's bound). */
static inline int64_t ref_tokens_max() { return (int64_t)kRefArea / 256 * 11 / 10 + 64; }
/* The largest image's latent tokens under --image-gen-max-pixels `px` (0: the model's own). */
static inline int64_t image_tokens(int64_t px) {
    return px > 0 ? std::clamp<int64_t>(px / 256, 1, kMaxImageTokens) : (int64_t)kMaxImageTokens;
}
static inline int64_t reference_count(int64_t refs) {
    return refs > 0 ? std::min<int64_t>(refs, (int64_t)kMaxRefs) : (int64_t)kDefaultRefs;
}
/* The longest conditioning with `refs` reference pictures: the text and every picture's tokens. */
static inline int64_t cond_rows(int64_t refs) { return kMaxText + refs * ref_tokens_max(); }
/* Images in flight, at most; --max-num-seqs lowers it (Model::lanes). */
enum { kMaxLanes = 4 };
/* The text encoder's hidden states read: hidden_states[i], the output of layer i - 1. */
static const int kTaps[] = { 9, 18, 27 };
enum { kNTaps = 3 };
/* Modes, in the order the joint layout lays an entry out. */
enum { kText = 0, kRefs = 1, kImage = 2 };
/* A double block's streams: the text, and the pictures with the image. */
enum { kTxt = 0, kImg = 1 };

/* ================================================================== the model */
struct TeLayer {
    QwenTeLayer base{};
    rad_op op_tap = 0;
    int    tap = -1;
};

/* One stream of a double block. */
struct Stream {
    rad_weight w_qn = 0, w_kn = 0;
    LinearQ  qkv{}, o{}, ff_in{}, ff_out{};
    GateQuant gq{};
    /* The two modulated norms: before the attention, before the MLP. */
    rad_op op_n1 = 0, op_n2 = 0, op_qkr = 0;
};

struct Double {
    Stream s[2];
    /* The normed rows' quantiser for a rotated int8 model whose norm is the unquantised one
     * (Model::norm_i8 false), after each of the two norms. */
    QuantAct q_n1{}, q_n2{}, q_attn{};
    rad_op op_to_joint = 0, op_attn = 0, op_from_joint = 0, op_ar1 = 0, op_ar2 = 0;
};

struct Single {
    rad_weight w_qn = 0, w_kn = 0;
    LinearQ  qkv{}, ff_in{}, o{}, ff_out{};
    GateQuant gq{};
    QuantAct q_n{}, q_attn{};
    rad_op op_n = 0, op_qkr = 0, op_attn = 0, op_sum = 0, op_ar = 0;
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
    bool  distilled = false;
    /* The deployment's bounds (declare, from RadBuildCtx): the largest image in latent tokens, the
     * reference pictures a request and the images in flight. */
    int64_t max_img = kMaxImageTokens, max_refs = kDefaultRefs, lanes = kMaxLanes;

    /* ---- the text encoder and context_embedder */
    QwenTeBufs te_buf{};
    rad_weight w_ctx = 0;
    rad_op  op_iota = 0, op_ctx = 0, op_store_t = 0;
    rad_buf b_tidx = 0, b_taps = 0, b_ctx = 0;
    std::vector<TeLayer> te;

    /* ---- the reference pictures: the encoder, the mode, 2 x 2 tokens, BatchNorm, the embedder */
    Vae         enc{};
    Flux2VaeEnc venc{};
    rad_weight  w_x = 0;
    rad_op      op_xr = 0, op_store_r = 0, op_lstore_lat = 0, op_lstore_mask = 0;
    rad_buf     b_eemb = 0;

    /* ---- the timestep and every modulation */
    int64_t t_ch = 256;        /* the timestep sinusoid's width */
    rad_weight w_t1 = 0, w_t2 = 0, w_mod[2] = {}, w_smod = 0, w_fmod = 0;
    rad_op  op_tp = 0, op_t1 = 0, op_ts = 0, op_t2 = 0, op_act = 0, op_mod[2] = {}, op_smod = 0,
            op_fmod = 0;
    rad_buf b_tp = 0, b_e1 = 0, b_e1s = 0, b_temb = 0, b_act = 0, b_mod[2] = {}, b_smod = 0,
            b_fmod = 0;

    /* ---- the DiT */
    int64_t C = 128;
    rad_op  op_randn = 0, op_lgather = 0, op_xi = 0, op_gtxt = 0, op_last[2] = {}, op_join = 0,
            op_lasts = 0, op_gimg = 0, op_nout = 0, op_pout = 0, op_euler = 0;
    rad_buf b_lat = 0, b_xc = 0, b_h = 0, b_qkv = 0, b_qkvj = 0, b_attnj = 0, b_o = 0, b_gu = 0,
            b_f = 0, b_sum = 0, b_hi = 0, b_fz = 0, b_v = 0;
    ActQ  a_hm{}, a_attn{}, a_ffn{};
    std::vector<Double> dbl;
    std::vector<Single> single;
    LinearQ qkv0{};
    /* The linears of both networks are rotated int8 (IQ8R), read off qkv0's probe: the
     * activations then carry int8 code pairs with one scale per (token, `g8` columns) in place of
     * the E4M3 pair. */
    bool      i8 = false;
    int64_t   g8 = RAD_SCALE_GROUP;
    /* A block's modulated norm writes those int8 codes in its own pass (rms_mod_had_quant_i8g),
     * where a library serves it. */
    bool      norm_i8 = false;
    rad_weight w_pout = 0;

    /* ---- per-image state and conditioning store (PERSIST) */
    rad_buf b_state = 0, b_prev = 0, b_inp = 0, b_mask = 0, b_store = 0;

    /* ---- the decoder */
    Vae        dec{};
    Flux2VaeIn vdec_in{};
    VImg       dec_out{};
    rad_op     op_rgb = 0;
    rad_buf    b_dl = 0, b_decin = 0, b_cu4 = 0, b_img = 0;
};

static Model g_model[MAX_SLOTS];

/* The norm writes the linears' codes itself, and no bf16 rows. */
static inline bool norm_codes(const Model& m) { return (!m.gd.w_bf16 && !m.i8) || m.norm_i8; }

/* ================================================================== check_format */
static int check_format(const RadModelMeta* meta) {
    const char* arch = rad_meta_gets(meta, "pipeline._class_name", "");
    if (std::strncmp(arch, "Flux2Klein", 10) != 0) {
        fprintf(stderr, "radiance: flux2: the container's pipeline is '%s', not FLUX.2 [klein]'s "
                        "(FLUX.2 [dev] has another text encoder and is not served)\n", arch);
        return RAD_E_UNSUPPORTED;
    }
    if (rad_meta_geti(meta, "transformer.guidance_embeds", 0) != 0) {
        fprintf(stderr, "radiance: flux2: a guidance-embedding transformer is not served\n");
        return RAD_E_UNSUPPORTED;
    }
    if (rad_meta_geti(meta, "transformer.in_channels", 128) != 128 ||
        rad_meta_geti(meta, "vae.latent_channels", 32) != 32) {
        fprintf(stderr, "radiance: flux2: the DiT must read 128-value tokens of a 32-channel "
                        "VAE\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ================================================================== declare */
/* The text encoder up to its last tap; a tapped layer's output goes to its columns of the stacked
 * row, which context_embedder reads. */
static int declare_te(RadBuilder* b, Model& m) {
    Geom& g = m.gt;
    Names& nm = m.nm;
    const int64_t T = kMaxText, E = g.n_embd;
    QwenTeCfg cfg{};
    cfg.ckpt_pre       = "model";
    cfg.mrope_sections = nullptr;
    cfg.max_tok        = T;
    cfg.linear_max_tok = T;
    cfg.use_cross_attn = true;
    cfg.shard_tp       = true;
    cfg.use_pair       = true;
    cfg.i8             = m.i8;
    cfg.g8             = m.g8;
    RAD_ARCH_TRY(m.te_buf.declare(b, nm, g, cfg));
    m.b_taps = decl_b(b, nm.f("te.taps"), RAD_BF16, { T, kNTaps * E });
    m.b_tidx = decl_b(b, nm.f("te.rows"), RAD_I32, { T });
    m.op_iota = iota_op(b, T, 0, 1, m.b_tidx);
    const int n_run = kTaps[kNTaps - 1];
    if (g.n_layer < n_run) {
        fprintf(stderr, "radiance: flux2: the text encoder has %lld layers; its last tap is after "
                        "layer %d\n", (long long)g.n_layer, n_run);
        return RAD_E_INVAL;
    }
    m.te.resize((size_t)n_run);
    for (int l = 0; l < n_run; ++l) {
        TeLayer& L = m.te[(size_t)l];
        for (int t = 0; t < kNTaps; ++t) if (kTaps[t] == l + 1) L.tap = t;
        RAD_ARCH_TRY(L.base.declare(b, nm, g, m.te_buf, cfg, l));
        if (L.tap >= 0) {
            L.op_tap = L.tap > 0
                ? rows_op(b, "gather_rows", T, E, { m.te_buf.b_tx, m.b_tidx, m.b_taps },
                          { m.b_taps })
                : rows_op(b, "gather_rows", T, E, { m.te_buf.b_tx, m.b_tidx }, { m.b_taps });
            if (!L.op_tap) return RAD_E_INVAL;
        }
    }
    /* ---- context_embedder over the stacked taps, into every lane's store */
    const int64_t D = m.gd.n_embd;
    m.b_ctx = decl_b(b, nm.f("ctx.out"), RAD_BF16, { T, D });
    m.op_ctx = dit_dense(b, nm, "ctx", "transformer.context_embedder", D, kNTaps * E, T, m.b_taps,
                         m.b_ctx, &m.w_ctx, RAD_ACCESS_PER_REQUEST, kGrpCtx);
    m.op_store_t = dit_lane_store(b, T, D, 2 * cond_rows(m.max_refs), "bf16", m.b_ctx, m.b_store);
    return m.te_buf.op_embed && m.op_iota && m.op_ctx && m.op_store_t ? RAD_OK : RAD_E_INVAL;
}

/* FLUX.2's VAE encoder for the reference pictures (and a repainted picture), its mode, the 2 x 2
 * tokens, the BatchNorm, and the latent embedder into the store. */
static int declare_encoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Names& nm = m.nm;
    const int64_t base_px = std::max<int64_t>(ref_tokens_max(), m.max_img) * 256;
    RAD_ARCH_TRY(flux2_vae_declare_enc(b, meta, nm, m.enc, &m.venc, base_px, kGrpVaeEnc));
    const int64_t zc = rad_meta_geti(meta, "vae.latent_channels", 32);
    const int64_t tok = m.venc.tok;
    m.b_eemb = decl_b(b, nm.f("venc.emb"), RAD_BF16, { tok, m.gd.n_embd });
    /* A reference's tokens through the embedder the image's go through too, into the store after
     * the text; a repainted picture's into its lanes with the mask. */
    m.op_xr = dit_dense(b, nm, "dit.x_embed", "transformer.x_embedder", m.gd.n_embd, 4 * zc, tok,
                        m.venc.b_lat, m.b_eemb, &m.w_x, RAD_ACCESS_PER_TOKEN, kGrpDit);
    m.op_store_r = dit_lane_store(b, tok, m.gd.n_embd, 2 * cond_rows(m.max_refs), "bf16",
                                  m.b_eemb, m.b_store);
    m.op_lstore_lat = dit_lane_store(b, m.max_img, 4 * zc, m.max_img, "bf16", m.venc.b_lat,
                                     m.b_inp);
    m.op_lstore_mask = dit_lane_store(b, m.max_img, 1, m.max_img, "f32", 0, m.b_mask);
    return m.b_eemb && m.op_xr && m.op_store_r && m.op_lstore_lat && m.op_lstore_mask
               ? RAD_OK : RAD_E_INVAL;
}

/* A modulated LayerNorm over at most `rows` rows of `x`, writing the linears' input (a_hm); with
 * `gated`, `sum` times its gate is added to `x` first. */
static rad_op declare_norm(RadBuilder* b, const Model& m, int64_t rows, bool gated, rad_buf x,
                           rad_buf sum, rad_buf mod) {
    const int64_t D = m.gd.n_embd;
    const double eps = m.gd.eps;
    const bool q = norm_codes(m);
    rad_op op = q ? RAD_OP(b, m.norm_i8 ? "rms_mod_had_quant_i8g" : "rms_mod_quant_fp8",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", D), RAD_F64("eps", eps),
                                      RAD_INT("group",
                                              m.norm_i8 ? m.g8 : (int64_t)RAD_SCALE_GROUP),
                                      RAD_INT("gated", gated ? 1 : 0), RAD_STR("dtype", "bf16"),
                                      RAD_STR("norm", "layer")),
                           RAD_NOWEIGHTS)
                  : RAD_OP(b, "rms_mod",
                           RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", D), RAD_F64("eps", eps),
                                      RAD_INT("gated", gated ? 1 : 0), RAD_STR("dtype", "bf16"),
                                      RAD_STR("norm", "layer")),
                           RAD_NOWEIGHTS);
    if (!op) return op;
    rad_buf rd[3] = { x, mod, sum };
    rad_buf wq[3] = { m.a_hm.cq(), m.a_hm.cs(), x };
    rad_buf wb[2] = { m.a_hm.x, x };
    rad_op_reads(b, op, rd, gated ? 3 : 2);
    if (q) rad_op_writes(b, op, wq, 3);
    else   rad_op_writes(b, op, wb, 2);
    return op;
}

/* Joint q|k|v: QK RMSNorm and the four-axis rotary, over at most `rows` rows of `qkv`. */
static rad_op declare_qk_rope(RadBuilder* b, const Model& m, int64_t rows, const char* sections,
                              rad_weight qn, rad_weight kn, rad_buf qkv) {
    const Geom& g = m.gd;
    return rw(b, RAD_OP(b, "qk_norm_rope",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("head_dim", g.head_dim),
                                   RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head),
                                   RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                   RAD_STR("mode", "gptj_blocks"),
                                   RAD_INT("rotary_dim", g.head_dim),
                                   RAD_STR("sections", sections)),
                        RAD_WEIGHTS(qn, kn)),
              { qkv }, { qkv });
}

/* A double block's weights and ops, in issue order. `first`: nothing to gate in before it. */
static int declare_double(RadBuilder* b, Model& m, int l, int grp, bool first,
                          const char* sections) {
    Double& B = m.dbl[(size_t)l];
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, D = g.n_embd, qd = g.q_dim(), hd = g.head_dim;
    const char* pre = nm.ckpt("transformer.transformer_blocks.%d", l);
    static const char* const kStream[2] = { "txt", "img" };
    static const char* const kQ[2] = { "add_q_proj", "to_q" };
    static const char* const kK[2] = { "add_k_proj", "to_k" };
    static const char* const kV[2] = { "add_v_proj", "to_v" };
    static const char* const kO[2] = { "to_add_out", "to_out.0" };
    static const char* const kQN[2] = { "norm_added_q", "norm_q" };
    static const char* const kKN[2] = { "norm_added_k", "norm_k" };
    static const char* const kFF[2] = { "ff_context", "ff" };
    for (int s = 0; s < 2; ++s) {
        B.s[s].w_qn = wcopy(b, nm.f("dit.double.%d.%s.q_norm.weight", l, kStream[s]),
                            nm.ckpt("%s.attn.%s.weight", pre, kQN[s]), RAD_F32, { hd },
                            RAD_ACCESS_PER_TOKEN, grp);
        B.s[s].w_kn = wcopy(b, nm.f("dit.double.%d.%s.k_norm.weight", l, kStream[s]),
                            nm.ckpt("%s.attn.%s.weight", pre, kKN[s]), RAD_F32, { hd },
                            RAD_ACCESS_PER_TOKEN, grp);
        if (!B.s[s].w_qn || !B.s[s].w_kn) return RAD_E_INVAL;
    }
    for (int s = 0; s < 2; ++s) {
        B.s[s].op_n1 = declare_norm(b, m, T, !first, m.b_xc, m.b_f, m.b_mod[s]);
        if (!B.s[s].op_n1) return RAD_E_INVAL;
    }
    const bool own_q = m.i8 && m.a_hm.q8_fed && !m.norm_i8;
    if (own_q) RAD_ARCH_TRY(B.q_n1.declare(b, g, m.a_hm, D));
    for (int s = 0; s < 2; ++s) {
        /* The image stream's projection of the first block is the one probed. */
        if (l == 0 && s == kImg) B.s[s].qkv = m.qkv0;
        RAD_ARCH_TRY(B.s[s].qkv.declare(
            b, nm, g, nm.ckpt("dit.double.%d.%s.attn_qkv", l, kStream[s]), 3 * qd, D, RAD_SHARD_ROW,
            grp_layer(grp),
            { nm.ckpt("%s.attn.%s.weight", pre, kQ[s]), nm.ckpt("%s.attn.%s.weight", pre, kK[s]),
              nm.ckpt("%s.attn.%s.weight", pre, kV[s]) },
            m.a_hm, m.b_qkv, T, { qd, qd, qd }));
    }
    for (int s = 0; s < 2; ++s) {
        B.s[s].op_qkr = declare_qk_rope(b, m, T, sections, B.s[s].w_qn, B.s[s].w_kn, m.b_qkv);
        if (!B.s[s].op_qkr) return RAD_E_INVAL;
    }
    B.op_to_joint = rows_op(b, "scatter_rows", T, 3 * qd, { m.b_qkv }, { m.b_qkvj });
    B.op_attn = dit_attn_dense(b, "attn_dense", T, hd, 1, 0, { m.b_qkvj }, m.b_attnj);
    B.op_from_joint = rows_op(b, "gather_rows", T, qd, { m.b_attnj }, { m.a_attn.x });
    if (!B.op_to_joint || !B.op_attn || !B.op_from_joint) return RAD_E_INVAL;
    RAD_ARCH_TRY(B.q_attn.declare(b, g, m.a_attn, qd));
    for (int s = 0; s < 2; ++s)
        RAD_ARCH_TRY(B.s[s].o.declare(
            b, nm, g, nm.ckpt("dit.double.%d.%s.attn_output", l, kStream[s]), D, qd, RAD_SHARD_COL,
            grp_layer(grp), { nm.ckpt("%s.attn.%s.weight", pre, kO[s]) }, m.a_attn, m.b_o, T));
    B.op_ar1 = decl_all_reduce_tp(b, g, m.b_o, T);
    for (int s = 0; s < 2; ++s) {
        B.s[s].op_n2 = declare_norm(b, m, T, true, m.b_xc, m.b_o, m.b_mod[s]);
        if (!B.s[s].op_n2) return RAD_E_INVAL;
    }
    if (own_q) RAD_ARCH_TRY(B.q_n2.declare(b, g, m.a_hm, D));
    for (int s = 0; s < 2; ++s) {
        RAD_ARCH_TRY(B.s[s].ff_in.declare(
            b, nm, g, nm.ckpt("dit.double.%d.%s.ffn_in", l, kStream[s]), 2 * g.n_ff, D, RAD_SHARD_ROW,
            grp_layer(grp), { nm.ckpt("%s.%s.linear_in.weight", pre, kFF[s]) }, m.a_hm, m.b_gu, T,
            { g.n_ff, g.n_ff }));
        RAD_ARCH_TRY(B.s[s].gq.declare(b, g, m.b_gu, m.a_ffn, g.n_ff, "silu", T, true));
        RAD_ARCH_TRY(B.s[s].ff_out.declare(
            b, nm, g, nm.ckpt("dit.double.%d.%s.ffn_out", l, kStream[s]), D, g.n_ff, RAD_SHARD_COL,
            grp_layer(grp), { nm.ckpt("%s.%s.linear_out.weight", pre, kFF[s]) }, m.a_ffn, m.b_f,
            T));
    }
    B.op_ar2 = decl_all_reduce_tp(b, g, m.b_f, T);
    return RAD_OK;
}

/* A single block's weights and ops, in issue order. */
static int declare_single(RadBuilder* b, Model& m, int l, int grp, bool gated,
                          const char* sections) {
    Single& B = m.single[(size_t)l];
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, D = g.n_embd, qd = g.q_dim(), hd = g.head_dim;
    const int64_t F = g.n_ff_all, f = g.n_ff;
    const char* pre = nm.ckpt("transformer.single_transformer_blocks.%d.attn", l);
    B.w_qn = wcopy(b, nm.f("dit.single.%d.q_norm.weight", l), nm.ckpt("%s.norm_q.weight", pre),
                   RAD_F32, { hd }, RAD_ACCESS_PER_TOKEN, grp);
    B.w_kn = wcopy(b, nm.f("dit.single.%d.k_norm.weight", l), nm.ckpt("%s.norm_k.weight", pre),
                   RAD_F32, { hd }, RAD_ACCESS_PER_TOKEN, grp);
    if (!B.w_qn || !B.w_kn) return RAD_E_INVAL;
    B.op_n = declare_norm(b, m, T, gated, m.b_h, m.b_sum, m.b_smod);
    if (!B.op_n) return RAD_E_INVAL;
    if (m.i8 && m.a_hm.q8_fed && !m.norm_i8) RAD_ARCH_TRY(B.q_n.declare(b, g, m.a_hm, D));

    /* to_qkv_mlp_proj, [3 D + 2 F, D], cut by rows into q|k|v and the MLP's gate|up. */
    const char* in = nm.ckpt("%s.to_qkv_mlp_proj.weight", pre);
    const char* qkv = nm.ckpt("dit.single.%d.attn_qkv", l);
    RAD_ARCH_TRY(map_rows(b, nm.f("%s.weight", qkv),
                          { { in, 0, D }, { in, (int)D, D }, { in, (int)(2 * D), D } }));
    B.qkv.mapped = true;
    RAD_ARCH_TRY(B.qkv.declare(b, nm, g, qkv, 3 * qd, D, RAD_SHARD_ROW, grp_layer(grp), { in },
                               m.a_hm, m.b_qkv, T, { qd, qd, qd }));
    const char* ffn = nm.ckpt("dit.single.%d.ffn_in", l);
    RAD_ARCH_TRY(map_rows(b, nm.f("%s.weight", ffn),
                          { { in, (int)(3 * D), F }, { in, (int)(3 * D + F), F } }));
    B.ff_in.mapped = true;
    RAD_ARCH_TRY(B.ff_in.declare(b, nm, g, ffn, 2 * f, D, RAD_SHARD_ROW, grp_layer(grp), { in },
                                 m.a_hm, m.b_gu, T, { f, f }));

    B.op_qkr = declare_qk_rope(b, m, T, sections, B.w_qn, B.w_kn, m.b_qkv);
    B.op_attn = dit_attn_dense(b, "attn_dense", T, hd, 1, 0, { m.b_qkv }, m.a_attn.x);
    if (!B.op_qkr || !B.op_attn) return RAD_E_INVAL;
    RAD_ARCH_TRY(B.q_attn.declare(b, g, m.a_attn, qd));

    /* to_out, [D, D + F], cut by columns into the attention's and the MLP's. */
    const char* out = nm.ckpt("%s.to_out.weight", pre);
    const char* o = nm.ckpt("dit.single.%d.attn_output", l);
    RAD_ARCH_TRY(map_cols(b, nm.f("%s.weight", o), out, 0, D));
    B.o.mapped = true;
    RAD_ARCH_TRY(B.o.declare(b, nm, g, o, D, qd, RAD_SHARD_COL, grp_layer(grp), { out }, m.a_attn,
                             m.b_o, T));
    RAD_ARCH_TRY(B.gq.declare(b, g, m.b_gu, m.a_ffn, f, "silu", T, true));
    const char* fo = nm.ckpt("dit.single.%d.ffn_out", l);
    RAD_ARCH_TRY(map_cols(b, nm.f("%s.weight", fo), out, (int)D, F));
    B.ff_out.mapped = true;
    RAD_ARCH_TRY(B.ff_out.declare(b, nm, g, fo, D, f, RAD_SHARD_COL, grp_layer(grp), { out },
                                  m.a_ffn, m.b_f, T));
    B.op_sum = add_op(b, T, D, m.b_o, m.b_f, m.b_sum);
    B.op_ar = decl_all_reduce_tp(b, g, m.b_sum, T);
    return B.op_sum ? RAD_OK : RAD_E_INVAL;
}

static int declare_dit(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, S = g.max_seqs, D = g.n_embd, C = m.C;
    const int gx = kGrpDit;
    /* Image rows a pass: a denoising branch an entry (one for an unguided image, two under
     * classifier-free guidance), as many entries as max-num-seqs allows, within the step's rows. */
    const int64_t NI = S > T / m.max_img ? T : S * m.max_img;
    const int64_t te = rad_meta_geti(meta, "transformer.timestep_guidance_channels", 256);
    m.t_ch = te;

    /* ---- the timestep embedding, and the modulations from silu of it: a double block's six
     * (shift, scale, gate for the attention, then for the MLP) for each stream, a single block's
     * three. Every block of a kind reads the same ones. */
    m.b_tp   = decl_b(b, nm.f("dit.tp"), RAD_BF16, { S, te });
    m.b_e1   = decl_b(b, nm.f("dit.e1"), RAD_BF16, { S, D });
    m.b_e1s  = decl_b(b, nm.f("dit.e1s"), RAD_BF16, { S, D });
    m.b_temb = decl_b(b, nm.f("dit.temb"), RAD_BF16, { S, D });
    m.b_act  = decl_b(b, nm.f("dit.temb_act"), RAD_BF16, { S, D });
    m.op_tp = rw(b, RAD_OP(b, "timestep_embed",
                           RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", te),
                                      RAD_F64("scale", 1000.0), RAD_F64("max_period", 10000.0),
                                      RAD_INT("round", 3), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 {}, { m.b_tp });
    m.op_t1 = dit_dense(b, nm, "dit.t1",
                        "transformer.time_guidance_embed.timestep_embedder.linear_1", D, te, S,
                        m.b_tp, m.b_e1, &m.w_t1, RAD_ACCESS_PER_TOKEN, gx);
    m.op_ts = unary(b, "silu", S, D, m.b_e1, m.b_e1s);
    m.op_t2 = dit_dense(b, nm, "dit.t2",
                        "transformer.time_guidance_embed.timestep_embedder.linear_2", D, D, S,
                        m.b_e1s, m.b_temb, &m.w_t2, RAD_ACCESS_PER_TOKEN, gx);
    m.op_act = unary(b, "silu", S, D, m.b_temb, m.b_act);
    if (!m.op_tp || !m.op_t1 || !m.op_ts || !m.op_t2 || !m.op_act) return RAD_E_INVAL;
    m.b_mod[kTxt] = decl_b(b, nm.f("dit.mod_txt"), RAD_BF16, { S, 6 * D });
    m.b_mod[kImg] = decl_b(b, nm.f("dit.mod_img"), RAD_BF16, { S, 6 * D });
    m.b_smod = decl_b(b, nm.f("dit.mod_single"), RAD_BF16, { S, 3 * D });
    m.op_mod[kTxt] = dit_dense(b, nm, "dit.mod_txt",
                               "transformer.double_stream_modulation_txt.linear", 6 * D, D, S,
                               m.b_act, m.b_mod[kTxt], &m.w_mod[kTxt], RAD_ACCESS_PER_TOKEN, gx);
    m.op_mod[kImg] = dit_dense(b, nm, "dit.mod_img",
                               "transformer.double_stream_modulation_img.linear", 6 * D, D, S,
                               m.b_act, m.b_mod[kImg], &m.w_mod[kImg], RAD_ACCESS_PER_TOKEN, gx);
    m.op_smod = dit_dense(b, nm, "dit.mod_single", "transformer.single_stream_modulation.linear",
                          3 * D, D, S, m.b_act, m.b_smod, &m.w_smod, RAD_ACCESS_PER_TOKEN, gx);
    if (!m.op_mod[kTxt] || !m.op_mod[kImg] || !m.op_smod) return RAD_E_INVAL;
    /* The output layer's (scale, shift), reordered to (shift, scale). */
    {
        const char* src = nm.ckpt("transformer.norm_out.linear.weight");
        RAD_ARCH_TRY(map_rows(b, nm.f("dit.norm_out.weight"), { { src, (int)D, D }, { src, 0, D } }));
        m.w_fmod = decl_w(b, nm.f("dit.norm_out.weight"), RAD_BF16, { 2 * D, D },
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(gx));
        m.b_fmod = decl_b(b, nm.f("dit.mod_out"), RAD_BF16, { S, 2 * D });
        m.op_fmod = gemm_op(b, S, 2 * D, D, m.w_fmod, m.b_act, m.b_fmod);
        if (!m.w_fmod || !m.op_fmod) return RAD_E_INVAL;
    }

    /* ---- the rows, mode-major in `xc` (text, pictures, image): the store's text and pictures,
     * the image's latents through the embedder */
    m.b_lat = decl_b(b, nm.f("dit.lat"), RAD_BF16, { NI, C });
    m.b_xc  = decl_b(b, nm.f("dit.xc"), RAD_BF16, { T, D });
    m.b_h   = decl_b(b, nm.f("dit.h"), RAD_BF16, { T, D });
    m.op_randn   = dit_randn_lanes(b, NI, C, m.max_img, m.b_state, m.b_inp);
    m.op_lgather = dit_lane_gather(b, NI, C, m.max_img, m.b_state, m.b_lat);
    m.op_xi = gemm_op(b, NI, D, C, m.w_x, m.b_lat, m.b_xc);
    m.op_gtxt = rows_op(b, "gather_rows", T, D, { m.b_store }, { m.b_xc });
    if (!m.op_randn || !m.op_lgather || !m.op_xi || !m.op_gtxt) return RAD_E_INVAL;

    /* ---- the blocks' buffers */
    const int64_t qd = g.q_dim();
    m.a_hm.x = decl_b(b, nm.f("dit.hm"), RAD_BF16, { T, D });
    RAD_ARCH_TRY(m.a_hm.declare_pair(b, nm, g, "dit.hm", D, 0, m.i8, m.g8, "had_quant_act_i8g"));
    m.b_qkv   = decl_b(b, nm.f("dit.qkv"), RAD_BF16, { T, 3 * qd });
    m.b_qkvj  = decl_b(b, nm.f("dit.qkv_joint"), RAD_BF16, { T, 3 * qd });
    m.b_attnj = decl_b(b, nm.f("dit.attn_joint"), RAD_BF16, { T, qd });
    m.a_attn.x = decl_b(b, nm.f("dit.attn"), RAD_BF16, { T, qd });
    RAD_ARCH_TRY(m.a_attn.declare_pair(b, nm, g, "dit.attn", qd, 0, m.i8, m.g8,
                                       "had_quant_act_i8g"));
    m.b_o   = decl_b(b, nm.f("dit.o"), RAD_BF16, { T, D });
    m.b_gu  = decl_b(b, nm.f("dit.gate_up"), RAD_BF16, { T, 2 * g.n_ff });
    m.a_ffn.x = decl_b(b, nm.f("dit.ffn"), RAD_BF16, { T, g.n_ff });
    RAD_ARCH_TRY(m.a_ffn.declare_pair(b, nm, g, "dit.ffn", g.n_ff, 0, m.i8, m.g8,
                                      "gated_had_quant_i8g"));
    m.b_f   = decl_b(b, nm.f("dit.f"), RAD_BF16, { T, D });
    m.b_sum = decl_b(b, nm.f("dit.sum"), RAD_BF16, { T, D });
    /* The norm with the quantiser in it: the rotating int8 twin for rotated int8 linears where a
     * library serves it, E4M3 when the encoding is unknown (a builder with no model behind it;
     * block-fp8 containers are refused in declare). bf16 linears read its bf16 rows, and rotated
     * int8 ones without the twin quantise those with the rotating quantiser. */
    m.norm_i8 = m.i8 && m.a_hm.q8_fed && rad_op_declared(b, "rms_mod_had_quant_i8g") != 0;

    const std::vector<double> ax = meta_list(meta, "transformer.axes_dims_rope");
    if (!ax.empty() && (ax.size() != 4 || (int64_t)(ax[0] + ax[1] + ax[2] + ax[3]) != g.head_dim)) {
        fprintf(stderr, "radiance: flux2: transformer.axes_dims_rope must be four widths summing "
                        "to the head\n");
        return RAD_E_INVAL;
    }
    const char* sections = ax.empty() ? "16 16 16 16"
                                      : nm.ckpt("%d %d %d %d", (int)ax[0] / 2, (int)ax[1] / 2,
                                                (int)ax[2] / 2, (int)ax[3] / 2);

    /* ---- the blocks, declared in issue order */
    const int64_t nd = rad_meta_geti(meta, "transformer.num_layers", 8);
    const int64_t ns = rad_meta_geti(meta, "transformer.num_single_layers", 24);
    if (nd < 1 || ns < 1) return RAD_E_INVAL;
    int grp = kGrpDit + 1;
    m.dbl.resize((size_t)nd);
    for (int64_t i = 0; i < nd; ++i)
        RAD_ARCH_TRY(declare_double(b, m, (int)i, grp++, i == 0, sections));
    /* The last double block's MLP gated in, each mode where its rows lie, then the rows joined. */
    for (int s = 0; s < 2; ++s)
        m.op_last[s] = dit_gate_add(b, T, D, "none", { m.b_f, m.b_mod[s], m.b_xc }, m.b_xc);
    m.op_join = rows_op(b, "scatter_rows", T, D, { m.b_xc }, { m.b_h });
    m.single.resize((size_t)ns);
    for (int64_t i = 0; i < ns; ++i)
        RAD_ARCH_TRY(declare_single(b, m, (int)i, grp++, i > 0, sections));
    /* The last single block's sum gated in. */
    m.op_lasts = dit_gate_add(b, T, D, "none", { m.b_sum, m.b_smod, m.b_h }, m.b_h);
    if (!m.op_last[kTxt] || !m.op_last[kImg] || !m.op_join || !m.op_lasts) return RAD_E_INVAL;

    /* ---- the output: the image rows, the final adaptive LayerNorm, proj_out, the step */
    m.b_hi = decl_b(b, nm.f("dit.h_img"), RAD_BF16, { NI, D });
    m.b_fz = decl_b(b, nm.f("dit.fz"), RAD_BF16, { NI, D });
    m.b_v  = decl_b(b, nm.f("dit.v"), RAD_BF16, { NI, C });
    m.op_gimg = rows_op(b, "gather_rows", NI, D, { m.b_h }, { m.b_hi });
    m.op_nout = rw(b, RAD_OP(b, "rms_mod",
                             RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", D), RAD_F64("eps", g.eps),
                                        RAD_INT("gated", 0), RAD_STR("dtype", "bf16"),
                                        RAD_STR("norm", "layer")),
                             RAD_NOWEIGHTS),
                   { m.b_fmod, m.b_hi }, { m.b_hi, m.b_fz });
    m.op_pout = dit_dense(b, nm, "dit.proj_out", "transformer.proj_out", C, D, NI, m.b_fz, m.b_v,
                          &m.w_pout, RAD_ACCESS_PER_TOKEN, gx);
    m.op_euler = dit_flow_euler(b, NI, C, m.max_img, m.b_v, m.b_state, m.b_prev, m.b_inp, m.b_mask);
    return m.op_gimg && m.op_nout && m.op_pout && m.op_euler ? RAD_OK : RAD_E_INVAL;
}

/* FLUX.2's VAE decoder: the latent denormalised by the BatchNorm, unpacked to 32 channels, then
 * GroupNorm residual blocks, the mid-block attention and nearest-neighbour upsampling, run whole
 * on every rank. */
static int declare_decoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Names& nm = m.nm;
    const int64_t zc = rad_meta_geti(meta, "vae.latent_channels", 32);
    const int64_t NT = m.max_img;
    m.vdec_in.w_mean = m.venc.w_mean;
    m.vdec_in.w_std  = m.venc.w_std;
    RAD_ARCH_TRY(flux2_vae_declare_in(b, nm, &m.vdec_in, NT, 4 * zc, zc, m.venc.bn_eps, m.b_state,
                                      m.b_prev, &m.b_dl, &m.b_decin, &m.b_cu4));
    Flux2VaeDec d{};
    RAD_ARCH_TRY(flux2_vae_declare_dec(b, meta, nm, m.dec, &d, NT * 256, NT, zc, 3, &m.b_decin,
                                       m.b_cu4, kGrpVaeDec));
    m.dec_out = d.out;
    m.b_img = d.b_img;
    m.op_rgb = d.op_rgb;
    return RAD_OK;
}

/* Adapter key names: diffusers' modules under `transformer.`, and Black Forest Labs' as ComfyUI
 * and most trainers write them (`double_blocks.N.img_attn.qkv`, `single_blocks.N.linear1`, ...). */
static int declare_lora_names(RadBuilder* b, int64_t D) {
    std::vector<LoraName> n;
    const std::string dbl = "double_blocks.#.", to = "transformer_blocks.#.";
    n.push_back({ dbl + "img_attn.qkv", to + "attn.to_q", 0, D, 0 });
    n.push_back({ dbl + "img_attn.qkv", to + "attn.to_k", D, 2 * D, 0 });
    n.push_back({ dbl + "img_attn.qkv", to + "attn.to_v", 2 * D, 3 * D, 0 });
    n.push_back({ dbl + "txt_attn.qkv", to + "attn.add_q_proj", 0, D, 0 });
    n.push_back({ dbl + "txt_attn.qkv", to + "attn.add_k_proj", D, 2 * D, 0 });
    n.push_back({ dbl + "txt_attn.qkv", to + "attn.add_v_proj", 2 * D, 3 * D, 0 });
    n.push_back({ dbl + "img_attn.proj", to + "attn.to_out.0" });
    n.push_back({ dbl + "txt_attn.proj", to + "attn.to_add_out" });
    n.push_back({ dbl + "img_mlp.0", to + "ff.linear_in" });
    n.push_back({ dbl + "img_mlp.2", to + "ff.linear_out" });
    n.push_back({ dbl + "txt_mlp.0", to + "ff_context.linear_in" });
    n.push_back({ dbl + "txt_mlp.2", to + "ff_context.linear_out" });
    n.push_back({ "single_blocks.#.linear1", "single_transformer_blocks.#.attn.to_qkv_mlp_proj" });
    n.push_back({ "single_blocks.#.linear2", "single_transformer_blocks.#.attn.to_out" });
    n.push_back({ "img_in", "x_embedder" });
    n.push_back({ "txt_in", "context_embedder" });
    n.push_back({ "time_in.in_layer", "time_guidance_embed.timestep_embedder.linear_1" });
    n.push_back({ "time_in.out_layer", "time_guidance_embed.timestep_embedder.linear_2" });
    n.push_back({ "double_stream_modulation_img.lin", "double_stream_modulation_img.linear" });
    n.push_back({ "double_stream_modulation_txt.lin", "double_stream_modulation_txt.linear" });
    n.push_back({ "single_stream_modulation.lin", "single_stream_modulation.linear" });
    n.push_back({ "final_layer.linear", "proj_out" });
    /* BFL keeps (shift, scale), diffusers (scale, shift). */
    n.push_back({ "final_layer.adaLN_modulation.1", "norm_out.linear", 0, D, D });
    n.push_back({ "final_layer.adaLN_modulation.1", "norm_out.linear", D, 2 * D, 0 });
    return lora_names(b, "transformer.", kLoraDiffusionSpellings, n);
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
    m.distilled = rad_meta_geti(meta, "transformer.distilled",
                                rad_meta_geti(meta, "pipeline.is_distilled", 0)) != 0;
    /* The deployment's bounds: --image-gen-max-pixels in latent tokens of 16 x 16 pixels,
     * --image-gen-max-refs, and --max-num-seqs's images in flight (0: the model's own). */
    m.max_img = image_tokens(ctx->gen_max_pixels);
    m.max_refs = reference_count(ctx->gen_max_refs);
    if (ctx->max_seqs > 0) m.lanes = std::min<int64_t>(ctx->max_seqs, kMaxLanes);

    Geom& gd = m.gd;
    gd = m.gt;
    gd.head_dim   = rad_meta_geti(meta, "transformer.attention_head_dim", 128);
    gd.n_head_all = rad_meta_geti(meta, "transformer.num_attention_heads", 32);
    gd.n_head_kv_all = gd.n_head_all;
    gd.n_embd     = gd.head_dim * gd.n_head_all;
    gd.n_ff_all   = (int64_t)(gd.n_embd * rad_meta_getf(meta, "transformer.mlp_ratio", 3.0));
    gd.eps        = (float)rad_meta_getf(meta, "transformer.eps", 1e-6);
    gd.theta      = (float)rad_meta_getf(meta, "transformer.rope_theta", 2000.0);
    gd.n_layer    = rad_meta_geti(meta, "transformer.num_single_layers", 24);
    RAD_ARCH_TRY(divide_or_fail(gd.n_head_all, gd.world, "transformer.num_attention_heads",
                                &gd.n_head));
    gd.n_head_kv = gd.n_head;
    gd.kv_off = 0;
    RAD_ARCH_TRY(divide_or_fail(gd.n_ff_all, gd.world, "the DiT's feed-forward width", &gd.n_ff));
    const int64_t joint = rad_meta_geti(meta, "transformer.joint_attention_dim", 12288);
    if (m.gt.n_embd * kNTaps != joint) {
        fprintf(stderr, "radiance: flux2: the DiT reads %lld-wide conditioning and %d taps of the "
                        "text encoder are %lld\n",
                (long long)joint, kNTaps, (long long)(m.gt.n_embd * kNTaps));
        return RAD_E_INVAL;
    }
    m.C = rad_meta_geti(meta, "transformer.in_channels", 128);
    {
        bool plain = false;
        RAD_ARCH_TRY(dit_probe_quant(b, nm, gd, m.qkv0, "dit.double.0.img.attn_qkv",
                                     { "transformer.transformer_blocks.0.attn.to_q.weight",
                                       "transformer.transformer_blocks.0.attn.to_k.weight",
                                       "transformer.transformer_blocks.0.attn.to_v.weight" },
                                     &plain, &m.i8, &m.g8));
        gd.w_bf16 = m.gt.w_bf16 = plain;
        /* A known encoding that is neither bf16 nor rotated int8 is block-fp8, which is not
         * served. An unknown one (no model behind the builder) declares as quantised. */
        RadEncoding e{};
        if (!plain && !m.i8 && weight_enc(b, nm.f("dit.double.0.img.attn_qkv.weight"), &e)) {
            fprintf(stderr, "radiance: flux2: the DiT's linears are neither bf16 nor rotated int8; "
                            "block-fp8 containers are not served\n");
            return RAD_E_UNSUPPORTED;
        }
    }

    const int64_t lane_rows = m.lanes * m.max_img;
    m.b_state = decl_b(b, nm.f("lat_state"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_prev  = decl_b(b, nm.f("lat_preview"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_inp   = decl_b(b, nm.f("lat_repaint"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_mask  = decl_b(b, nm.f("lat_mask"), RAD_F32, { lane_rows, 1 }, RAD_BUF_PERSIST);
    m.b_store = decl_b(b, nm.f("cond_store"), RAD_BF16,
                       { 2 * m.lanes * cond_rows(m.max_refs), gd.n_embd }, RAD_BUF_PERSIST);
    RAD_ARCH_TRY(declare_lora_names(b, gd.n_embd));
    RAD_ARCH_TRY(declare_te(b, m));
    RAD_ARCH_TRY(declare_encoder(b, meta, m));
    RAD_ARCH_TRY(declare_dit(b, meta, m));
    RAD_ARCH_TRY(declare_decoder(b, meta, m));

    if (!ctx->shape_probe) {
        RadGeneratorDecl d{};
        d.name = m.distilled ? "flux-2-klein" : "flux-2-klein-base";
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
        d.tmpl_text = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n"
                      "</think>\n\n";
        d.tmpl_edit = d.tmpl_text;
        d.drop_prefix = "";
        d.latent_channels = m.C;
        d.latent_scale = 16;
        d.size_multiple = 16;
        d.pixel_channels = 3;
        d.slot_rows = 1;
        d.max_tokens = m.max_img;
        d.max_refs = m.max_refs;
        d.cond_opts = RAD_GEN_COND_INPAINT | RAD_GEN_COND_INIT;
        d.ref_area = kRefArea;
        d.ref_shrink_only = 1;
        /* 1024 x 1024, or the largest square under --image-gen-max-pixels. */
        const int64_t side = std::min<int64_t>(64, (int64_t)std::sqrt((double)m.max_img));
        d.default_width = side * 16;
        d.default_height = side * 16;
        d.default_steps = m.distilled ? 4 : 50;
        dit_fill_scheduler(d, meta, 3.0, 1, 0.5, 1.15, 256, 4096);
        d.shift_empirical_mu = 1;
        d.default_cfg = m.distilled ? 1.0 : 4.0;
        d.default_negative = "";
        d.max_lanes = m.lanes;
        d.image_out = m.b_img;
        d.cond_rows = cond_rows(m.max_refs);
        d.rope_hw_scale = 1.0;
        d.rope_text_l = 1;
        d.rope_ref_t_stride = 10.0;
        d.pad_multiple = kMaxText;
        d.max_text_tokens = kMaxText;
        d.pad_positions = 1;
        d.pad_token = (int32_t)rad_meta_geti(meta, "pad_token_id", 151643);
        RAD_ARCH_TRY(rad_declare_generator(b, &d));
        /* The distilled release at its trained steps without guidance; the base around its 50 at
         * 4. */
        if (m.distilled) RAD_ARCH_TRY(rad_gen_recommend(b, 4, 4, 1.0, 1.0));
        else RAD_ARCH_TRY(rad_gen_recommend(b, 30, 50, 3.0, 5.0));
    }
    rad_note(b, "rank %d/%d: FLUX.2 [klein]%s -- text encoder %d of %lld layers, DiT %zu double + "
                "%zu single blocks (%lld heads a rank, ff %lld), %s linears",
             m.gt.rank, m.gt.world, m.distilled ? "" : " base", kTaps[kNTaps - 1],
             (long long)m.gt.n_layer, m.dbl.size(), m.single.size(), (long long)gd.n_head,
             (long long)gd.n_ff, gd.w_bf16 ? "bf16" : m.i8 ? "rotated int8" : "quantised");
    return RAD_OK;
}

/* ================================================================== step */
static void step_te(RadCtx* c, const RadBatch* batch, const Model& m) {
    const Geom& g = m.gt;
    const RadGenBatch* G = batch->gen_b;
    const int64_t T = batch->n_tok, E = g.n_embd;
    m.te_buf.step_embed(c, batch->token_ids, T);
    RAD_ISSUE_N(c, m.op_iota, T, brows(m.b_tidx, T));
    const RadOperand pos = rope_pos1(batch, T);
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, 2);
    const RadOperand cuk = praw(G->valid_cu, RAD_I32, 2);
    for (const TeLayer& L : m.te) {
        L.base.step(c, g, m.te_buf, T, pos, cu, &cuk);
        if (L.tap >= 0)
            RAD_ISSUE_N(c, L.op_tap, T, brows(m.te_buf.b_tx, T), brows(m.b_tidx, T),
                        bcol(m.b_taps, L.tap * E, E, T));
    }
}

/* The conditioning: the text through its encoder and context_embedder, each reference picture
 * through the VAE and the latent embedder, all into every lane's store at this branch; a repainted
 * picture's tokens and its mask into the lanes. */
static void step_cond(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t T = batch->n_tok, D = m.gd.n_embd;
    const int64_t base = (int64_t)G->branch * cond_rows(m.max_refs);
    const int64_t store_rows = 2 * m.lanes * cond_rows(m.max_refs);
    const RadOperand lanes = praw(G->lane, RAD_I32, G->n_lane);
    step_te(c, batch, m);
    RAD_ISSUE_N(c, m.op_ctx, T, brows(m.b_taps, T), RAD_W(m.w_ctx), brows(m.b_ctx, T));
    RAD_ISSUE_N(c, m.op_store_t, T, brows(m.b_ctx, T), lanes,
                brow_slice(m.b_store, base, store_rows - base, D));
    int64_t row = T;
    const int64_t n_ref = G->n_px - (G->inpaint ? 1 : 0);
    for (int64_t i = 0; i < G->n_px; ++i) {
        const int32_t off = G->px_h[3 * i], ph = G->px_h[3 * i + 1], pw = G->px_h[3 * i + 2];
        const uint16_t* px = (const uint16_t*)G->px + (int64_t)off * 3;
        const int64_t n = flux2_vae_issue_enc(c, m.enc, m.venc, px, ph, pw, m.C, G->px_cu + 2 * i);
        if (i < n_ref) {
            RAD_ISSUE_N(c, m.op_xr, n, brows(m.venc.b_lat, n), RAD_W(m.w_x), brows(m.b_eemb, n));
            RAD_ISSUE_N(c, m.op_store_r, n, brows(m.b_eemb, n), lanes,
                        brow_slice(m.b_store, base + row, store_rows - base - row, D));
            row += n;
        } else {
            const int64_t L = m.lanes * m.max_img;
            RAD_ISSUE_N(c, m.op_lstore_lat, n, brows(m.venc.b_lat, n), lanes, brows(m.b_inp, L));
            RAD_ISSUE_N(c, m.op_lstore_mask, n, praw2(G->inp_mask, RAD_F32, n, 1), lanes,
                        brows(m.b_mask, L));
        }
    }
}

/* A modulated norm over `rows` rows of `x` from row `r0` (declare_norm); `sum` and `gate` are read
 * when `gated`. */
static void step_norm(RadCtx* c, const Model& m, rad_op op, bool gated, rad_buf x, rad_buf sum,
                      const RadOperand& gate, const RadOperand& s, const RadOperand& cu,
                      int64_t r0, int64_t rows) {
    const int64_t D = m.gd.n_embd;
    const RadOperand sv = gated ? brow_slice(sum, r0, rows, D) : RAD_NONE;
    const RadOperand gv = gated ? gate : RAD_NONE;
    const RadOperand xv = brow_slice(x, r0, rows, D);
    if (norm_codes(m))
        RAD_ISSUE_N(c, op, rows, sv, gv, s, RAD_NONE, cu, xv,
                    brow_slice(m.a_hm.cq(), r0, rows, D),
                    brow_slice(m.a_hm.cs(), r0, rows, D / m.a_hm.cg()), RAD_NONE);
    else
        RAD_ISSUE_N(c, op, rows, sv, gv, s, RAD_NONE, cu, xv, brow_slice(m.a_hm.x, r0, rows, D));
}

/* The rows of a denoising step, mode-major, and each mode's bounds and positions. */
struct Rows {
    int64_t N = 0, S = 0;
    int64_t r0[3] = {}, n[3] = {};
    const int32_t* ccu[3] = {};
    const float* pos[3] = {};
};

static void step_doubles(RadCtx* c, const RadBatch* batch, const Model& m, const Rows& R) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gd;
    const int64_t D = g.n_embd, qd = g.q_dim(), N = R.N, S = R.S;
    const int64_t nt = R.n[kText];
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const RadOperand order = praw(G->mode_rows, RAD_I32, N);
    auto mcu = [&](int k) { return praw(R.ccu[k], RAD_I32, S + 1); };
    for (size_t i = 0; i < m.dbl.size(); ++i) {
        const Double& B = m.dbl[i];
        /* The norm before the attention, the last block's MLP gated in. */
        for (int k = 0; k < 3; ++k) {
            if (R.n[k] <= 0) continue;
            const int s = k == kText ? kTxt : kImg;
            step_norm(c, m, B.s[s].op_n1, i > 0, m.b_xc, m.b_f, bcol(m.b_mod[s], 5 * D, D, S),
                      bcol(m.b_mod[s], 0, 2 * D, S), mcu(k), R.r0[k], R.n[k]);
        }
        B.q_n1.step(c, N);
        B.s[kTxt].qkv.step(c, m.a_hm, m.b_qkv, N, 0, nt);
        B.s[kImg].qkv.step(c, m.a_hm, m.b_qkv, N, nt, N - nt);
        for (int k = 0; k < 3; ++k) {
            if (R.n[k] <= 0) continue;
            const Stream& s = B.s[k == kText ? kTxt : kImg];
            RAD_ISSUE_N(c, s.op_qkr, R.n[k], brow_slice(m.b_qkv, R.r0[k], R.n[k], 3 * qd),
                        praw2(R.pos[k], RAD_F32, 4, R.n[k]), RAD_W(s.w_qn), RAD_W(s.w_kn));
        }
        /* The two streams attend together, each entry's rows side by side. */
        RAD_ISSUE_N(c, B.op_to_joint, N, brows(m.b_qkv, N), order, brows(m.b_qkvj, N));
        RAD_ISSUE_N(c, B.op_attn, N, bcol(m.b_qkvj, 0, qd, N), bcol(m.b_qkvj, qd, qd, N),
                    bcol(m.b_qkvj, 2 * qd, qd, N), cu, brows(m.b_attnj, N));
        RAD_ISSUE_N(c, B.op_from_joint, N, brows(m.b_attnj, N), order, brows(m.a_attn.x, N));
        B.q_attn.step(c, N);
        B.s[kTxt].o.step(c, m.a_attn, m.b_o, N, 0, nt);
        B.s[kImg].o.step(c, m.a_attn, m.b_o, N, nt, N - nt);
        if (B.op_ar1) RAD_ISSUE_N(c, B.op_ar1, N * D, brows(m.b_o, N), RAD_NONE);
        /* The attention gated in, the norm before the MLP. */
        for (int k = 0; k < 3; ++k) {
            if (R.n[k] <= 0) continue;
            const int s = k == kText ? kTxt : kImg;
            step_norm(c, m, B.s[s].op_n2, true, m.b_xc, m.b_o, bcol(m.b_mod[s], 2 * D, D, S),
                      bcol(m.b_mod[s], 3 * D, 2 * D, S), mcu(k), R.r0[k], R.n[k]);
        }
        B.q_n2.step(c, N);
        for (int s = 0; s < 2; ++s) {
            const Stream& st = B.s[s];
            const int64_t r0 = s == kTxt ? 0 : nt, rows = s == kTxt ? nt : N - nt;
            st.ff_in.step(c, m.a_hm, m.b_gu, N, r0, rows);
            st.gq.step(c, m.b_gu, N, r0, rows);
            st.ff_out.step(c, m.a_ffn, m.b_f, N, r0, rows);
        }
        if (B.op_ar2) RAD_ISSUE_N(c, B.op_ar2, N * D, brows(m.b_f, N), RAD_NONE);
    }
    /* The last MLP gated in. */
    for (int k = 0; k < 3; ++k) {
        if (R.n[k] <= 0) continue;
        const int s = k == kText ? kTxt : kImg;
        RAD_ISSUE_N(c, m.op_last[s], R.n[k], brow_slice(m.b_f, R.r0[k], R.n[k], D),
                    bcol(m.b_mod[s], 5 * D, D, S), mcu(k),
                    brow_slice(m.b_xc, R.r0[k], R.n[k], D));
    }
}

static void step_singles(RadCtx* c, const RadBatch* batch, const Model& m, int64_t N, int64_t S) {
    const Geom& g = m.gd;
    const int64_t D = g.n_embd, qd = g.q_dim();
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const RadOperand pos = praw2(batch->gen_b->rope_f, RAD_F32, 4, N);
    const RadOperand s = bcol(m.b_smod, 0, 2 * D, S), gate = bcol(m.b_smod, 2 * D, D, S);
    for (size_t i = 0; i < m.single.size(); ++i) {
        const Single& B = m.single[i];
        step_norm(c, m, B.op_n, i > 0, m.b_h, m.b_sum, gate, s, cu, 0, N);
        B.q_n.step(c, N);
        B.qkv.step(c, m.a_hm, m.b_qkv, N);
        B.ff_in.step(c, m.a_hm, m.b_gu, N);
        RAD_ISSUE_N(c, B.op_qkr, N, brows(m.b_qkv, N), pos, RAD_W(B.w_qn), RAD_W(B.w_kn));
        RAD_ISSUE_N(c, B.op_attn, N, bcol(m.b_qkv, 0, qd, N), bcol(m.b_qkv, qd, qd, N),
                    bcol(m.b_qkv, 2 * qd, qd, N), cu, brows(m.a_attn.x, N));
        B.q_attn.step(c, N);
        B.o.step(c, m.a_attn, m.b_o, N);
        B.gq.step(c, m.b_gu, N);
        B.ff_out.step(c, m.a_ffn, m.b_f, N);
        RAD_ISSUE_N(c, B.op_sum, N, brows(m.b_o, N), brows(m.b_f, N), brows(m.b_sum, N));
        if (B.op_ar) RAD_ISSUE_N(c, B.op_ar, N * D, brows(m.b_sum, N), RAD_NONE);
    }
    RAD_ISSUE_N(c, m.op_lasts, N, brows(m.b_sum, N), gate, cu, brows(m.b_h, N));
}

static void step_denoise(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gd;
    const int64_t N = batch->n_tok, S = batch->n_seq, NI = G->n_img, D = g.n_embd;
    const int64_t nt = G->n_mode_h[kText], nr = G->n_mode_h[kRefs];
    const RadOperand icu = praw(G->img_cu, RAD_I32, S + 1);
    const RadOperand lanes = praw(G->lane, RAD_I32, S);
    const int64_t LR = m.lanes * m.max_img;

    /* ---- the timestep embedding and every modulation */
    RAD_ISSUE_N(c, m.op_tp, S, praw(G->sigma, RAD_F32, S), brows(m.b_tp, S));
    RAD_ISSUE_N(c, m.op_t1, S, brows(m.b_tp, S), RAD_W(m.w_t1), brows(m.b_e1, S));
    RAD_ISSUE_N(c, m.op_ts, S, brows(m.b_e1, S), brows(m.b_e1s, S));
    RAD_ISSUE_N(c, m.op_t2, S, brows(m.b_e1s, S), RAD_W(m.w_t2), brows(m.b_temb, S));
    RAD_ISSUE_N(c, m.op_act, S, brows(m.b_temb, S), brows(m.b_act, S));
    for (int s = 0; s < 2; ++s)
        RAD_ISSUE_N(c, m.op_mod[s], S, brows(m.b_act, S), RAD_W(m.w_mod[s]), brows(m.b_mod[s], S));
    RAD_ISSUE_N(c, m.op_smod, S, brows(m.b_act, S), RAD_W(m.w_smod), brows(m.b_smod, S));
    RAD_ISSUE_N(c, m.op_fmod, S, brows(m.b_act, S), RAD_W(m.w_fmod), brows(m.b_fmod, S));

    /* ---- the rows, mode-major in `xc`: the store's text and pictures, the image's latents */
    dit_issue_randn_gather(c, m.op_randn, m.op_lgather, NI, S, G, lanes, icu, m.b_state, LR,
                           m.b_lat, m.b_inp);
    RAD_ISSUE_N(c, m.op_xi, NI, brows(m.b_lat, NI), RAD_W(m.w_x),
                brow_slice(m.b_xc, nt + nr, NI, D));
    if (nt + nr > 0)
        RAD_ISSUE_N(c, m.op_gtxt, nt + nr, brows(m.b_store, 2 * m.lanes * cond_rows(m.max_refs)),
                    praw(G->mode_src, RAD_I32, nt + nr), brows(m.b_xc, nt + nr));

    Rows R;
    R.N = N;
    R.S = S;
    R.r0[kText] = 0;
    R.r0[kRefs] = nt;
    R.r0[kImage] = nt + nr;
    R.n[kText] = nt;
    R.n[kRefs] = nr;
    R.n[kImage] = NI;
    for (int k = 0; k < 3; ++k) {
        R.ccu[k] = G->mode_ccu + k * (S + 1);
        /* This mode's positions, a dense [4, n] block at 4 r0. */
        R.pos[k] = G->mode_rope_f + 4 * R.r0[k];
    }
    step_doubles(c, batch, m, R);

    /* ---- joined entry by entry, then the single blocks */
    RAD_ISSUE_N(c, m.op_join, N, brows(m.b_xc, N), praw(G->mode_rows, RAD_I32, N),
                brows(m.b_h, N));
    step_singles(c, batch, m, N, S);

    /* ---- the image rows out */
    RAD_ISSUE_N(c, m.op_gimg, NI, brows(m.b_h, N), praw(G->img_rows, RAD_I32, NI),
                brows(m.b_hi, NI));
    RAD_ISSUE_N(c, m.op_nout, NI, RAD_NONE, RAD_NONE, brows(m.b_fmod, S), RAD_NONE, icu,
                brows(m.b_hi, NI), brows(m.b_fz, NI));
    RAD_ISSUE_N(c, m.op_pout, NI, brows(m.b_fz, NI), RAD_W(m.w_pout), brows(m.b_v, NI));
    dit_issue_flow_euler(c, m.op_euler, NI, S, G, lanes, icu, m.b_v, m.b_state, m.b_prev, LR,
                         m.b_inp, m.b_mask);
}

static void step_decode(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t H = G->dec_height / 16, W = G->dec_width / 16, C = m.C, zc = C / 4;
    const rad_buf src = G->dec_preview ? m.b_prev : m.b_state;
    flux2_vae_issue_in(c, m.vdec_in, m.b_dl, m.b_decin, m.b_cu4, src,
                       (int64_t)G->dec_lane * m.max_img, H, W, C, zc,
                       praw(batch->cu_seqlens + 1, RAD_I32, 1));
    m.dec.issue(c, 2 * H, 2 * W, brows(m.b_cu4, 2), nullptr);
    const int64_t npx = (int64_t)G->dec_height * G->dec_width;
    RAD_ISSUE_N(c, m.op_rgb, npx, RAD_P_T2(rad_buf_ptr(c, m.dec_out.buf), RAD_BF16, npx, 3),
                RAD_P_T2(rad_buf_ptr(c, m.b_img), RAD_U8, npx, 3));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    dit_step_dispatch(c, batch, "flux2",
                      [&]() { step_cond(c, batch, m); },
                      [&]() { step_denoise(c, batch, m); },
                      [&]() { step_decode(c, batch, m); });
}

/* ================================================================== the probe */
/* The rows a pass carries: an image at the largest size (under --image-gen-max-pixels) with its
 * text and reference pictures (under --image-gen-max-refs), both branches of guidance. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    const int64_t refs = reference_count(out->gen_max_refs);
    out->gen_rows = 2 * (image_tokens(out->gen_max_pixels) + cond_rows(refs));
    out->gen_patches = 0;
    return RAD_OK;
}

}  /* namespace flux2 */

#ifndef RAD_ARCH_NO_EXPORTS
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(flux2)
RAD_ARCH_PLUGIN_CLAIMS(flux2, "0.1.0",
                       "FLUX.2 [klein] 4B and 9B and their bases: Qwen3's stacked layers, a "
                       "double- and single-stream diffusion transformer over the text, up to ten "
                       "reference pictures and the image, and FLUX.2's VAE; bf16 or rotated "
                       "int8 linears",
                       { "flux2klein", "", 0, 0 })
#endif
