/* zimage -- Z-Image (Tongyi-MAI): text to an RGB image.
 *
 * ============================== THE MODEL ==============================
 *
 * Three networks behind one prompt (diffusers' ZImagePipeline):
 *
 *   Conditioning network: Qwen3-4B over the prompt in its chat template
 *   (`<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`), at most 512 tokens. The
 *   generator reads hidden_states[-2], the output of layer 35 of 36 before the final norm, so the
 *   last layer is not run.
 *
 *   Denoiser: a 6B single-stream diffusion transformer of 3840 (30 heads of 128). The caption goes
 *   through `cap_embedder` (an RMS norm and a linear) and two unmodulated `context_refiner`
 *   blocks; the image, 2 x 2 latent pixels a token (64 values, (row, column, channel) with the
 *   channel innermost), through `x_embedder` and two modulated `noise_refiner` blocks; then 30
 *   modulated blocks run over [image | caption]. A block:
 *
 *     h += tanh(g_msa) RMSNorm2(attn(RMSNorm1(h) (1 + s_msa)))
 *     h += tanh(g_mlp) FFNNorm2(SwiGLU(FFNNorm1(h) (1 + s_mlp)))
 *
 *   the four modulations a linear of the time embedding (no shift, no activation before it), the
 *   attention full over the entry's rows with per-head q/k RMS norms and a three-axis rotary of
 *   adjacent pairs (sections 16/24/24, theta 256). Each part is padded to a multiple of 32 rows
 *   with its learned pad token (`cap_pad_token`, `x_pad_token`), and the pad rows are attended
 *   like any other. Caption row i sits at (1 + i, 0, 0), image token (h, w) at (L + 1, h, w) for
 *   a padded caption of L rows, an image pad row at (0, 0, 0). The time is 1 - sigma: a [cos |
 *   sin] sinusoid of 1000 t and an MLP to 256 values, which every modulation reads; the output
 *   layer is a LayerNorm times (1 + a linear of silu of it). The model predicts -v.
 *
 *   Decoder: FLUX.1's VAE (AutoencoderKL), 16 channels at 8x, latent / 0.3611 + 0.1159.
 *
 * The context refiner does not read the time, so the conditioning pass runs it and leaves each
 * lane's refined caption in its store; every denoising step lays out [image | image pad |
 * caption] per entry itself (plan_denoise), since neither the pad rows nor the positions are the
 * core's joint layout.
 *
 * Z-Image-Turbo samples 8 Euler steps without guidance on diffusers' linspace(1, 1/8, 8) shifted
 * by 3, ending at 0. The base model (shift 6) is the same graph; it takes its steps and guidance
 * from the request.
 *
 * ============================== WHAT IS QUANTISED ==============================
 *
 * Every linear of the language model and of the DiT's blocks (the refiners included) is a LinearQ
 * (rad_linear.h), bf16 throughout when the first block's projection is plain, rotated int8 (IQ8R)
 * when it is; the embedders, the time MLP, the modulations, the output layer and the VAE stay
 * bf16.
 *
 * ============================== TENSOR PARALLEL ==============================
 *
 * The language model and the DiT blocks split by heads and feed-forward width, one all-reduce
 * after the attention's output and one after the feed-forward. Everything else runs on every
 * rank.
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_flux2_vae.h>
#include <arch/rad_block_text_enc.h>
#include <arch/rad_dit_common.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace zimage {

using namespace rad::arch;

/* ================================================================== the model's constants */
/* The largest image: 2048 x 2048 pixels, 16384 latent tokens; --image-gen-max-pixels lowers it. */
enum { kMaxImageTokens = 16384 };
/* The prompt, at most: the pipeline's max_sequence_length, already a multiple of kSeqMulti. */
enum { kMaxText = 512 };
/* Every part of a sequence is padded to a multiple of this many rows (SEQ_MULTI_OF). */
enum { kSeqMulti = 32 };
/* Images in flight, at most; --max-num-seqs lowers it. */
enum { kMaxLanes = 2 };
/* The time embedding's width (ADALN_EMBED_DIM) and its MLP's hidden width. */
enum { kAdaln = 256, kTMid = 1024 };
/* A latent token is 2 x 2 latent pixels of 16 channels. */
enum { kZc = 16, kC = 4 * kZc };

static inline int64_t image_tokens(int64_t px) {
    return px > 0 ? std::clamp<int64_t>(px / 256, 1, kMaxImageTokens) : (int64_t)kMaxImageTokens;
}
static inline int64_t pad_rows(int64_t n) { return (kSeqMulti - n % kSeqMulti) % kSeqMulti; }

/* ================================================================== the layouts */
/* One denoising pass's rows, entry by entry. The noise refiner's rows are each entry's image
 * tokens and then its pad rows; the blocks' rows are those again and then the entry's caption.
 * `xsrc` picks each refiner row from the compact image rows (>= 0) or the pad token (-1);
 * `jsrc` each block row from the conditioning store (>= 0) or the refiner's rows (-1 - k);
 * `jimg` each compact image row's place among the block rows. Positions are [3, rows]. */
struct Plan {
    std::vector<int32_t> xsrc, xcu, jsrc, jcu, jimg;
    std::vector<float>   xpos, jpos;
};

/* `entry_h` [S, 4]: the caption's rows, the height and width in pixels, the branch; `lane` [S]. */
static void plan_denoise(int64_t S, const int32_t* entry_h, const int32_t* lane, int64_t cond_rows,
                         Plan* p) {
    int64_t nx = 0, nj = 0;
    for (int64_t e = 0; e < S; ++e) {
        const int64_t n = (int64_t)(entry_h[4 * e + 1] / 16) * (entry_h[4 * e + 2] / 16);
        nx += n + pad_rows(n);
        nj += n + pad_rows(n) + entry_h[4 * e];
    }
    p->xsrc.assign((size_t)nx, -1);
    p->jsrc.assign((size_t)nj, 0);
    p->xpos.assign((size_t)(3 * nx), 0.0f);
    p->jpos.assign((size_t)(3 * nj), 0.0f);
    p->xcu.assign(1, 0);
    p->jcu.assign(1, 0);
    p->jimg.clear();
    int64_t img = 0, x = 0, j = 0;
    for (int64_t e = 0; e < S; ++e) {
        const int64_t L = entry_h[4 * e], W = entry_h[4 * e + 2] / 16;
        const int64_t n = (int64_t)(entry_h[4 * e + 1] / 16) * W, np = n + pad_rows(n);
        const int64_t store = (2 * (int64_t)lane[e] + entry_h[4 * e + 3]) * cond_rows;
        for (int64_t k = 0; k < np; ++k, ++x, ++j) {
            float pos[3] = { 0.0f, 0.0f, 0.0f };
            if (k < n) {
                p->xsrc[(size_t)x] = (int32_t)(img + k);
                p->jimg.push_back((int32_t)j);
                pos[0] = (float)(L + 1);
                pos[1] = (float)(k / W);
                pos[2] = (float)(k % W);
            }
            p->jsrc[(size_t)j] = (int32_t)(-1 - x);
            for (int c = 0; c < 3; ++c) {
                p->xpos[(size_t)(c * nx + x)] = pos[c];
                p->jpos[(size_t)(c * nj + j)] = pos[c];
            }
        }
        for (int64_t i = 0; i < L; ++i, ++j) {
            p->jsrc[(size_t)j] = (int32_t)(store + i);
            p->jpos[(size_t)j] = (float)(1 + i);
        }
        img += n;
        p->xcu.push_back((int32_t)x);
        p->jcu.push_back((int32_t)j);
    }
}

/* The caption's positions: row i at (1 + i, 0, 0), [3, T]. */
static void plan_caption(int64_t T, std::vector<float>* pos) {
    pos->assign((size_t)(3 * T), 0.0f);
    for (int64_t i = 0; i < T; ++i) (*pos)[(size_t)i] = (float)(1 + i);
}

/* The decoder's input from an H x W token grid: token (h, w) holds latent pixels (2h + i, 2w + j)
 * as (i, j, c), so its half i is 32 contiguous values of latent row 2h + i. Read as rows of 32,
 * row (2h + i) W + w of the latent image is row 2 (h W + w) + i of the tokens. */
static void plan_unpack(int64_t H, int64_t W, std::vector<int32_t>* idx) {
    idx->resize((size_t)(2 * H * W));
    for (int64_t h = 0; h < H; ++h)
        for (int64_t i = 0; i < 2; ++i)
            for (int64_t w = 0; w < W; ++w)
                (*idx)[(size_t)((2 * h + i) * W + w)] = (int32_t)(2 * (h * W + w) + i);
}

/* ================================================================== the model */
struct Block {
    bool       mod = true;
    rad_weight w_n1 = 0, w_n2 = 0, w_f1 = 0, w_f2 = 0, w_qn = 0, w_kn = 0, w_mod = 0, b_mod = 0;
    LinearQ    qkv{}, o{}, ff_in{}, ff_out{};
    GateQuant  gq{};
    QuantAct   q_attn{}, q_n{};
    rad_op     op_mod = 0, op_n1 = 0, op_qkr = 0, op_attn = 0, op_ar1 = 0, op_on = 0, op_g1 = 0;
    rad_op     op_n2 = 0, op_ar2 = 0, op_fn = 0, op_g2 = 0;
};

enum : int {
    kGrpCtx    = 1000,   /* the caption's embedder; its refiner kGrpCtx + 1.. */
    kGrpVaeDec = 1200,
    kGrpDit    = 2000,   /* model-level weights; the noise refiner and the blocks kGrpDit + 1.. */
};

struct Model {
    Names nm{""};
    Geom  gt{}, gd{};
    int64_t max_img = kMaxImageTokens, lanes = kMaxLanes;
    int64_t rows = 0;     /* the most rows a pass lays out, image pad rows included */
    int64_t img_rows = 0; /* the most image tokens a pass carries: the core's rows */
    char    sections[48] = {};

    /* ---- the language model, the caption's embedder and pad token */
    QwenTeBufs te_buf{};
    std::vector<QwenTeLayer> te;
    rad_weight w_cn = 0, w_cp = 0, b_cp = 0, w_cpad = 0;
    rad_op  op_cn = 0, op_cp = 0, op_cfill = 0, op_cpad = 0, op_store = 0;
    rad_buf b_cn = 0, b_cpos = 0;

    /* ---- the time and every modulation */
    rad_weight w_t1 = 0, b_t1 = 0, w_t2 = 0, b_t2 = 0, w_fs = 0, b_fs = 0;
    rad_op  op_t = 0, op_tp = 0, op_t1 = 0, op_ts = 0, op_t2 = 0, op_tcs = 0, op_fs = 0,
            op_sszero = 0, op_ss1 = 0, op_ss2 = 0, op_zero = 0;
    rad_buf b_t = 0, b_tp = 0, b_e1 = 0, b_e1s = 0, b_tc = 0, b_tcs = 0, b_fsc = 0, b_mod = 0,
            b_ss = 0, b_zero = 0;

    /* ---- the DiT */
    rad_weight w_xi = 0, b_xi = 0, w_xpad = 0, w_pout = 0, b_pout = 0;
    rad_op  op_randn = 0, op_lgather = 0, op_xi = 0, op_xfill = 0, op_xpad = 0, op_xsrc = 0,
            op_xcopy = 0, op_join = 0, op_gimg = 0, op_nout = 0, op_pout = 0, op_neg = 0,
            op_euler = 0;
    rad_buf b_lat = 0, b_xc = 0, b_xp = 0, b_xe = 0, b_h = 0, b_qkv = 0, b_o = 0, b_on = 0,
            b_gu = 0, b_f = 0, b_hi = 0, b_fz = 0, b_v = 0, b_vn = 0;
    rad_buf b_xsrc = 0, b_xcu = 0, b_xpos = 0, b_jsrc = 0, b_jcu = 0, b_jpos = 0, b_jimg = 0;
    ActQ  a_hm{}, a_attn{}, a_ffn{};
    std::vector<Block> ctx, noise, blocks;
    LinearQ qkv0{};
    bool      i8 = false, norm_i8 = false;
    int64_t   g8 = RAD_SCALE_GROUP;

    /* ---- per-image state and conditioning store (PERSIST) */
    rad_buf b_state = 0, b_prev = 0, b_store = 0;

    /* ---- the decoder */
    Vae         dec{};
    Flux2VaeDec vdec{};
    rad_op  op_dl = 0, op_unpack = 0, op_cu4 = 0;
    rad_buf b_dl = 0, b_decin = 0, b_cu4 = 0, b_didx = 0;
};

static Model g_model[MAX_SLOTS];

/* ================================================================== check_format */
static int check_format(const RadModelMeta* meta) {
    const char* arch = rad_meta_gets(meta, "pipeline._class_name", "");
    if (std::strcmp(arch, "ZImagePipeline") != 0) {
        fprintf(stderr, "radiance: zimage: the container's pipeline is '%s', not Z-Image's\n",
                arch);
        return RAD_E_UNSUPPORTED;
    }
    if (rad_meta_geti(meta, "transformer.in_channels", kZc) != kZc ||
        rad_meta_geti(meta, "vae.latent_channels", kZc) != kZc ||
        meta_list(meta, "transformer.all_patch_size") != std::vector<double>{ 2 } ||
        meta_list(meta, "transformer.all_f_patch_size") != std::vector<double>{ 1 }) {
        fprintf(stderr, "radiance: zimage: the DiT must read 2 x 2 patches of a 16-channel VAE\n");
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ================================================================== LoRA names */
/* ComfyUI's and the original code's module names (comfy/utils.py, z_image_to_diffusers) beside
 * the checkpoint's own, which diffusers-trained adapters use. */
static int declare_lora_names(RadBuilder* b, int64_t D) {
    std::vector<LoraName> n;
    for (const char* blk : { "layers.#.", "noise_refiner.#.", "context_refiner.#." }) {
        const std::string s = blk;
        n.push_back({ s + "attention.qkv", s + "attention.to_q", 0, D, 0 });
        n.push_back({ s + "attention.qkv", s + "attention.to_k", D, 2 * D, 0 });
        n.push_back({ s + "attention.qkv", s + "attention.to_v", 2 * D, 3 * D, 0 });
        n.push_back({ s + "attention.out", s + "attention.to_out.0" });
    }
    n.push_back({ "x_embedder", "all_x_embedder.2-1" });
    n.push_back({ "final_layer.linear", "all_final_layer.2-1.linear" });
    n.push_back({ "final_layer.adaLN_modulation.1", "all_final_layer.2-1.adaLN_modulation.1" });
    return lora_names(b, "transformer.", kLoraDiffusionSpellings, n);
}

/* ================================================================== declare */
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
    return q ? rw(b, op, { m.b_ss, m.b_zero, m.b_h }, { m.a_hm.cq(), m.a_hm.cs() })
             : rw(b, op, { m.b_ss, m.b_zero, m.b_h }, { m.a_hm.x });
}

/* An RMS norm with a gain over an all-zero [shift | scale] table: a plain gained norm rounded as
 * the reference's (the norm, then the gain, each rounded). */
static rad_op plain_norm(RadBuilder* b, const Model& m, int64_t rows, rad_weight w, rad_buf x,
                         rad_buf z) {
    return rw(b, RAD_OP(b, "rms_mod",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", m.gd.n_embd),
                                   RAD_F64("eps", m.gd.eps), RAD_INT("gated", 0),
                                   RAD_STR("dtype", "bf16"), RAD_STR("norm", "rms")),
                        RAD_WEIGHTS(w)),
              { x, m.b_zero }, { z });
}

/* One block of `pre` (transformer.layers.i, .noise_refiner.i or .context_refiner.i). A modulated
 * block writes its (scale_msa, gate_msa, scale_mlp, gate_mlp) into the shared table; an
 * unmodulated one adds its normed branches ungated. */
static int declare_block(RadBuilder* b, Model& m, Block& B, const char* pre, const char* dn,
                         int grp, int64_t rows) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t D = g.n_embd, qd = g.q_dim(), hd = g.head_dim, S = g.max_seqs;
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
    if (B.mod) {
        B.op_mod = dit_dense_bias(b, nm, nm.f("%s.mod", dn), nm.ckpt("%s.adaLN_modulation.0", pre),
                                  4 * D, kAdaln, S, m.b_tc, m.b_mod, &B.w_mod, &B.b_mod,
                                  RAD_ACCESS_PER_TOKEN, grp);
        if (!B.op_mod) return RAD_E_INVAL;
    }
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
                                       RAD_STR("mode", "gptj_blocks"), RAD_INT("rotary_dim", hd),
                                       RAD_STR("sections", m.sections)),
                            RAD_WEIGHTS(B.w_qn, B.w_kn)),
                  { m.b_qkv }, { m.b_qkv });
    B.op_attn = dit_attn_dense(b, "attn_dense", rows, hd, 1, 0, { m.b_qkv }, m.a_attn.x, rows);
    RAD_ARCH_TRY(B.q_attn.declare(b, g, m.a_attn, qd));
    RAD_ARCH_TRY(B.o.declare(b, nm, g, nm.f("%s.attn_output", dn), D, qd, RAD_SHARD_COL,
                             grp_layer(grp), { nm.ckpt("%s.attention.to_out.0.weight", pre) },
                             m.a_attn, m.b_o, rows));
    B.op_ar1 = decl_all_reduce_tp(b, g, m.b_o, rows);
    B.op_on = plain_norm(b, m, rows, B.w_n2, m.b_o, m.b_on);
    B.op_g1 = B.mod ? dit_gate_add(b, rows, D, "tanh", { m.b_on, m.b_mod, m.b_h }, m.b_h)
                    : add_op(b, rows, D, m.b_h, m.b_on, m.b_h);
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
    B.op_fn = plain_norm(b, m, rows, B.w_f2, m.b_f, m.b_on);
    B.op_g2 = B.mod ? dit_gate_add(b, rows, D, "tanh", { m.b_on, m.b_mod, m.b_h }, m.b_h)
                    : add_op(b, rows, D, m.b_h, m.b_on, m.b_h);
    return B.op_n1 && B.op_qkr && B.op_attn && B.op_on && B.op_g1 && B.op_n2 && B.op_fn &&
                   B.op_g2
               ? RAD_OK : RAD_E_INVAL;
}

/* The blocks' shared buffers, the time and the modulation tables: the caption's refiner in the
 * conditioning pass runs on them too. */
static int declare_shared(RadBuilder* b, Model& m, int64_t nmod) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = m.rows, S = g.max_seqs, D = g.n_embd, qd = g.q_dim();
    m.b_h = decl_b(b, nm.f("dit.h"), RAD_BF16, { T, D });
    m.a_hm.x = decl_b(b, nm.f("dit.hm"), RAD_BF16, { T, D });
    RAD_ARCH_TRY(m.a_hm.declare_pair(b, nm, g, "dit.hm", D, 0, m.i8, m.g8, "had_quant_act_i8g"));
    m.b_qkv = decl_b(b, nm.f("dit.qkv"), RAD_BF16, { T, 3 * qd });
    m.a_attn.x = decl_b(b, nm.f("dit.attn"), RAD_BF16, { T, qd });
    /* The attention's scale group is its reader's, the first block's output projection, which a
     * recipe keeps narrower than the other linears: 3840 columns are 1920 a rank at two, which
     * whole 128s tile and whole 256s do not (z-image-turbo-iq8r.recipe). The probe maps the
     * weight through the block's own LinearQ, which then does not map it again. */
    int64_t attn_g8 = m.g8;
    if (m.i8) {
        const bool ctx = !m.ctx.empty();
        RAD_ARCH_TRY((ctx ? m.ctx[0] : m.blocks[0]).o.probe(
            b, nm, g, nm.f(ctx ? "dit.ctx.0.attn_output" : "dit.blk.0.attn_output"),
            { ctx ? "transformer.context_refiner.0.attention.to_out.0.weight"
                  : "transformer.layers.0.attention.to_out.0.weight" }));
        attn_g8 = (ctx ? m.ctx[0] : m.blocks[0]).o.probed_g8;
    }
    RAD_ARCH_TRY(m.a_attn.declare_pair(b, nm, g, "dit.attn", qd, 0, m.i8, attn_g8,
                                       "had_quant_act_i8g"));
    m.b_o  = decl_b(b, nm.f("dit.o"), RAD_BF16, { T, D });
    m.b_on = decl_b(b, nm.f("dit.on"), RAD_BF16, { T, D });
    m.b_gu = decl_b(b, nm.f("dit.gate_up"), RAD_BF16, { T, 2 * g.n_ff });
    m.a_ffn.x = decl_b(b, nm.f("dit.ffn"), RAD_BF16, { T, g.n_ff });
    RAD_ARCH_TRY(m.a_ffn.declare_pair(b, nm, g, "dit.ffn", g.n_ff, 0, m.i8, m.g8,
                                      "gated_had_quant_i8g"));
    m.b_f = decl_b(b, nm.f("dit.f"), RAD_BF16, { T, D });
    m.norm_i8 = m.i8 && m.a_hm.q8_fed && rad_op_declared(b, "rms_mod_had_quant_i8g") != 0;

    /* ---- the time: t = 1 - sigma (f32), its [cos | sin] sinusoid of 1000 t at frequencies
     * exp(-ln(1e4) i / 128), the MLP; the output layer's scale reads silu of it */
    m.b_t   = decl_b(b, nm.f("dit.t"), RAD_F32, { S });
    m.b_tp  = decl_b(b, nm.f("dit.tp"), RAD_BF16, { S, kAdaln });
    m.b_e1  = decl_b(b, nm.f("dit.e1"), RAD_BF16, { S, kTMid });
    m.b_e1s = decl_b(b, nm.f("dit.e1s"), RAD_BF16, { S, kTMid });
    m.b_tc  = decl_b(b, nm.f("dit.tc"), RAD_BF16, { S, kAdaln });
    m.b_tcs = decl_b(b, nm.f("dit.tcs"), RAD_BF16, { S, kAdaln });
    m.b_fsc = decl_b(b, nm.f("dit.fscale"), RAD_BF16, { S, D });
    m.op_t = rw(b, RAD_OP(b, "chan_affine",
                          RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", 1), RAD_STR("mul", "-1"),
                                     RAD_STR("add", "1"), RAD_STR("mode", "fma"),
                                     RAD_INT("round", 0), RAD_STR("dtype", "f32")),
                          RAD_NOWEIGHTS),
                {}, { m.b_t });
    m.op_tp = rw(b, RAD_OP(b, "timestep_embed",
                           RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", kAdaln),
                                      RAD_F64("scale", 1000.0), RAD_F64("max_period", 1e4),
                                      RAD_INT("round", 0), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_t }, { m.b_tp });
    const int gx = kGrpDit;
    m.op_t1 = dit_dense_bias(b, nm, "dit.t1", "transformer.t_embedder.mlp.0", kTMid, kAdaln, S,
                             m.b_tp, m.b_e1, &m.w_t1, &m.b_t1, RAD_ACCESS_PER_TOKEN, gx);
    /* The release stores the DiT and the VAE f32, which are served bf16 as diffusers runs them:
     * a recipe casts them. */
    if (weight_codes_dtype(b, "dit.t1.weight", RAD_BF16) != RAD_BF16) {
        fprintf(stderr, "radiance: zimage: 'dit.t1.weight' is stored %s; convert with "
                        "data/recipes/z-image-turbo-bf16.recipe or z-image-turbo-iq8r.recipe, "
                        "which cast the release's f32 tensors\n",
                rad_dtype_name(weight_codes_dtype(b, "dit.t1.weight", RAD_BF16)));
        return RAD_E_UNSUPPORTED;
    }
    m.op_ts = unary(b, "silu", S, kTMid, m.b_e1, m.b_e1s);
    m.op_t2 = dit_dense_bias(b, nm, "dit.t2", "transformer.t_embedder.mlp.2", kAdaln, kTMid, S,
                             m.b_e1s, m.b_tc, &m.w_t2, &m.b_t2, RAD_ACCESS_PER_TOKEN, gx);
    m.op_tcs = unary(b, "silu", S, kAdaln, m.b_tc, m.b_tcs);
    m.op_fs = dit_dense_bias(b, nm, "dit.final.mod",
                             "transformer.all_final_layer.2-1.adaLN_modulation.1",
                             D, kAdaln, S, m.b_tcs, m.b_fsc, &m.w_fs, &m.b_fs,
                             RAD_ACCESS_PER_TOKEN, gx);
    if (!m.op_t || !m.op_tp || !m.op_t1 || !m.op_ts || !m.op_t2 || !m.op_tcs || !m.op_fs)
        return RAD_E_INVAL;

    /* ---- every modulated block's table, block i's S rows at i S of `mod`, and the norms'
     * tables: `ss` row (i S + e) is [0 | s_msa | 0 | s_mlp], `zero` is [0 | 0] (an unmodulated
     * norm) */
    m.b_mod  = decl_b(b, nm.f("dit.mod"), RAD_BF16, { nmod * S, 4 * D });
    m.b_ss   = decl_b(b, nm.f("dit.ss"), RAD_BF16, { nmod * S, 4 * D });
    m.b_zero = decl_b(b, nm.f("dit.zero"), RAD_BF16, { S, 2 * D });
    m.op_sszero = dit_fill(b, nmod * S, 4 * D, 0.0, m.b_ss);
    m.op_zero = dit_fill(b, S, 2 * D, 0.0, m.b_zero);
    m.op_ss1 = cast_op(b, nmod * S, D, "bf16", "bf16", m.b_mod, m.b_ss);
    m.op_ss2 = cast_op(b, nmod * S, D, "bf16", "bf16", m.b_mod, m.b_ss);
    return m.op_sszero && m.op_zero && m.op_ss1 && m.op_ss2 ? RAD_OK : RAD_E_INVAL;
}

/* The language model to layer 35, the caption's embedder, its pad rows, its refiner, into every
 * lane's store at the pass's branch. */
static int declare_cond(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Geom& g = m.gt;
    Names& nm = m.nm;
    const int64_t T = kMaxText, E = g.n_embd, D = m.gd.n_embd;
    QwenTeCfg cfg{};
    cfg.ckpt_pre       = "model";
    cfg.max_tok        = T;
    cfg.linear_max_tok = T;
    cfg.i8             = m.i8;
    cfg.g8             = m.g8;
    RAD_ARCH_TRY(m.te_buf.declare(b, nm, g, cfg));
    if (E != rad_meta_geti(meta, "transformer.cap_feat_dim", 2560) || g.n_layer < 2) {
        fprintf(stderr, "radiance: zimage: the DiT reads %lld-wide captions and the text encoder "
                        "writes %lld\n",
                (long long)rad_meta_geti(meta, "transformer.cap_feat_dim", 0), (long long)E);
        return RAD_E_INVAL;
    }
    m.te.resize((size_t)(g.n_layer - 1));
    for (int l = 0; l < (int)m.te.size(); ++l)
        RAD_ARCH_TRY(m.te[(size_t)l].declare(b, nm, g, m.te_buf, cfg, l));

    m.w_cn = wcopy(b, nm.f("ctx.norm.weight"), nm.ckpt("transformer.cap_embedder.0.weight"),
                   RAD_BF16, { E }, RAD_ACCESS_PER_REQUEST, kGrpCtx);
    if (!m.w_cn) return RAD_E_INVAL;
    m.b_cn = decl_b(b, nm.f("ctx.normed"), RAD_BF16, { T, E });
    m.op_cn = rmsnorm_op(b, T, E, m.gd.eps, m.w_cn, m.te_buf.b_tx, m.b_cn);
    m.op_cp = dit_dense_bias(b, nm, "ctx.proj", "transformer.cap_embedder.1", D, E, T, m.b_cn,
                             m.b_h, &m.w_cp, &m.b_cp, RAD_ACCESS_PER_REQUEST, kGrpCtx);
    m.w_cpad = wcopy(b, nm.f("ctx.pad"), nm.ckpt("transformer.cap_pad_token"), RAD_BF16, { 1, D },
                     RAD_ACCESS_PER_REQUEST, kGrpCtx);
    if (!m.w_cpad) return RAD_E_INVAL;
    m.op_cfill = dit_fill(b, kSeqMulti, D, 0.0, m.b_h);
    m.op_cpad = rw(b, RAD_OP(b, "table_add",
                             RAD_PARAMS(RAD_RANGE("M", 1, kSeqMulti), RAD_INT("n", D),
                                        RAD_INT("L", 1), RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(m.w_cpad)),
                   { m.b_h }, { m.b_h });
    m.b_cpos = decl_b(b, nm.f("ctx.posf"), RAD_F32, { 3, T }, RAD_BUF_PERSIST);
    for (size_t i = 0; i < m.ctx.size(); ++i)
        RAD_ARCH_TRY(declare_block(b, m, m.ctx[i],
                                   nm.ckpt("transformer.context_refiner.%d", (int)i),
                                   nm.f("dit.ctx.%d", (int)i), kGrpCtx + 1 + (int)i, T));
    m.op_store = dit_lane_store(b, T, D, 2 * kMaxText, "bf16", m.b_h, m.b_store);
    return m.te_buf.op_embed && m.op_cn && m.op_cp && m.op_cfill && m.op_cpad && m.op_store
               ? RAD_OK : RAD_E_INVAL;
}

static int declare_dit(RadBuilder* b, Model& m) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = m.rows, S = g.max_seqs, D = g.n_embd;
    const int gx = kGrpDit;
    const int64_t NI = m.img_rows, NX = NI + (kSeqMulti - 1) * S;
    const int64_t nr = (int64_t)m.noise.size();

    /* ---- the plan's indices and positions, which every pass uploads (plan_denoise) */
    m.b_xsrc = decl_b(b, nm.f("dit.xsrc"), RAD_I32, { NX }, RAD_BUF_PERSIST);
    m.b_xcu  = decl_b(b, nm.f("dit.xcu"), RAD_I32, { S + 1 }, RAD_BUF_PERSIST);
    m.b_xpos = decl_b(b, nm.f("dit.xposf"), RAD_F32, { 3, NX }, RAD_BUF_PERSIST);
    m.b_jsrc = decl_b(b, nm.f("dit.jsrc"), RAD_I32, { T }, RAD_BUF_PERSIST);
    m.b_jcu  = decl_b(b, nm.f("dit.jcu"), RAD_I32, { S + 1 }, RAD_BUF_PERSIST);
    m.b_jpos = decl_b(b, nm.f("dit.jposf"), RAD_F32, { 3, T }, RAD_BUF_PERSIST);
    m.b_jimg = decl_b(b, nm.f("dit.jimg"), RAD_I32, { NI }, RAD_BUF_PERSIST);

    /* ---- the image's latents through x_embedder, its pad rows, into `h` for the refiner */
    m.b_lat = decl_b(b, nm.f("dit.lat"), RAD_BF16, { NI, kC });
    m.b_xc  = decl_b(b, nm.f("dit.xc"), RAD_BF16, { NI, D });
    m.b_xp  = decl_b(b, nm.f("dit.xpad"), RAD_BF16, { 1, D });
    m.b_xe  = decl_b(b, nm.f("dit.xe"), RAD_BF16, { NX, D });
    m.op_randn   = dit_randn_lanes(b, NI, kC, m.max_img, m.b_state);
    m.op_lgather = dit_lane_gather(b, NI, kC, m.max_img, m.b_state, m.b_lat);
    m.op_xi = dit_dense_bias(b, nm, "dit.x_img", "transformer.all_x_embedder.2-1", D, kC, NI,
                             m.b_lat, m.b_xc, &m.w_xi, &m.b_xi, RAD_ACCESS_PER_TOKEN, gx);
    m.w_xpad = wcopy(b, nm.f("dit.x_pad"), nm.ckpt("transformer.x_pad_token"), RAD_BF16, { 1, D },
                     RAD_ACCESS_PER_TOKEN, gx);
    if (!m.w_xpad) return RAD_E_INVAL;
    m.op_xfill = dit_fill(b, 1, D, 0.0, m.b_xp);
    m.op_xpad = rw(b, RAD_OP(b, "table_add",
                             RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", D), RAD_INT("L", 1),
                                        RAD_STR("dtype", "bf16")),
                             RAD_WEIGHTS(m.w_xpad)),
                   { m.b_xp }, { m.b_xp });
    m.op_xsrc = rw(b, RAD_OP(b, "gather_rows2",
                             RAD_PARAMS(RAD_RANGE("M", 1, NX), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_xc, m.b_xp, m.b_xsrc }, { m.b_h });
    if (!m.op_randn || !m.op_lgather || !m.op_xi || !m.op_xfill || !m.op_xpad || !m.op_xsrc)
        return RAD_E_INVAL;
    for (int64_t i = 0; i < nr; ++i)
        RAD_ARCH_TRY(declare_block(b, m, m.noise[(size_t)i],
                                   nm.ckpt("transformer.noise_refiner.%d", (int)i),
                                   nm.f("dit.noise.%d", (int)i), gx + 1 + (int)i, NX));

    /* ---- the refined image rows beside the store's captions, entry by entry, into `h` */
    m.op_xcopy = cast_op(b, NX, D, "bf16", "bf16", m.b_h, m.b_xe);
    m.op_join = rw(b, RAD_OP(b, "gather_rows2",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_store, m.b_xe, m.b_jsrc }, { m.b_h });
    if (!m.op_xcopy || !m.op_join) return RAD_E_INVAL;
    for (size_t i = 0; i < m.blocks.size(); ++i)
        RAD_ARCH_TRY(declare_block(b, m, m.blocks[i], nm.ckpt("transformer.layers.%d", (int)i),
                                   nm.f("dit.blk.%d", (int)i), gx + 1 + (int)(nr + i), T));

    /* ---- the image rows out: LayerNorm times (1 + scale), the linear, negated, the step */
    m.b_hi = decl_b(b, nm.f("dit.h_img"), RAD_BF16, { NI, D });
    m.b_fz = decl_b(b, nm.f("dit.fz"), RAD_BF16, { NI, D });
    m.b_v  = decl_b(b, nm.f("dit.v"), RAD_BF16, { NI, kC });
    m.b_vn = decl_b(b, nm.f("dit.vn"), RAD_BF16, { NI, kC });
    m.op_gimg = rw(b, RAD_OP(b, "gather_rows",
                             RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", D),
                                        RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_h, m.b_jimg }, { m.b_hi });
    m.op_nout = rw(b, RAD_OP(b, "ln_mod",
                             RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", D),
                                        RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS),
                   { m.b_hi, m.b_fsc }, { m.b_fz });
    m.op_pout = dit_dense_bias(b, nm, "dit.proj_out", "transformer.all_final_layer.2-1.linear", kC,
                               D, NI, m.b_fz, m.b_v, &m.w_pout, &m.b_pout, RAD_ACCESS_PER_TOKEN,
                               gx);
    std::string neg, zero;
    for (int k = 0; k < kC; ++k) { neg += k ? " -1" : "-1"; zero += k ? " 0" : "0"; }
    m.op_neg = rw(b, RAD_OP(b, "chan_affine",
                            RAD_PARAMS(RAD_RANGE("M", 1, NI), RAD_INT("n", kC),
                                       RAD_STR("mul", neg.c_str()), RAD_STR("add", zero.c_str()),
                                       RAD_STR("mode", "fma"), RAD_INT("round", 0),
                                       RAD_STR("dtype", "bf16")),
                            RAD_NOWEIGHTS),
                  { m.b_v }, { m.b_vn });
    m.op_euler = dit_flow_euler(b, NI, kC, m.max_img, m.b_vn, m.b_state, m.b_prev);
    return m.op_gimg && m.op_nout && m.op_pout && m.op_neg && m.op_euler ? RAD_OK : RAD_E_INVAL;
}

/* FLUX.1's VAE decoder: the latent rescaled, its tokens unpacked to 16 channels, then the block
 * graph FLUX.2's VAE shares (rad_block_flux2_vae.h), run whole on every rank. */
static int declare_decoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Names& nm = m.nm;
    const int64_t NT = m.max_img;
    const double scale = rad_meta_getf(meta, "vae.scaling_factor", 0.3611);
    const double shift = rad_meta_getf(meta, "vae.shift_factor", 0.1159);
    m.b_dl = decl_b(b, nm.f("vdec.lat"), RAD_BF16, { NT, kC });
    m.b_decin = decl_b(b, nm.f("vdec.in"), RAD_BF16, { 4 * NT, kZc });
    m.b_cu4 = decl_b(b, nm.f("vdec.cu"), RAD_I32, { 2 });
    m.b_didx = decl_b(b, nm.f("vdec.rows"), RAD_I32, { 2 * NT }, RAD_BUF_PERSIST);
    char mul[32], add[32];
    std::snprintf(mul, sizeof mul, "%.9g", 1.0 / scale);
    std::snprintf(add, sizeof add, "%.9g", shift);
    std::string muls, adds;
    for (int k = 0; k < kC; ++k) {
        muls += (k ? " " : "") + std::string(mul);
        adds += (k ? " " : "") + std::string(add);
    }
    m.op_dl = rw(b, RAD_OP(b, "chan_affine",
                           RAD_PARAMS(RAD_RANGE("M", 1, NT), RAD_INT("n", kC),
                                      RAD_STR("mul", muls.c_str()), RAD_STR("add", adds.c_str()),
                                      RAD_STR("mode", "fma"), RAD_INT("round", 0),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 { m.b_state, m.b_prev }, { m.b_dl });
    m.op_unpack = rw(b, RAD_OP(b, "gather_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, 2 * NT), RAD_INT("n", kC / 2),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { m.b_dl, m.b_didx }, { m.b_decin });
    m.op_cu4 = dit_cu_repeat(b, 4, m.b_cu4);
    if (!m.op_dl || !m.op_unpack || !m.op_cu4) return RAD_E_INVAL;
    return flux2_vae_declare_dec(b, meta, nm, m.dec, &m.vdec, NT * 256, NT, kZc, 3, &m.b_decin,
                                 m.b_cu4, kGrpVaeDec);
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
    m.max_img = image_tokens(ctx->gen_max_pixels);
    if (ctx->max_seqs > 0) m.lanes = std::min<int64_t>(ctx->max_seqs, kMaxLanes);

    Geom& gd = m.gd;
    gd = m.gt;
    gd.n_embd     = rad_meta_geti(meta, "transformer.dim", 3840);
    gd.n_head_all = rad_meta_geti(meta, "transformer.n_heads", 30);
    gd.n_head_kv_all = gd.n_head_all;
    gd.head_dim   = gd.n_embd / gd.n_head_all;
    gd.n_ff_all   = gd.n_embd / 3 * 8;
    gd.eps        = (float)rad_meta_getf(meta, "transformer.norm_eps", 1e-5);
    gd.theta      = (float)rad_meta_getf(meta, "transformer.rope_theta", 256.0);
    gd.n_layer    = rad_meta_geti(meta, "transformer.n_layers", 30);
    const std::vector<double> ax = meta_list(meta, "transformer.axes_dims");
    if (ax.size() != 3 || ax[0] + ax[1] + ax[2] != (double)gd.head_dim) {
        fprintf(stderr, "radiance: zimage: transformer.axes_dims must be three rotary widths "
                        "that fill the %lld-wide head\n", (long long)gd.head_dim);
        return RAD_E_INVAL;
    }
    std::snprintf(m.sections, sizeof m.sections, "%d %d %d", (int)ax[0] / 2, (int)ax[1] / 2,
                  (int)ax[2] / 2);
    RAD_ARCH_TRY(divide_or_fail(gd.n_head_all, gd.world, "transformer.n_heads", &gd.n_head));
    gd.n_head_kv = gd.n_head;
    gd.kv_off = 0;
    RAD_ARCH_TRY(divide_or_fail(gd.n_ff_all, gd.world, "the DiT's feed-forward width", &gd.n_ff));
    /* The pad rows an image's tokens get are the plugin's, not the core's: the DiT's buffers
     * hold the core's rows and up to kSeqMulti - 1 more an entry. */
    m.img_rows = gd.max_tok;
    m.rows = std::max<int64_t>(gd.max_tok + (kSeqMulti - 1) * gd.max_seqs, kMaxText);
    gd.max_tok = m.rows;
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
    m.b_state = decl_b(b, nm.f("lat_state"), RAD_BF16, { lane_rows, kC }, RAD_BUF_PERSIST);
    m.b_prev  = decl_b(b, nm.f("lat_preview"), RAD_BF16, { lane_rows, kC }, RAD_BUF_PERSIST);
    m.b_store = decl_b(b, nm.f("cond_store"), RAD_BF16, { 2 * m.lanes * kMaxText, gd.n_embd },
                       RAD_BUF_PERSIST);
    const int64_t nr = rad_meta_geti(meta, "transformer.n_refiner_layers", 2);
    m.ctx.resize((size_t)nr);
    for (Block& B : m.ctx) B.mod = false;
    m.noise.resize((size_t)nr);
    m.blocks.resize((size_t)gd.n_layer);
    RAD_ARCH_TRY(declare_lora_names(b, gd.n_embd));
    RAD_ARCH_TRY(declare_shared(b, m, (int64_t)(m.noise.size() + m.blocks.size())));
    RAD_ARCH_TRY(declare_cond(b, meta, m));
    RAD_ARCH_TRY(declare_dit(b, m));
    RAD_ARCH_TRY(declare_decoder(b, meta, m));

    if (!ctx->shape_probe) {
        RadGeneratorDecl d{};
        d.name = "z-image";
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
        d.tmpl_text = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
        d.tmpl_edit = d.tmpl_text;
        d.drop_prefix = "";
        d.latent_channels = kC;
        d.latent_scale = 16;
        d.size_multiple = 16;
        d.pixel_channels = 3;
        d.slot_rows = 1;
        d.max_tokens = m.max_img;
        d.max_refs = 0;
        d.ref_area = 1;
        /* 1024 x 1024, or the largest square under --image-gen-max-pixels. */
        const int64_t side = std::min<int64_t>(64, (int64_t)std::sqrt((double)m.max_img));
        d.default_width = side * 16;
        d.default_height = side * 16;
        /* Turbo's card: 8 steps without guidance (pred = pos + g (pos - neg), so g 0 is off). */
        d.default_steps = 8;
        dit_fill_scheduler(d, meta, 3.0, 0, 0.5, 1.15, 256, 4096);
        d.cfg_original = 1;
        d.default_cfg = 0.0;
        d.default_negative = "";
        d.max_lanes = m.lanes;
        d.image_out = m.vdec.b_img;
        d.cond_rows = kMaxText;
        d.rope_hw_scale = 1.0;
        d.rope_text_l = 0;
        d.pad_multiple = kSeqMulti;
        d.pad_token = (int32_t)rad_meta_geti(meta, "bos_token_id", 151643);
        RAD_ARCH_TRY(rad_declare_generator(b, &d));
        RAD_ARCH_TRY(rad_gen_recommend(b, 8, 8, 0.0, 0.0));
    }
    rad_note(b, "rank %d/%d: Z-Image -- text encoder %zu of %lld layers, DiT %zu + %zu + %zu "
                "blocks (%lld heads a rank, ff %lld), %s linears",
             m.gt.rank, m.gt.world, m.te.size(), (long long)m.gt.n_layer, m.ctx.size(),
             m.noise.size(), m.blocks.size(), (long long)gd.n_head, (long long)gd.n_ff,
             gd.w_bf16 ? "bf16" : m.i8 ? "rotated int8" : "block-fp8");
    return RAD_OK;
}

/* ================================================================== step */
/* One block over `N` rows of `h`: `cu` bounds the entries, `pos` is [3, N], `s1`/`s2` the
 * entries' [0 | scale] rows and `g1`/`g2` their gates (unused by an unmodulated block). */
static void step_block(RadCtx* c, const Model& m, const Block& B, int64_t N,
                       const RadOperand& cu, const RadOperand& pos, const RadOperand& s1,
                       const RadOperand& s2, const RadOperand& g1, const RadOperand& g2,
                       const RadOperand& zero) {
    const Geom& g = m.gd;
    const int64_t D = g.n_embd, qd = g.q_dim();
    const bool qn = (!g.w_bf16 && !m.i8) || m.norm_i8;
    auto norm_in = [&](rad_op op, const RadOperand& s, rad_weight w) {
        if (qn)
            RAD_ISSUE_N(c, op, N, RAD_NONE, RAD_NONE, s, RAD_W(w), cu, brows(m.b_h, N),
                        brows(m.a_hm.cq(), N), brows(m.a_hm.cs(), N), RAD_NONE);
        else
            RAD_ISSUE_N(c, op, N, RAD_NONE, RAD_NONE, s, RAD_W(w), cu, brows(m.b_h, N),
                        brows(m.a_hm.x, N));
    };
    auto gate = [&](rad_op op, const RadOperand& gt) {
        if (B.mod)
            RAD_ISSUE_N(c, op, N, brows(m.b_on, N), gt, cu, brows(m.b_h, N));
        else
            RAD_ISSUE_N(c, op, N, brows(m.b_h, N), brows(m.b_on, N), brows(m.b_h, N));
    };
    norm_in(B.op_n1, s1, B.w_n1);
    B.q_n.step_n(c, N);
    B.qkv.step(c, m.a_hm, m.b_qkv, N);
    RAD_ISSUE_N(c, B.op_qkr, N, brows(m.b_qkv, N), pos, RAD_W(B.w_qn), RAD_W(B.w_kn));
    RAD_ISSUE_N(c, B.op_attn, N, bcol(m.b_qkv, 0, qd, N), bcol(m.b_qkv, qd, qd, N),
                bcol(m.b_qkv, 2 * qd, qd, N), cu, brows(m.a_attn.x, N));
    B.q_attn.step_n(c, N);
    B.o.step(c, m.a_attn, m.b_o, N);
    if (B.op_ar1) RAD_ISSUE_N(c, B.op_ar1, N * D, brows(m.b_o, N), RAD_NONE);
    RAD_ISSUE_N(c, B.op_on, N, RAD_NONE, RAD_NONE, zero, RAD_W(B.w_n2), cu, brows(m.b_o, N),
                brows(m.b_on, N));
    gate(B.op_g1, g1);
    norm_in(B.op_n2, s2, B.w_f1);
    B.q_n.step_n(c, N);
    B.ff_in.step(c, m.a_hm, m.b_gu, N);
    B.gq.step(c, m.b_gu, N);
    B.ff_out.step(c, m.a_ffn, m.b_f, N);
    if (B.op_ar2) RAD_ISSUE_N(c, B.op_ar2, N * D, brows(m.b_f, N), RAD_NONE);
    RAD_ISSUE_N(c, B.op_fn, N, RAD_NONE, RAD_NONE, zero, RAD_W(B.w_f2), cu, brows(m.b_f, N),
                brows(m.b_on, N));
    gate(B.op_g2, g2);
}

/* Copies a plan made on the host into its device buffer. The pass syncs its stream after the
 * copies, so the vectors may be reused by the next pass. */
template <typename T>
static bool upload(RadCtx* c, rad_buf buf, const std::vector<T>& v) {
    void* p = rad_buf_ptr(c, buf);
    return p && rad_memcpy_async(p, v.data(), (int64_t)(v.size() * sizeof(T)), rad_stream(c)) >= 0;
}

/* The caption: the language model, the embedder, the pad token over the core's pad rows, the
 * refiner, into every lane's store at this branch. */
static void step_cond(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gt;
    const int64_t T = batch->n_tok, D = m.gd.n_embd, np = G->n_pad;
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, 2);
    static thread_local std::vector<float> pos;
    plan_caption(T, &pos);
    if (!upload(c, m.b_cpos, pos)) {
        rad_step_fail(c, "zimage: uploading the caption's positions failed");
        return;
    }
    rad_stream_sync(rad_stream(c));
    m.te_buf.step_embed(c, batch->token_ids, T);
    const RadOperand tpos = praw(batch->positions, RAD_I32, T);
    for (const QwenTeLayer& L : m.te) L.step(c, g, m.te_buf, T, tpos, cu, nullptr);
    RAD_ISSUE_N(c, m.op_cn, T, brows(m.te_buf.b_tx, T), RAD_W(m.w_cn), brows(m.b_cn, T));
    RAD_ISSUE_N(c, m.op_cp, T, brows(m.b_cn, T), RAD_W(m.w_cp), RAD_W(m.b_cp), RAD_NONE,
                brows(m.b_h, T));
    if (np > 0) {
        const RadOperand pad = brow_slice(m.b_h, T - np, np, D);
        RAD_ISSUE_N(c, m.op_cfill, np, pad);
        RAD_ISSUE_N(c, m.op_cpad, np, pad, RAD_W(m.w_cpad), pad);
    }
    RAD_ISSUE_N(c, m.op_zero, 1, brows(m.b_zero, 1));
    const RadOperand zero = brows(m.b_zero, 1);
    const RadOperand p = praw2(rad_buf_ptr(c, m.b_cpos), RAD_F32, 3, T);
    for (const Block& B : m.ctx)
        step_block(c, m, B, T, cu, p, zero, zero, RAD_NONE, RAD_NONE, zero);
    const int64_t base = (int64_t)G->branch * kMaxText, store_rows = 2 * m.lanes * kMaxText;
    RAD_ISSUE_N(c, m.op_store, T, brows(m.b_h, T), praw(G->lane, RAD_I32, G->n_lane),
                brow_slice(m.b_store, base, store_rows - base, D));
}

static void step_denoise(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gd;
    const int64_t S = batch->n_seq, NI = G->n_img, D = g.n_embd;
    const int64_t nr = (int64_t)m.noise.size(), nmod = nr + (int64_t)m.blocks.size();
    const RadOperand icu = praw(G->img_cu, RAD_I32, S + 1);
    const RadOperand lanes = praw(G->lane, RAD_I32, S);
    const int64_t LR = m.lanes * m.max_img;

    static thread_local Plan plan;
    plan_denoise(S, G->entry_h, G->lane_dh, kMaxText, &plan);
    const int64_t NX = (int64_t)plan.xsrc.size(), N = (int64_t)plan.jsrc.size();
    if (!upload(c, m.b_xsrc, plan.xsrc) || !upload(c, m.b_xcu, plan.xcu) ||
        !upload(c, m.b_xpos, plan.xpos) || !upload(c, m.b_jsrc, plan.jsrc) ||
        !upload(c, m.b_jcu, plan.jcu) || !upload(c, m.b_jpos, plan.jpos) ||
        !upload(c, m.b_jimg, plan.jimg)) {
        rad_step_fail(c, "zimage: uploading the denoising plan failed");
        return;
    }
    rad_stream_sync(rad_stream(c));

    /* ---- the time, the output layer's scale, every block's modulation */
    RAD_ISSUE_N(c, m.op_t, S, praw2(G->sigma, RAD_F32, S, 1), brows(m.b_t, S));
    RAD_ISSUE_N(c, m.op_tp, S, brows(m.b_t, S), brows(m.b_tp, S));
    RAD_ISSUE_N(c, m.op_t1, S, brows(m.b_tp, S), RAD_W(m.w_t1), RAD_W(m.b_t1), RAD_NONE,
                brows(m.b_e1, S));
    RAD_ISSUE_N(c, m.op_ts, S, brows(m.b_e1, S), brows(m.b_e1s, S));
    RAD_ISSUE_N(c, m.op_t2, S, brows(m.b_e1s, S), RAD_W(m.w_t2), RAD_W(m.b_t2), RAD_NONE,
                brows(m.b_tc, S));
    RAD_ISSUE_N(c, m.op_tcs, S, brows(m.b_tc, S), brows(m.b_tcs, S));
    RAD_ISSUE_N(c, m.op_fs, S, brows(m.b_tcs, S), RAD_W(m.w_fs), RAD_W(m.b_fs), RAD_NONE,
                brows(m.b_fsc, S));
    auto issue_mod = [&](const Block& B, int64_t i) {
        RAD_ISSUE_N(c, B.op_mod, S, brows(m.b_tc, S), RAD_W(B.w_mod), RAD_W(B.b_mod), RAD_NONE,
                    brow_slice(m.b_mod, i * S, S, 4 * D));
    };
    for (int64_t i = 0; i < nr; ++i) issue_mod(m.noise[(size_t)i], i);
    for (size_t i = 0; i < m.blocks.size(); ++i) issue_mod(m.blocks[i], nr + (int64_t)i);
    RAD_ISSUE_N(c, m.op_sszero, nmod * S, brows(m.b_ss, nmod * S));
    RAD_ISSUE_N(c, m.op_zero, S, brows(m.b_zero, S));
    RAD_ISSUE_N(c, m.op_ss1, nmod * S, bcol(m.b_mod, 0, D, nmod * S),
                bcol(m.b_ss, D, D, nmod * S));
    RAD_ISSUE_N(c, m.op_ss2, nmod * S, bcol(m.b_mod, 2 * D, D, nmod * S),
                bcol(m.b_ss, 3 * D, D, nmod * S));
    const RadOperand zero = brows(m.b_zero, S);
    auto step_mod = [&](const Block& B, int64_t i, int64_t rows, const RadOperand& cu,
                        const RadOperand& pos) {
        step_block(c, m, B, rows, cu, pos, bcol_at(m.b_ss, i * S, 4 * D, 0, 2 * D, S),
                   bcol_at(m.b_ss, i * S, 4 * D, 2 * D, 2 * D, S),
                   bcol_at(m.b_mod, i * S, 4 * D, D, D, S),
                   bcol_at(m.b_mod, i * S, 4 * D, 3 * D, D, S), zero);
    };

    /* ---- the image's tokens and pad rows through the noise refiner */
    dit_issue_randn_gather(c, m.op_randn, m.op_lgather, NI, S, G, lanes, icu, m.b_state, LR,
                           m.b_lat);
    RAD_ISSUE_N(c, m.op_xi, NI, brows(m.b_lat, NI), RAD_W(m.w_xi), RAD_W(m.b_xi), RAD_NONE,
                brows(m.b_xc, NI));
    RAD_ISSUE_N(c, m.op_xfill, 1, brows(m.b_xp, 1));
    RAD_ISSUE_N(c, m.op_xpad, 1, brows(m.b_xp, 1), RAD_W(m.w_xpad), brows(m.b_xp, 1));
    RAD_ISSUE_N(c, m.op_xsrc, NX, brows(m.b_xc, NI), brows(m.b_xp, 1), brows(m.b_xsrc, NX),
                brows(m.b_h, NX));
    const RadOperand xcu = brows(m.b_xcu, S + 1);
    const RadOperand xpos = praw2(rad_buf_ptr(c, m.b_xpos), RAD_F32, 3, NX);
    for (int64_t i = 0; i < nr; ++i) step_mod(m.noise[(size_t)i], i, NX, xcu, xpos);

    /* ---- [image | image pad | caption] per entry through the blocks */
    RAD_ISSUE_N(c, m.op_xcopy, NX, brows(m.b_h, NX), brows(m.b_xe, NX));
    RAD_ISSUE_N(c, m.op_join, N, brows(m.b_store, 2 * m.lanes * kMaxText), brows(m.b_xe, NX),
                brows(m.b_jsrc, N), brows(m.b_h, N));
    const RadOperand jcu = brows(m.b_jcu, S + 1);
    const RadOperand jpos = praw2(rad_buf_ptr(c, m.b_jpos), RAD_F32, 3, N);
    for (size_t i = 0; i < m.blocks.size(); ++i)
        step_mod(m.blocks[i], nr + (int64_t)i, N, jcu, jpos);

    /* ---- the image rows out */
    RAD_ISSUE_N(c, m.op_gimg, NI, brows(m.b_h, N), brows(m.b_jimg, NI), brows(m.b_hi, NI));
    RAD_ISSUE_N(c, m.op_nout, NI, brows(m.b_hi, NI), brows(m.b_fsc, S), icu, brows(m.b_fz, NI));
    RAD_ISSUE_N(c, m.op_pout, NI, brows(m.b_fz, NI), RAD_W(m.w_pout), RAD_W(m.b_pout), RAD_NONE,
                brows(m.b_v, NI));
    RAD_ISSUE_N(c, m.op_neg, NI, brows(m.b_v, NI), brows(m.b_vn, NI));
    dit_issue_flow_euler(c, m.op_euler, NI, S, G, lanes, icu, m.b_vn, m.b_state, m.b_prev, LR);
}

static void step_decode(RadCtx* c, const RadBatch* batch, const Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t H = G->dec_height / 16, W = G->dec_width / 16, n = H * W;
    static thread_local std::vector<int32_t> idx;
    plan_unpack(H, W, &idx);
    if (!upload(c, m.b_didx, idx)) {
        rad_step_fail(c, "zimage: uploading the decoder's row order failed");
        return;
    }
    rad_stream_sync(rad_stream(c));
    const rad_buf src = G->dec_preview ? m.b_prev : m.b_state;
    RAD_ISSUE_N(c, m.op_dl, n, brow_slice(src, (int64_t)G->dec_lane * m.max_img, n, kC),
                brows(m.b_dl, n));
    RAD_ISSUE_N(c, m.op_unpack, 2 * n, RAD_P_T2(rad_buf_ptr(c, m.b_dl), RAD_BF16, 2 * n, kC / 2),
                brows(m.b_didx, 2 * n),
                RAD_P_T2(rad_buf_ptr(c, m.b_decin), RAD_BF16, 2 * n, kC / 2));
    RAD_ISSUE_N(c, m.op_cu4, 2, praw(batch->cu_seqlens + 1, RAD_I32, 1), brows(m.b_cu4, 2));
    m.dec.issue(c, 2 * H, 2 * W, brows(m.b_cu4, 2), nullptr);
    const int64_t npx = (int64_t)G->dec_height * G->dec_width;
    RAD_ISSUE_N(c, m.vdec.op_rgb, npx, RAD_P_T2(rad_buf_ptr(c, m.vdec.out.buf), RAD_BF16, npx, 3),
                RAD_P_T2(rad_buf_ptr(c, m.vdec.b_img), RAD_U8, npx, 3));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    dit_step_dispatch(c, batch, "zimage",
                      [&]() { step_cond(c, batch, m); },
                      [&]() { step_denoise(c, batch, m); },
                      [&]() { step_decode(c, batch, m); });
}

/* ================================================================== the probe */
/* The rows a pass carries: an image at the largest size (under --image-gen-max-pixels) and the
 * longest caption, both branches of guidance. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->gen_rows = 2 * (image_tokens(out->gen_max_pixels) + kMaxText);
    out->gen_patches = 0;
    return RAD_OK;
}

}  /* namespace zimage */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(zimage)
RAD_ARCH_PLUGIN_CLAIMS(zimage, "0.1.0",
                       "Z-Image: Qwen3-4B's second-to-last layer, a 6B single-stream diffusion "
                       "transformer over the caption and the image, and FLUX.1's VAE; bf16 or "
                       "rotated int8 linears",
                       { "zimage", "", 0, 0 })
#endif
