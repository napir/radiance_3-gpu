/* qwenimageeditplus -- Qwen-Image-Edit-2511 (Qwen2.5-VL-7B + 60-layer Dual-Stream MMDiT + Wan 2.1 VAE).
 *
 * Three networks in one plugin (`diffusers` `QwenImageEditPlusPipeline`):
 *   - Conditioning: Qwen2.5-VL-7B (`VisionTowerQwen25` at `vit_ref_area = 384*384`, 28L causal
 *     GQA-7 LM with M-RoPE `16 24 24`, QKV biases, `model.norm` -> drop prefix (`drop_prefix` /
 *     `drop_prefix_edit`) -> `transformer.txt_norm` -> `transformer.txt_in` -> `cond_store`).
 *   - VAE (Wan 2.1 16ch causal 3D): encodes `ref_area = 1024*1024` reference images into packed
 *     64ch latents -> `transformer.img_in` -> `cond_store`; decodes latents (row-banded across TP).
 *   - Denoiser (60L Dual-Stream MMDiT, `zero_cond_t`, `scale_rope`): image stream `[target_e, ref_e]`
 *     modulated via `colmap` at `t=sigma` / `t=0`, text stream at `t=sigma`, separate `qk_norm_rope`
 *     (`gptj_blocks`, `8 28 28`, `theta=10000`), interleaved `[txt_e, target_e, ref_e]` joint
 *     `attn_dense`, `gelu_tanh` MLPs, `norm_out.linear` + `proj_out` + `flow_euler` (`renorm=1`).
 */
#include <arch/rad_arch.h>
#include <arch/rad_dit_common.h>
#include <arch/rad_linear.h>
#include "rad_block_vit_qwen25.h"
#include <arch/rad_vae2d.h>
#include <arch/rad_calib_full.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace qwenimageeditplus {

using namespace rad::arch;

/* ================================================================== constants */
enum {
    kMaxImageTokens = 16800,
    kMaxRefs        = 10,
    kDefaultRefs    = 3,
    kRefArea        = 1024 * 1024,
    kVitRefArea     = 384 * 384,
    kVitPatchesMax  = 1024,
    kMaxLanes       = 16,
    kCondRowsBase   = 1024,
    kTemplateRows   = 96,
};

enum {
    kGrpVision = 0,
    kGrpTe     = 100,
    kGrpTxtIn  = 150,
    kGrpVaeEnc = 200,
    kGrpDit    = 250,
    kGrpVaeDec = 350,
};

static inline int64_t ref_tokens_max() { return (int64_t)kRefArea / 256 * 11 / 10 + 64; }

static inline int64_t image_tokens(int64_t pixels) {
    return pixels > 0
               ? std::max<int64_t>(4, std::min<int64_t>((int64_t)kMaxImageTokens, pixels / 1024 * 4))
               : (int64_t)kMaxImageTokens;
}

static inline int64_t reference_count(int64_t refs) {
    return refs > 0 ? std::min<int64_t>(refs, (int64_t)kMaxRefs) : (int64_t)kDefaultRefs;
}

static inline int64_t cond_text_rows(int64_t refs) {
    return kCondRowsBase + refs * (kVitPatchesMax / 4);
}

static const char* kDropPrefix =
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, quantity, text, spatial "
    "relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n";

static const char* kDropPrefixEdit =
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, texture, objects, "
    "background), then explain how the user's text instruction should alter or modify the image. "
    "Generate a new image that meets the user's requirements while maintaining consistency with "
    "the original input where appropriate.<|im_end|>\n"
    "<|im_start|>user\n";

/* ================================================================== helpers */
static rad_weight wcopy_s(RadBuilder* b, const char* dn, const char* src, uint32_t dtype,
                          std::initializer_list<int64_t> shape, int access, int shard, int group) {
    if (map_copy(b, dn, src) < 0) return 0;
    return decl_w(b, dn, dtype, shape, access, shard, grp_layer(group));
}

static rad_op add_bias_op(RadBuilder* b, int64_t rows, int64_t N, rad_weight bias, rad_buf in,
                          rad_buf out = 0) {
    return rw(b, RAD_OP(b, "table_add",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", N), RAD_INT("L", 1),
                                   RAD_STR("dtype", "bf16")),
                        RAD_WEIGHTS(bias)),
              { in }, { out ? out : in });
}

static rad_op unary_op(RadBuilder* b, const char* op, int64_t rows, int64_t n,
                       rad_buf in, rad_buf out) {
    return rw(b, RAD_OP(b, op,
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              { in }, { out });
}

static rad_op gather_op(RadBuilder* b, int64_t rows, int64_t n,
                        std::initializer_list<rad_buf> rds, rad_buf out, bool two = false) {
    return rw(b, RAD_OP(b, two ? "gather_rows2" : "gather_rows",
                        RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
                                   RAD_STR("dtype", "bf16")),
                        RAD_NOWEIGHTS),
              rds, { out });
}

static int add_calib_site(CalibFull& cf, RadBuilder* b, const Geom& gc, int64_t layer,
                          bool i8, int64_t g8, const std::string& site, const std::string& wt,
                          const ActQ& a, int64_t k_local, int64_t k_full, int* out_idx) {
    if (!i8) {
        *out_idx = (int)cf.sites.size();
        return cf.site(b, gc, layer, site, wt, a.x, k_local, k_full);
    }
    if (gc.world == 1) {
        *out_idx = (int)cf.sites.size();
        return cf.site_i8(b, gc, layer, site, wt, a.cq(), a.cs(), k_local, (uint32_t)g8);
    }
    return RAD_OK;
}

/* ================================================================== structures */
struct TeLayer {
    rad_weight w_n1 = 0, w_n2 = 0, b_qkv = 0;
    LinearQ    qkv{}, o{}, gate_up{}, down{};
    QuantAct   q_h{}, q_attn{};
    GateQuant  gq{};
    rad_op     op_n1 = 0, op_qkv_b = 0, op_rope = 0, op_attn = 0, op_ar1 = 0, op_add1 = 0;
    rad_op     op_n2 = 0, op_ar2 = 0, op_add2 = 0;
    int        cs_in = -1, cs_o = -1, cs_mlp = -1, cs_down = -1;
};

struct DitStream {
    LinearQ    mod{}, qkv{}, out{}, mlp_in{}, mlp_out{};
    ActQ       a_hm{}, a_attn{}, a_ffn{};
    rad_buf    t_qkv = 0, t_ff_in = 0;
    rad_weight b_mod = 0, b_qkv = 0, w_nq = 0, w_nk = 0, b_out = 0, b_ff_in = 0, b_ff_out = 0;
    QuantAct   q_n1{}, q_attn{}, q_n2{}, q_ff{};
    rad_op     op_mod_b = 0, op_n1 = 0, op_qkv_b = 0, op_qkr = 0, op_split = 0;
    rad_op     op_ar_o = 0, op_out_b = 0, op_n2 = 0, op_ff_in_b = 0, op_ff_act = 0;
    rad_op     op_ar_ff = 0, op_ff_out_b = 0;
    int        cs_in = -1, cs_out = -1, cs_mlp_in = -1, cs_mlp_out = -1;
};

struct DitLayer {
    DitStream s[2]; /* 0 = img, 1 = txt */
    rad_buf   b_joint_qkv = 0, b_joint_attn = 0;
    rad_op    op_join_qkv = 0, op_attn = 0;
};

struct CondMeta {
    int64_t txt_len = 0, ref_total = 0;
    std::vector<std::pair<int64_t, int64_t>> ref_hw;
};

struct Model {
    Names   nm{};
    Geom    gt{}, gd{};

    int64_t lanes = 1, max_image_tokens = kMaxImageTokens, max_refs = kDefaultRefs;
    int64_t ref_tokens_cap = 0, cond_rows = 0, te_rows = 0, store_rows = 0, C = 64;

    LinearQ te_qkv0{}, dit_qkv0{};
    bool    te_i8 = false, dit_i8 = false, dit_norm_i8 = false;
    int64_t te_g8 = RAD_SCALE_GROUP, dit_g8 = RAD_SCALE_GROUP;

    /* ---- Qwen2.5-VL-7B conditioner */
    VisionTowerQwen25    vision{};
    std::vector<TeLayer> te;
    rad_weight w_tok = 0, w_te_norm = 0, w_txtnorm = 0, w_txtin = 0, b_txtin = 0;
    rad_buf    b_tx = 0, b_tkv = 0, b_th2 = 0, b_tgu = 0;
    rad_buf    b_te_final = 0, b_txtn = 0, b_txt_proj = 0;
    ActQ       a_th{}, a_tattn{}, a_tffn{};
    rad_op     op_embed = 0, op_mm = 0, op_te_norm = 0, op_txtnorm = 0, op_txtin = 0, op_store_t = 0;
    std::string te_rope_sections;
    CalibFull  calib_te{};

    /* ---- Wan 2.1 VAE encoder */
    Vae         enc{};
    VImg        enc_out{};
    std::string enc_mean, enc_std;
    rad_weight  w_imgin = 0, b_imgin = 0;
    rad_buf     b_enc_cu = 0, b_enc_norm = 0, b_enc_pack = 0, b_enc_embed = 0;
    rad_op      op_enc_cu = 0, op_enc_norm = 0, op_enc_zero = 0, op_enc_pack = 0;
    rad_op      op_enc_project = 0, op_enc_store = 0;

    /* ---- per-lane state & conditioning store (PERSIST) */
    rad_buf          b_state = 0, b_prev = 0, b_store = 0;
    mutable CondMeta cond_meta[2 * kMaxLanes]{};

    /* ---- 60L Dual-Stream MMDiT */
    int64_t    t_ch = 256;
    rad_weight w_t1 = 0, b_t1 = 0, w_t2 = 0, b_t2 = 0;
    rad_weight w_nout_mod = 0, b_nout_mod = 0, w_pout = 0, b_pout = 0;
    rad_buf    b_tp = 0, b_te1 = 0, b_te1s = 0, b_temb = 0;
    ActQ       a_tembs{};
    QuantAct   q_tembs{};
    rad_buf    b_mod_raw = 0, b_mod[2][2] = {}, b_fmod = 0;
    rad_buf    b_lat = 0, b_himg = 0, b_href = 0;
    rad_buf    b_stream_h[2] = {}, b_stream_ao[2] = {};
    rad_buf    b_hi = 0, b_hi_ao = 0, b_fz = 0, b_v = 0;

    /* Host-staged DENOISE index/pos buffers (PERSIST) */
    rad_buf b_img_pack_idx = 0, b_txt_cu = 0, b_mod_cu = 0, b_img_colmap = 0;
    rad_buf b_pos[2] = {};
    rad_buf b_joint_from_streams = 0, b_from_joint[2] = {}, b_tgt_from_imgh = 0;

    rad_op op_tp = 0, op_t_one = 0, op_t_zero = 0, op_t1 = 0, op_ts1 = 0, op_t2 = 0, op_ts2 = 0;
    rad_op op_fmod = 0, op_randn = 0, op_lgather = 0, op_imgin = 0;
    rad_op op_gtxt = 0, op_gref = 0, op_pack_img = 0;
    rad_op op_gtgt_h = 0, op_gtgt_ao = 0, op_fgate = 0, op_nout = 0, op_pout = 0, op_euler = 0;
    std::vector<DitLayer> dit;
    std::string dit_sections;
    CalibFull  calib_dit{};
    rad_buf    b_calib_scratch = 0;
    int        cs_tembs = -1;

    /* ---- Wan 2.1 VAE decoder */
    Wan21Dec    dec{};
};

static Model g_model[MAX_SLOTS];

/* ================================================================== declare: Qwen2.5-VL-7B */
static int declare_te(RadBuilder* b, const RadModelMeta* meta, Model& m, const RadBuildCtx* ctx) {
    Geom& g = m.gt;
    Names& nm = m.nm;
    const int64_t T = m.te_rows, D = g.n_embd, q_dim = g.q_dim(), kv_dim = g.kv_dim();
    const int acc = RAD_ACCESS_PER_REQUEST;

    RAD_ARCH_TRY(map_copy(b, nm.f("te.token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    m.w_tok = decl_w(b, nm.f("te.token_embd.weight"), RAD_BF16, { g.n_vocab_all, D },
                     RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
    Geom gq = g;
    gq.max_tok = T;
    auto decl_probe = [&](const char* suffix, std::initializer_list<int64_t> shp) {
        const char* full = nm.f(suffix);
        return decl_b(b, full, RAD_BF16, shp,
                      probe_buf_wants(full) ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    };
    m.b_tx      = decl_probe("te.x", { T, D });
    m.a_th.x    = decl_probe("te.h", { T, D });
    RAD_ARCH_TRY(m.a_th.declare_pair(b, nm, gq, "te.h", D, T, m.te_i8, m.te_g8, "had_quant_act_i8g"));
    m.b_tkv     = decl_probe("te.qkv", { T, q_dim + 2 * kv_dim });
    m.a_tattn.x = decl_probe("te.attn", { T, q_dim });
    RAD_ARCH_TRY(m.a_tattn.declare_pair(b, nm, gq, "te.attn", q_dim, T, m.te_i8, m.te_g8, "had_quant_act_i8g"));
    m.b_th2     = decl_probe("te.h2", { T, D });
    m.b_tgu     = decl_probe("te.gate_up", { T, 2 * g.n_ff });
    m.a_tffn.x  = decl_probe("te.ffn", { T, g.n_ff });
    RAD_ARCH_TRY(m.a_tffn.declare_pair(b, nm, gq, "te.ffn", g.n_ff, T, m.te_i8, m.te_g8, "gated_had_quant_i8g"));

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", D),
                                         RAD_INT("n_vocab", g.n_vocab_all),
                                         RAD_STR("dtype", "bf16"), RAD_INT("vocab_offset", 0)),
                              RAD_WEIGHTS(m.w_tok)),
                    {}, { m.b_tx });
    if (m.vision.active) {
        m.op_mm = rw(b, RAD_OP(b, "scatter_rows",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS),
                     { m.vision.b_out, m.b_tx }, { m.b_tx });
        if (!m.op_mm) return RAD_E_INVAL;
    }

    std::vector<double> sec = meta_list(meta, "text_config.rope_scaling.mrope_section");
    if (sec.size() != 3) sec = meta_list(meta, "rope_scaling.mrope_section");
    if (sec.size() != 3) sec = meta_list(meta, "rope_parameters.mrope_section");
    char sec_buf[48];
    if (sec.size() == 3)
        std::snprintf(sec_buf, sizeof sec_buf, "%d %d %d", (int)sec[0], (int)sec[1], (int)sec[2]);
    else
        std::snprintf(sec_buf, sizeof sec_buf, "16 24 24");
    m.te_rope_sections = sec_buf;

    const bool do_calib_te = ctx->calib_dir && *ctx->calib_dir &&
                             (!ctx->calib_layer_hi || ctx->calib_layer_lo < g.n_layer);
    if (do_calib_te) {
        if (!rad_op_declared(b, "gram_accum")) {
            std::fprintf(stderr, "radiance: qwenimageeditplus: --calib-dir requires gram_accum\n");
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(m.calib_te.begin(b, nm, gq, ctx, g.n_layer, std::max(q_dim, g.n_ff) * g.world,
                                      std::max({ D, q_dim * g.world, g.n_ff * g.world }),
                                      "calib.te", m.b_calib_scratch));
    }

    m.te.resize((size_t)g.n_layer);
    const char* pre = "model.layers";
    for (int64_t l = 0; l < g.n_layer; ++l) {
        TeLayer& L = m.te[(size_t)l];
        const int li = (int)l, grp = kGrpTe + li;
        L.w_n1 = wcopy(b, nm.f("te.blk.%d.attn_norm.weight", li),
                       nm.ckpt("%s.%d.input_layernorm.weight", pre, li), RAD_BF16, { D }, acc, grp);
        L.w_n2 = wcopy(b, nm.f("te.blk.%d.ffn_norm.weight", li),
                       nm.ckpt("%s.%d.post_attention_layernorm.weight", pre, li), RAD_BF16, { D }, acc, grp);
        RAD_ARCH_TRY(map_concat(b, nm.f("te.blk.%d.attn_qkv.bias", li),
                                { nm.ckpt("%s.%d.self_attn.q_proj.bias", pre, li),
                                  nm.ckpt("%s.%d.self_attn.k_proj.bias", pre, li),
                                  nm.ckpt("%s.%d.self_attn.v_proj.bias", pre, li) }));
        L.b_qkv = decl_w(b, nm.f("te.blk.%d.attn_qkv.bias", li), RAD_BF16,
                         { q_dim + 2 * kv_dim }, acc, RAD_SHARD_ROW, grp_layer(grp), 0,
                         { q_dim, kv_dim, kv_dim });
        if (!L.w_n1 || !L.w_n2 || !L.b_qkv) return RAD_E_INVAL;

        L.op_n1 = dit_rmsnorm(b, T, D, g.eps, L.w_n1, m.b_tx, m.a_th.x);
        RAD_ARCH_TRY(L.q_h.declare(b, gq, m.a_th, D));
        L.qkv.access = acc;
        RAD_ARCH_TRY(L.qkv.declare(b, nm, g, nm.f("te.blk.%d.attn_qkv", li), q_dim + 2 * kv_dim, D,
                                   RAD_SHARD_ROW, grp_layer(grp),
                                   { nm.ckpt("%s.%d.self_attn.q_proj.weight", pre, li),
                                     nm.ckpt("%s.%d.self_attn.k_proj.weight", pre, li),
                                     nm.ckpt("%s.%d.self_attn.v_proj.weight", pre, li) },
                                   m.a_th, m.b_tkv, T, { q_dim, kv_dim, kv_dim }));
        L.op_qkv_b = add_bias_op(b, T, q_dim + 2 * kv_dim, L.b_qkv, m.b_tkv);
        L.op_rope = rw(b, RAD_OP(b, "rope",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                            RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                                            RAD_F64("theta", g.theta), RAD_F64("scale", 1.0),
                                            RAD_STR("mode", "mrope"), RAD_INT("rotary_dim", g.head_dim),
                                            RAD_STR("sections", m.te_rope_sections.c_str())),
                                 RAD_NOWEIGHTS),
                       { m.b_tkv }, { m.b_tkv });
        L.op_attn = dit_attn_dense(b, "attn_dense", T, g.head_dim, (int)(g.n_head / g.n_head_kv), 1,
                                   { m.b_tkv }, m.a_tattn.x);
        RAD_ARCH_TRY(L.q_attn.declare(b, gq, m.a_tattn, q_dim));
        L.o.access = acc;
        RAD_ARCH_TRY(L.o.declare(b, nm, g, nm.f("te.blk.%d.attn_output", li), D, q_dim,
                                 RAD_SHARD_COL, grp_layer(grp),
                                 { nm.ckpt("%s.%d.self_attn.o_proj.weight", pre, li) },
                                 m.a_tattn, m.b_th2, T));
        L.op_ar1  = decl_all_reduce_tp(b, g, m.b_th2, T);
        L.op_add1 = rw(b, RAD_OP(b, "add",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.b_tx, m.b_th2 }, { m.b_tx });

        L.op_n2 = dit_rmsnorm(b, T, D, g.eps, L.w_n2, m.b_tx, m.a_th.x);
        L.gate_up.access = acc;
        RAD_ARCH_TRY(L.gate_up.declare(b, nm, g, nm.f("te.blk.%d.ffn_gate_up", li), 2 * g.n_ff, D,
                                       RAD_SHARD_ROW, grp_layer(grp),
                                       { nm.ckpt("%s.%d.mlp.gate_proj.weight", pre, li),
                                         nm.ckpt("%s.%d.mlp.up_proj.weight", pre, li) },
                                       m.a_th, m.b_tgu, T, { g.n_ff, g.n_ff }));
        RAD_ARCH_TRY(L.gq.declare(b, gq, m.b_tgu, m.a_tffn, g.n_ff, "silu", T, true));
        L.down.access = acc;
        RAD_ARCH_TRY(L.down.declare(b, nm, g, nm.f("te.blk.%d.ffn_down", li), D, g.n_ff,
                                    RAD_SHARD_COL, grp_layer(grp),
                                    { nm.ckpt("%s.%d.mlp.down_proj.weight", pre, li) },
                                    m.a_tffn, m.b_th2, T));
        L.op_ar2  = decl_all_reduce_tp(b, g, m.b_th2, T);
        L.op_add2 = rw(b, RAD_OP(b, "add",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", D),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.b_tx, m.b_th2 }, { m.b_tx });
        if (!L.op_n1 || !L.op_qkv_b || !L.op_rope || !L.op_attn || !L.op_add1 ||
            !L.op_n2 || !L.op_add2)
            return RAD_E_INVAL;

        if (m.calib_te.records(l)) {
            const std::string stem = nm.f("te.blk.%d", li);
            RAD_ARCH_TRY(add_calib_site(m.calib_te, b, gq, l, m.te_i8, m.te_g8,
                                        stem + ".input", stem + ".attn_qkv.weight", m.a_th, D, D, &L.cs_in));
            RAD_ARCH_TRY(add_calib_site(m.calib_te, b, gq, l, m.te_i8, m.te_g8,
                                        stem + ".attn_output.input", stem + ".attn_output.weight",
                                        m.a_tattn, q_dim, q_dim * g.world, &L.cs_o));
            RAD_ARCH_TRY(add_calib_site(m.calib_te, b, gq, l, m.te_i8, m.te_g8,
                                        stem + ".post_attention.input", stem + ".ffn_gate_up.weight",
                                        m.a_th, D, D, &L.cs_mlp));
            RAD_ARCH_TRY(add_calib_site(m.calib_te, b, gq, l, m.te_i8, m.te_g8,
                                        stem + ".ffn_down.input", stem + ".ffn_down.weight",
                                        m.a_tffn, g.n_ff, g.n_ff * g.world, &L.cs_down));
        }
    }

    /* Post-LM final norm -> transformer.txt_norm -> transformer.txt_in -> cond_store */
    const int64_t Dd = m.gd.n_embd, Pmax = m.cond_rows;
    m.b_te_final = decl_probe("te.final", { T, D });
    m.w_te_norm  = wcopy(b, nm.f("te.output_norm.weight"), nm.ckpt("model.norm.weight"),
                         RAD_BF16, { D }, acc, kGrpTxtIn);
    m.op_te_norm = dit_rmsnorm(b, T, D, g.eps, m.w_te_norm, m.b_tx, m.b_te_final);

    m.b_txtn     = decl_probe("txt.norm_out", { Pmax, D });
    m.b_txt_proj = decl_probe("txt.proj_out", { Pmax, Dd });
    m.w_txtnorm  = wcopy(b, nm.f("txt.norm.weight"), nm.ckpt("transformer.txt_norm.weight"),
                         RAD_BF16, { D }, acc, kGrpTxtIn);
    m.op_txtnorm = dit_rmsnorm(b, Pmax, D, 1e-6, m.w_txtnorm, m.b_te_final, m.b_txtn);
    m.op_txtin   = dit_dense_bias(b, nm, "txt.in", "transformer.txt_in", Dd, D, Pmax,
                                  m.b_txtn, m.b_txt_proj, &m.w_txtin, &m.b_txtin, acc, kGrpTxtIn);
    m.op_store_t = dit_lane_store(b, Pmax, Dd, 2 * m.store_rows, "bf16", m.b_txt_proj, m.b_store);
    return m.w_tok && m.op_embed && m.w_te_norm && m.op_te_norm && m.w_txtnorm &&
           m.op_txtnorm && m.op_txtin && m.op_store_t ? RAD_OK : RAD_E_INVAL;
}

/* ================================================================== declare: Wan 2.1 VAE encoder */
static int declare_reference_encoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    Vae& v = m.enc;
    Names& nm = m.nm;
    v.nm = &nm; v.b = b; v.scope = "venc"; v.down = true;
    v.first_group = kGrpVaeEnc;
    const int64_t enc_tok_cap = std::max(m.max_image_tokens, m.ref_tokens_cap);
    v.base_px = enc_tok_cap * 256;
    v.form = VAE_CONV_CAUSAL;

    RAD_ARCH_TRY(declare_wan21_encoder(v, meta, m.C, "qwenimageeditplus",
                                       &m.b_enc_cu, &m.op_enc_cu, &m.enc_out,
                                       /*default_mult=*/true));

    const int64_t D = m.gd.n_embd, C = m.C, Z = C / 4;
    const auto mean = meta_list(meta, "vae.latents_mean");
    const auto sd   = meta_list(meta, "vae.latents_std");
    if ((int64_t)mean.size() != Z || (int64_t)sd.size() != Z) return RAD_E_SHAPE;
    for (int64_t i = 0; i < Z; ++i) {
        if (!std::isfinite(mean[i]) || !(sd[i] > 0) || !std::isfinite(sd[i])) return RAD_E_INVAL;
        m.enc_mean += (i ? " " : "") + std::to_string(mean[i]);
        m.enc_std  += (i ? " " : "") + std::to_string(sd[i]);
    }
    const char* venc_mode_name = nm.f("venc.mode");
    m.b_enc_norm  = decl_b(b, venc_mode_name, RAD_BF16, { 4 * enc_tok_cap, Z },
                           probe_buf_wants(venc_mode_name) ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    m.b_enc_pack  = decl_b(b, nm.f("venc.pack"), RAD_BF16, { enc_tok_cap, C });
    m.b_enc_embed = decl_b(b, nm.f("venc.embed"), RAD_BF16, { enc_tok_cap, D });
    m.op_enc_norm = rw(b, RAD_OP(b, "chan_affine",
                                 RAD_PARAMS(RAD_RANGE("M", 1, 4 * enc_tok_cap), RAD_INT("n", Z),
                                            RAD_STR("mul", m.enc_std.c_str()),
                                            RAD_STR("add", m.enc_mean.c_str()),
                                            RAD_STR("mode", "inv"), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.enc_out.buf }, { m.b_enc_norm });
    m.op_enc_zero    = dit_fill(b, enc_tok_cap, C, 0.0, m.b_enc_pack);
    m.op_enc_pack    = dit_s2d_pack(b, enc_tok_cap, Z, C, m.b_enc_norm, m.b_enc_pack);
    m.op_enc_project = gemm_bias_op(b, enc_tok_cap, D, C, m.w_imgin, m.b_imgin,
                                    m.b_enc_pack, m.b_enc_embed);
    m.op_enc_store   = dit_lane_store(b, enc_tok_cap, D, 2 * m.store_rows, "bf16",
                                      m.b_enc_embed, m.b_store);
    return m.op_enc_norm && m.op_enc_zero && m.op_enc_pack && m.op_enc_project && m.op_enc_store
               ? RAD_OK : RAD_E_INVAL;
}

/* ================================================================== declare: 60L Dual-Stream MMDiT */
static int declare_dit(RadBuilder* b, const RadModelMeta* meta, Model& m, const RadBuildCtx* ctx) {
    Geom& g = m.gd;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, S = g.max_seqs, MS = 2 * S;
    const int64_t T_txt = std::min<int64_t>(T, S * m.cond_rows);
    const int64_t T_tgt = std::min<int64_t>(T, S * m.max_image_tokens);
    const int64_t T_ref = std::min<int64_t>(T, std::max<int64_t>(1, S * m.max_refs * m.ref_tokens_cap));
    const int64_t T_img = std::min<int64_t>(T, T_tgt + S * m.max_refs * m.ref_tokens_cap);
    const int64_t T_s[2] = { T_img, T_txt }, M_s[2] = { MS, S };
    Geom g_s[2] = { g, g };
    g_s[0].max_tok = T_img;
    g_s[1].max_tok = T_txt;
    const int64_t D = g.n_embd, hd = g.head_dim, qd = g.q_dim(), C = m.C, L = g.n_layer;
    const double eps = g.eps;
    const int gx = kGrpDit, acc_tok = RAD_ACCESS_PER_TOKEN;

    /* ---- timestep embeddings over 2*S rows ([0..S) = sigma, [S..2S) = 0) */
    Geom gq_ms = g;
    gq_ms.max_tok = MS;
    m.t_ch = rad_meta_geti(meta, "transformer.timestep_channels", 256);
    m.b_tp      = decl_b(b, nm.f("dit.tp"), RAD_BF16, { MS, m.t_ch });
    m.b_te1     = decl_b(b, nm.f("dit.te1"), RAD_BF16, { MS, D });
    m.b_te1s    = decl_b(b, nm.f("dit.te1s"), RAD_BF16, { MS, D });
    m.b_temb    = decl_b(b, nm.f("dit.temb"), RAD_BF16, { MS, D });
    m.a_tembs.x = decl_b(b, nm.f("dit.tembs"), RAD_BF16, { MS, D });
    RAD_ARCH_TRY(m.a_tembs.declare_pair(b, nm, gq_ms, "dit.tembs", D, MS, m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
    RAD_ARCH_TRY(m.q_tembs.declare(b, gq_ms, m.a_tembs, D));

    m.b_mod_raw   = decl_b(b, nm.f("dit.mod_raw"), RAD_BF16, { MS, 6 * D });
    m.b_mod[0][0] = decl_b(b, nm.f("dit.img_mod0"), RAD_BF16, { MS, 6 * D });
    m.b_mod[0][1] = decl_b(b, nm.f("dit.img_mod1"), RAD_BF16, { MS, 6 * D });
    m.b_mod[1][0] = decl_b(b, nm.f("dit.txt_mod0"), RAD_BF16, { S, 6 * D });
    m.b_mod[1][1] = decl_b(b, nm.f("dit.txt_mod1"), RAD_BF16, { S, 6 * D });
    m.b_fmod      = decl_b(b, nm.f("dit.fmod"), RAD_BF16, { S, 2 * D });

    m.op_tp = rw(b, RAD_OP(b, "timestep_embed",
                           RAD_PARAMS(RAD_RANGE("M", 1, S), RAD_INT("n", m.t_ch),
                                      RAD_F64("scale", 1000.0), RAD_F64("max_period", 10000.0),
                                      RAD_INT("round", 1), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                 {}, { m.b_tp });
    m.op_t_one  = dit_fill(b, S, m.t_ch / 2, 1.0, m.b_tp);
    m.op_t_zero = dit_fill(b, S, m.t_ch / 2, 0.0, m.b_tp);
    m.op_t1  = dit_dense_bias(b, nm, "dit.t1", "transformer.time_text_embed.timestep_embedder.linear_1",
                              D, m.t_ch, MS, m.b_tp, m.b_te1, &m.w_t1, &m.b_t1, acc_tok, gx);
    m.op_ts1 = unary_op(b, "silu", MS, D, m.b_te1, m.b_te1s);
    m.op_t2  = dit_dense_bias(b, nm, "dit.t2", "transformer.time_text_embed.timestep_embedder.linear_2",
                              D, D, MS, m.b_te1s, m.b_temb, &m.w_t2, &m.b_t2, acc_tok, gx);
    m.op_ts2 = unary_op(b, "silu", MS, D, m.b_temb, m.a_tembs.x);

    {
        const char* sw = nm.ckpt("transformer.norm_out.linear.weight");
        const char* sb = nm.ckpt("transformer.norm_out.linear.bias");
        RAD_ARCH_TRY(map_rows(b, nm.f("dit.norm_out.weight"), { { sw, (int)D, D }, { sw, 0, D } }));
        RAD_ARCH_TRY(map_rows(b, nm.f("dit.norm_out.bias"), { { sb, (int)D, D }, { sb, 0, D } }));
        m.w_nout_mod = decl_w(b, nm.f("dit.norm_out.weight"), RAD_BF16, { 2 * D, D },
                              acc_tok, RAD_SHARD_NONE, grp_layer(gx));
        m.b_nout_mod = decl_w(b, nm.f("dit.norm_out.bias"), RAD_BF16, { 2 * D },
                              acc_tok, RAD_SHARD_NONE, grp_layer(gx));
        m.op_fmod = gemm_bias_op(b, S, 2 * D, D, m.w_nout_mod, m.b_nout_mod, m.a_tembs.x, m.b_fmod);
    }
    if (!m.op_tp || !m.op_t_one || !m.op_t_zero || !m.op_t1 || !m.op_ts1 ||
        !m.op_t2 || !m.op_ts2 || !m.op_fmod)
        return RAD_E_INVAL;

    /* ---- input streams & host-staged routing/positions */
    m.b_lat          = decl_b(b, nm.f("dit.lat"), RAD_BF16, { T_tgt, C });
    m.b_himg         = decl_b(b, nm.f("dit.himg"), RAD_BF16, { T_tgt, D });
    m.b_href         = decl_b(b, nm.f("dit.href"), RAD_BF16, { T_ref, D });
    m.b_stream_h[0]  = decl_b(b, nm.f("dit.img_h"), RAD_BF16, { T_img, D });
    m.b_stream_h[1]  = decl_b(b, nm.f("dit.txt"), RAD_BF16, { T_txt, D });
    m.b_stream_ao[0] = decl_b(b, nm.f("dit.img_ao"), RAD_BF16, { T_img, D });
    m.b_stream_ao[1] = decl_b(b, nm.f("dit.txt_ao"), RAD_BF16, { T_txt, D });

    m.b_img_pack_idx       = decl_b(b, nm.f("dit.img_pack_idx"), RAD_I32, { T_img }, RAD_BUF_PERSIST);
    m.b_txt_cu             = decl_b(b, nm.f("dit.txt_cu"), RAD_I32, { S + 1 }, RAD_BUF_PERSIST);
    m.b_mod_cu             = decl_b(b, nm.f("dit.mod_cu"), RAD_I32, { MS + 1 }, RAD_BUF_PERSIST);
    m.b_img_colmap         = decl_b(b, nm.f("dit.img_colmap"), RAD_I32, { MS }, RAD_BUF_PERSIST);
    m.b_pos[0]             = decl_b(b, nm.f("dit.img_pos"), RAD_I32, { 3, T_img }, RAD_BUF_PERSIST);
    m.b_pos[1]             = decl_b(b, nm.f("dit.txt_pos"), RAD_I32, { 3, T_txt }, RAD_BUF_PERSIST);
    m.b_joint_from_streams = decl_b(b, nm.f("dit.joint_from_streams"), RAD_I32, { T }, RAD_BUF_PERSIST);
    m.b_from_joint[0]      = decl_b(b, nm.f("dit.img_from_joint"), RAD_I32, { T_img }, RAD_BUF_PERSIST);
    m.b_from_joint[1]      = decl_b(b, nm.f("dit.txt_from_joint"), RAD_I32, { T_txt }, RAD_BUF_PERSIST);
    m.b_tgt_from_imgh      = decl_b(b, nm.f("dit.tgt_from_imgh"), RAD_I32, { T_tgt }, RAD_BUF_PERSIST);

    m.op_randn    = dit_randn_lanes(b, T_tgt, C, m.max_image_tokens, m.b_state);
    m.op_lgather  = dit_lane_gather(b, T_tgt, C, m.max_image_tokens, m.b_state, m.b_lat);
    m.op_imgin    = dit_dense_bias(b, nm, "dit.img_in", "transformer.img_in", D, C, T_tgt,
                                   m.b_lat, m.b_himg, &m.w_imgin, &m.b_imgin, acc_tok, gx);
    m.op_gtxt     = gather_op(b, T_txt, D, { m.b_store }, m.b_stream_h[1]);
    m.op_gref     = gather_op(b, T_ref, D, { m.b_store }, m.b_href);
    m.op_pack_img = gather_op(b, T_img, D, { m.b_himg, m.b_href, m.b_img_pack_idx },
                              m.b_stream_h[0], true);
    if (!m.b_lat || !m.b_himg || !m.b_href || !m.b_stream_h[0] || !m.b_stream_h[1] ||
        !m.b_stream_ao[0] || !m.b_stream_ao[1] || !m.b_img_pack_idx || !m.b_txt_cu ||
        !m.b_mod_cu || !m.b_img_colmap || !m.b_pos[0] || !m.b_pos[1] || !m.b_joint_from_streams ||
        !m.b_from_joint[0] || !m.b_from_joint[1] || !m.b_tgt_from_imgh ||
        !m.op_randn || !m.op_lgather || !m.op_imgin || !m.op_gtxt || !m.op_gref || !m.op_pack_img)
        return RAD_E_INVAL;

    const std::vector<double> ax = meta_list(meta, "transformer.axes_dims_rope");
    char sec_buf[48];
    if (ax.size() == 3 && (int64_t)(ax[0] + ax[1] + ax[2]) == hd)
        std::snprintf(sec_buf, sizeof sec_buf, "%d %d %d",
                      (int)ax[0] / 2, (int)ax[1] / 2, (int)ax[2] / 2);
    else
        std::snprintf(sec_buf, sizeof sec_buf, "8 28 28");
    m.dit_sections = sec_buf;

    m.dit_norm_i8 = m.dit_i8 && rad_op_declared(b, "had_quant_act_i8g") != 0 &&
                    rad_op_declared(b, "rms_mod_had_quant_i8g") != 0;

    Geom gc = g;
    gc.max_tok = std::max(T, MS);
    const bool do_calib_dit = ctx->calib_dir && *ctx->calib_dir &&
                              (!ctx->calib_layer_hi || ctx->calib_layer_lo < L);
    if (do_calib_dit) {
        if (!rad_op_declared(b, "gram_accum")) {
            std::fprintf(stderr, "radiance: qwenimageeditplus: --calib-dir requires gram_accum\n");
            return RAD_E_UNSUPPORTED;
        }
        RAD_ARCH_TRY(m.calib_dit.begin(b, nm, gc, ctx, L, std::max(qd, g.n_ff) * g.world,
                                       std::max({ D, qd * g.world, g.n_ff * g.world }),
                                       "calib.dit", m.b_calib_scratch));
        std::string mod_linears;
        for (int64_t li = 0; li < L; ++li) {
            if (li) mod_linears += ',';
            mod_linears += nm.f("dit.blk.%d.img_mod.weight,dit.blk.%d.txt_mod.weight", (int)li, (int)li);
        }
        RAD_ARCH_TRY(add_calib_site(m.calib_dit, b, gc, -1, m.dit_i8, m.dit_g8,
                                    "dit.temb_silu.input", mod_linears, m.a_tembs, D, D, &m.cs_tembs));
    }

    auto make_rms_mod = [&](int64_t row_cap, bool gt, rad_buf y, rad_buf gbuf, rad_buf mod_tab,
                            rad_buf cu_buf, rad_buf xbuf, ActQ& out_a, rad_buf colmap) -> rad_op {
        rad_op op = m.dit_norm_i8
            ? RAD_OP(b, "rms_mod_had_quant_i8g",
                     RAD_PARAMS(RAD_RANGE("M", 1, row_cap), RAD_INT("n", D), RAD_F64("eps", eps),
                                RAD_INT("group", m.dit_g8), RAD_INT("gated", gt ? 1 : 0),
                                RAD_STR("dtype", "bf16"), RAD_STR("norm", "layer")),
                     RAD_NOWEIGHTS)
            : RAD_OP(b, "rms_mod",
                     RAD_PARAMS(RAD_RANGE("M", 1, row_cap), RAD_INT("n", D), RAD_F64("eps", eps),
                                RAD_INT("gated", gt ? 1 : 0), RAD_STR("dtype", "bf16"),
                                RAD_STR("norm", "layer")),
                     RAD_NOWEIGHTS);
        if (!op) return 0;
        std::vector<rad_buf> rds;
        if (gt) { rds.push_back(y); rds.push_back(gbuf); }
        rds.push_back(mod_tab); rds.push_back(cu_buf); rds.push_back(xbuf);
        if (colmap) rds.push_back(colmap);
        rad_op_reads(b, op, rds.data(), (int)rds.size());
        if (m.dit_norm_i8) {
            rad_buf wq[3] = { out_a.cq(), out_a.cs(), xbuf };
            rad_op_writes(b, op, wq, 3);
        } else {
            rad_buf wb[2] = { out_a.x, xbuf };
            rad_op_writes(b, op, wb, 2);
        }
        return op;
    };

    struct StreamNames {
        const char *tag, *q_w, *k_w, *v_w, *q_b, *k_b, *v_b;
        const char *nq_dn, *nk_dn, *nq_ck, *nk_ck;
        const char *out_dn, *out_ck;
    };
    static const StreamNames kSN[2] = {
        { "img", "attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight",
          "attn.to_q.bias", "attn.to_k.bias", "attn.to_v.bias",
          "norm_q.weight", "norm_k.weight", "attn.norm_q.weight", "attn.norm_k.weight",
          "to_out", "attn.to_out.0" },
        { "txt", "attn.add_q_proj.weight", "attn.add_k_proj.weight", "attn.add_v_proj.weight",
          "attn.add_q_proj.bias", "attn.add_k_proj.bias", "attn.add_v_proj.bias",
          "norm_added_q.weight", "norm_added_k.weight", "attn.norm_added_q.weight", "attn.norm_added_k.weight",
          "to_add_out", "attn.to_add_out" },
    };

    m.dit.resize((size_t)L);
    for (int64_t l = 0; l < L; ++l) {
        DitLayer& B = m.dit[(size_t)l];
        const int li = (int)l, grp = kGrpDit + 1 + li;
        const char* pre = nm.ckpt("transformer.transformer_blocks.%d", li);
        const char* dn  = nm.f("dit.blk.%d", li);
        const bool gated_n1 = l > 0;

        B.b_joint_qkv  = decl_b(b, nm.f("%s.joint_qkv", dn), RAD_BF16, { T, 3 * qd });
        B.b_joint_attn = decl_b(b, nm.f("%s.joint_attn", dn), RAD_BF16, { T, qd });
        if (!B.b_joint_qkv || !B.b_joint_attn) return RAD_E_INVAL;

        for (int si = 0; si < 2; ++si) {
            DitStream& st = B.s[si];
            const StreamNames& sn = kSN[si];
            const int64_t Ts = T_s[si], Ms = M_s[si];
            const Geom& gs = g_s[si];
            const rad_buf mod_cur = m.b_mod[si][l & 1], mod_prev = m.b_mod[si][(l - 1) & 1];
            const rad_buf cu_buf = si == 0 ? m.b_mod_cu : m.b_txt_cu;
            const rad_buf colmap = si == 0 ? m.b_img_colmap : 0;

            /* mod */
            st.mod.access = acc_tok;
            RAD_ARCH_TRY(st.mod.declare(b, nm, g, nm.f("%s.%s_mod", dn, sn.tag), 6 * D, D,
                                        RAD_SHARD_NONE, grp_layer(grp),
                                        { nm.ckpt("%s.%s_mod.1.weight", pre, sn.tag) },
                                        m.a_tembs, m.b_mod_raw, Ms));
            st.b_mod    = wcopy(b, nm.f("%s.%s_mod.bias", dn, sn.tag),
                                nm.ckpt("%s.%s_mod.1.bias", pre, sn.tag), RAD_BF16, { 6 * D }, acc_tok, grp);
            st.op_mod_b = add_bias_op(b, Ms, 6 * D, st.b_mod, m.b_mod_raw, mod_cur);

            /* stream buffers */
            if (!m.dit_norm_i8) {
                st.a_hm.x = decl_b(b, nm.f("%s.%s_hm", dn, sn.tag), RAD_BF16, { Ts, D });
                if (!st.a_hm.x) return RAD_E_INVAL;
            }
            RAD_ARCH_TRY(st.a_hm.declare_pair(b, nm, gs, nm.f("%s.%s_hm", dn, sn.tag), D, Ts,
                                              m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
            st.t_qkv    = decl_b(b, nm.f("%s.%s_qkv", dn, sn.tag), RAD_BF16, { Ts, 3 * qd });
            st.a_attn.x = decl_b(b, nm.f("%s.%s_attn", dn, sn.tag), RAD_BF16, { Ts, qd });
            RAD_ARCH_TRY(st.a_attn.declare_pair(b, nm, gs, nm.f("%s.%s_attn", dn, sn.tag), qd, Ts,
                                                m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
            st.t_ff_in  = decl_b(b, nm.f("%s.%s_ff_in", dn, sn.tag), RAD_BF16, { Ts, g.n_ff });
            st.a_ffn.x  = decl_b(b, nm.f("%s.%s_ffn", dn, sn.tag), RAD_BF16, { Ts, g.n_ff });
            RAD_ARCH_TRY(st.a_ffn.declare_pair(b, nm, gs, nm.f("%s.%s_ffn", dn, sn.tag), g.n_ff, Ts,
                                               m.dit_i8, m.dit_g8, "had_quant_act_i8g"));
            if (!st.t_qkv || !st.a_attn.x || !st.t_ff_in || !st.a_ffn.x) return RAD_E_INVAL;

            /* norm1 + qkv + qk_norm_rope + split + out */
            st.op_n1 = make_rms_mod(Ts, gated_n1, m.b_stream_ao[si], mod_prev, mod_cur,
                                    cu_buf, m.b_stream_h[si], st.a_hm, colmap);
            if (!m.dit_norm_i8) RAD_ARCH_TRY(st.q_n1.declare(b, gs, st.a_hm, D));

            st.qkv.access = acc_tok;
            RAD_ARCH_TRY(st.qkv.declare(b, nm, gs, nm.f("%s.%s_qkv", dn, sn.tag), 3 * qd, D,
                                        RAD_SHARD_ROW, grp_layer(grp),
                                        { nm.ckpt("%s.%s", pre, sn.q_w),
                                          nm.ckpt("%s.%s", pre, sn.k_w),
                                          nm.ckpt("%s.%s", pre, sn.v_w) },
                                        st.a_hm, st.t_qkv, Ts, { qd, qd, qd }));
            RAD_ARCH_TRY(map_concat(b, nm.f("%s.%s_qkv.bias", dn, sn.tag),
                                    { nm.ckpt("%s.%s", pre, sn.q_b),
                                      nm.ckpt("%s.%s", pre, sn.k_b),
                                      nm.ckpt("%s.%s", pre, sn.v_b) }));
            st.b_qkv    = decl_w(b, nm.f("%s.%s_qkv.bias", dn, sn.tag), RAD_BF16, { 3 * qd }, acc_tok,
                                 RAD_SHARD_ROW, grp_layer(grp), 0, { qd, qd, qd });
            st.op_qkv_b = add_bias_op(b, Ts, 3 * qd, st.b_qkv, st.t_qkv);
            st.w_nq     = wcopy(b, nm.f("%s.%s", dn, sn.nq_dn), nm.ckpt("%s.%s", pre, sn.nq_ck),
                                RAD_BF16, { hd }, acc_tok, grp);
            st.w_nk     = wcopy(b, nm.f("%s.%s", dn, sn.nk_dn), nm.ckpt("%s.%s", pre, sn.nk_ck),
                                RAD_BF16, { hd }, acc_tok, grp);
            st.op_qkr   = rw(b, RAD_OP(b, "qk_norm_rope",
                                       RAD_PARAMS(RAD_RANGE("M", 1, Ts), RAD_INT("head_dim", hd),
                                                  RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head),
                                                  RAD_F64("theta", g.theta), RAD_F64("eps", eps),
                                                  RAD_F64("wadd", 0.0), RAD_STR("mode", "gptj_blocks"),
                                                  RAD_INT("rotary_dim", hd),
                                                  RAD_STR("sections", m.dit_sections.c_str())),
                                       RAD_WEIGHTS(st.w_nq, st.w_nk)),
                             { st.t_qkv, m.b_pos[si] }, { st.t_qkv });
            if (!st.b_mod || !st.op_mod_b || !st.op_n1 || !st.b_qkv || !st.op_qkv_b ||
                !st.w_nq || !st.w_nk || !st.op_qkr)
                return RAD_E_INVAL;
        }

        B.op_join_qkv = gather_op(b, T, 3 * qd, { B.s[0].t_qkv, B.s[1].t_qkv, m.b_joint_from_streams },
                                  B.b_joint_qkv, true);
        B.op_attn     = dit_attn_dense(b, "attn_dense", T, hd, 1, 0, { B.b_joint_qkv }, B.b_joint_attn);
        if (!B.op_join_qkv || !B.op_attn) return RAD_E_INVAL;

        for (int si = 0; si < 2; ++si) {
            DitStream& st = B.s[si];
            const StreamNames& sn = kSN[si];
            const int64_t Ts = T_s[si];
            const Geom& gs = g_s[si];
            const rad_buf mod_cur = m.b_mod[si][l & 1];
            const rad_buf cu_buf = si == 0 ? m.b_mod_cu : m.b_txt_cu;
            const rad_buf colmap = si == 0 ? m.b_img_colmap : 0;

            st.op_split = gather_op(b, Ts, qd, { B.b_joint_attn, m.b_from_joint[si] }, st.a_attn.x);
            RAD_ARCH_TRY(st.q_attn.declare(b, gs, st.a_attn, qd));

            st.out.access = acc_tok;
            RAD_ARCH_TRY(st.out.declare(b, nm, gs, nm.f("%s.%s", dn, sn.out_dn), D, qd, RAD_SHARD_COL,
                                        grp_layer(grp), { nm.ckpt("%s.%s.weight", pre, sn.out_ck) },
                                        st.a_attn, m.b_stream_ao[si], Ts));
            st.op_ar_o  = decl_all_reduce_tp(b, gs, m.b_stream_ao[si], Ts);
            st.b_out    = wcopy(b, nm.f("%s.%s.bias", dn, sn.out_dn),
                                nm.ckpt("%s.%s.bias", pre, sn.out_ck), RAD_BF16, { D }, acc_tok, grp);
            st.op_out_b = add_bias_op(b, Ts, D, st.b_out, m.b_stream_ao[si]);

            /* norm2 + MLP */
            st.op_n2 = make_rms_mod(Ts, true, m.b_stream_ao[si], mod_cur, mod_cur,
                                    cu_buf, m.b_stream_h[si], st.a_hm, colmap);
            if (!m.dit_norm_i8) RAD_ARCH_TRY(st.q_n2.declare(b, gs, st.a_hm, D));

            st.mlp_in.access = acc_tok;
            RAD_ARCH_TRY(st.mlp_in.declare(b, nm, gs, nm.f("%s.%s_mlp_in", dn, sn.tag), g.n_ff, D,
                                           RAD_SHARD_ROW, grp_layer(grp),
                                           { nm.ckpt("%s.%s_mlp.net.0.proj.weight", pre, sn.tag) },
                                           st.a_hm, st.t_ff_in, Ts));
            st.b_ff_in    = wcopy_s(b, nm.f("%s.%s_mlp_in.bias", dn, sn.tag),
                                    nm.ckpt("%s.%s_mlp.net.0.proj.bias", pre, sn.tag),
                                    RAD_BF16, { g.n_ff }, acc_tok, RAD_SHARD_ROW, grp);
            st.op_ff_in_b = add_bias_op(b, Ts, g.n_ff, st.b_ff_in, st.t_ff_in);
            st.op_ff_act  = unary_op(b, "gelu_tanh", Ts, g.n_ff, st.t_ff_in, st.a_ffn.x);
            RAD_ARCH_TRY(st.q_ff.declare(b, gs, st.a_ffn, g.n_ff));

            st.mlp_out.access = acc_tok;
            RAD_ARCH_TRY(st.mlp_out.declare(b, nm, gs, nm.f("%s.%s_mlp_out", dn, sn.tag), D, g.n_ff,
                                            RAD_SHARD_COL, grp_layer(grp),
                                            { nm.ckpt("%s.%s_mlp.net.2.weight", pre, sn.tag) },
                                            st.a_ffn, m.b_stream_ao[si], Ts));
            st.op_ar_ff    = decl_all_reduce_tp(b, gs, m.b_stream_ao[si], Ts);
            st.b_ff_out    = wcopy(b, nm.f("%s.%s_mlp_out.bias", dn, sn.tag),
                                   nm.ckpt("%s.%s_mlp.net.2.bias", pre, sn.tag), RAD_BF16, { D }, acc_tok, grp);
            st.op_ff_out_b = add_bias_op(b, Ts, D, st.b_ff_out, m.b_stream_ao[si]);

            if (!st.op_split || !st.b_out || !st.op_out_b || !st.op_n2 || !st.b_ff_in ||
                !st.op_ff_in_b || !st.op_ff_act || !st.b_ff_out || !st.op_ff_out_b)
                return RAD_E_INVAL;

            if (m.calib_dit.records(l)) {
                const std::string stem = dn;
                RAD_ARCH_TRY(add_calib_site(m.calib_dit, b, gc, l, m.dit_i8, m.dit_g8,
                                            stem + "." + sn.tag + "_in", stem + "." + sn.tag + "_qkv.weight",
                                            st.a_hm, D, D, &st.cs_in));
                RAD_ARCH_TRY(add_calib_site(m.calib_dit, b, gc, l, m.dit_i8, m.dit_g8,
                                            stem + "." + sn.out_dn, stem + "." + sn.out_dn + ".weight",
                                            st.a_attn, qd, qd * g.world, &st.cs_out));
                RAD_ARCH_TRY(add_calib_site(m.calib_dit, b, gc, l, m.dit_i8, m.dit_g8,
                                            stem + "." + sn.tag + "_mlp_in", stem + "." + sn.tag + "_mlp_in.weight",
                                            st.a_hm, D, D, &st.cs_mlp_in));
                RAD_ARCH_TRY(add_calib_site(m.calib_dit, b, gc, l, m.dit_i8, m.dit_g8,
                                            stem + "." + sn.tag + "_mlp_out", stem + "." + sn.tag + "_mlp_out.weight",
                                            st.a_ffn, g.n_ff, g.n_ff * g.world, &st.cs_mlp_out));
            }
        }
    }

    /* ---- target image gather, final gate_add, norm_out, proj_out, flow_euler (renorm=1) */
    m.b_hi    = decl_b(b, nm.f("dit.hi"), RAD_BF16, { T_tgt, D });
    m.b_hi_ao = decl_b(b, nm.f("dit.hi_ao"), RAD_BF16, { T_tgt, D });
    m.b_fz    = decl_b(b, nm.f("dit.fz"), RAD_BF16, { T_tgt, D });
    const char* dit_v_name = nm.f("dit.v");
    m.b_v     = decl_b(b, dit_v_name, RAD_BF16, { T_tgt, C },
                       probe_buf_wants(dit_v_name) ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);
    if (!m.b_hi || !m.b_hi_ao || !m.b_fz || !m.b_v) return RAD_E_INVAL;

    m.op_gtgt_h  = gather_op(b, T_tgt, D, { m.b_stream_h[0], m.b_tgt_from_imgh }, m.b_hi);
    m.op_gtgt_ao = gather_op(b, T_tgt, D, { m.b_stream_ao[0], m.b_tgt_from_imgh }, m.b_hi_ao);
    m.op_fgate   = dit_gate_add(b, T_tgt, D, "none",
                                { m.b_hi_ao, m.b_mod[0][(L - 1) & 1], m.b_hi }, m.b_hi);
    m.op_nout    = rw(b, RAD_OP(b, "rms_mod",
                                RAD_PARAMS(RAD_RANGE("M", 1, T_tgt), RAD_INT("n", D),
                                           RAD_F64("eps", eps), RAD_INT("gated", 0),
                                           RAD_STR("dtype", "bf16"), RAD_STR("norm", "layer")),
                                RAD_NOWEIGHTS),
                      { m.b_fmod, m.b_hi }, { m.b_fz, m.b_hi });
    m.op_pout    = dit_dense_bias(b, nm, "dit.proj_out", "transformer.proj_out", C, D, T_tgt,
                                  m.b_fz, m.b_v, &m.w_pout, &m.b_pout, acc_tok, gx);
    m.op_euler   = dit_flow_euler(b, T_tgt, C, m.max_image_tokens, m.b_v, m.b_state, m.b_prev,
                                  0, 0, 1);
    return m.op_gtgt_h && m.op_gtgt_ao && m.op_fgate && m.op_nout && m.op_pout && m.op_euler
               ? RAD_OK : RAD_E_INVAL;
}

/* ================================================================== declare: Wan 2.1 VAE decoder */
static int declare_decoder(RadBuilder* b, const RadModelMeta* meta, Model& m) {
    return declare_wan21_decoder(b, meta, m.nm, m.dec, m.max_image_tokens, kGrpVaeDec,
                                 m.gt.world, m.b_state, m.b_prev, "qwenimageeditplus", m.C);
}

/* ================================================================== declare */
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->max_seqs <= 0 || ctx->rank < 0 ||
        ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    m.lanes = std::clamp<int64_t>(ctx->max_seqs, 1, kMaxLanes);
    m.max_image_tokens = image_tokens(ctx->gen_max_pixels);
    m.max_refs = reference_count(ctx->gen_max_refs);
    m.ref_tokens_cap = ref_tokens_max();
    m.cond_rows = cond_text_rows(m.max_refs);
    m.te_rows = m.cond_rows + kTemplateRows;
    m.store_rows = m.cond_rows + m.max_refs * m.ref_tokens_cap;

    RAD_ARCH_TRY(geom_from(m.gt, meta, ctx, "bf16", RAD_BF16));
    if (m.gt.n_head_kv <= 0 || (m.gt.n_head % m.gt.n_head_kv) != 0 || m.gt.head_dim != 128) {
        std::fprintf(stderr, "radiance: qwenimageeditplus: expected Qwen2.5-VL-7B LM (28/4 heads, hd 128), "
                             "got %lld/%lld hd %lld\n",
                     (long long)m.gt.n_head_all, (long long)m.gt.n_head_kv_all, (long long)m.gt.head_dim);
        return RAD_E_UNSUPPORTED;
    }

    Names& nm = m.nm;
    Geom& gd = m.gd;
    gd = m.gt;
    gd.n_layer       = rad_meta_geti(meta, "transformer.num_layers", 60);
    gd.head_dim      = rad_meta_geti(meta, "transformer.attention_head_dim", 128);
    gd.n_head_all    = rad_meta_geti(meta, "transformer.num_attention_heads", 24);
    gd.n_head_kv_all = gd.n_head_all;
    gd.n_embd        = gd.head_dim * gd.n_head_all;
    gd.n_ff_all      = rad_meta_geti(meta, "transformer.intermediate_size", 4 * gd.n_embd);
    gd.eps           = (float)rad_meta_getf(meta, "transformer.norm_eps", 1e-6);
    gd.theta         = (float)rad_meta_getf(meta, "transformer.rope_theta", 10000.0);
    RAD_ARCH_TRY(divide_or_fail(gd.n_head_all, gd.world, "transformer.num_attention_heads", &gd.n_head));
    gd.n_head_kv = gd.n_head;
    RAD_ARCH_TRY(divide_or_fail(gd.n_ff_all, gd.world, "transformer.intermediate_size", &gd.n_ff));
    gd.kv_off = 0;
    m.C = rad_meta_geti(meta, "transformer.in_channels", 64);
    if (gd.n_layer <= 0 || gd.n_embd <= 0 || m.C != 64) return RAD_E_UNSUPPORTED;

    RAD_ARCH_TRY(dit_probe_quant(b, nm, m.gt, m.te_qkv0, "te.blk.0.attn_qkv",
                                 { "model.layers.0.self_attn.q_proj.weight",
                                   "model.layers.0.self_attn.k_proj.weight",
                                   "model.layers.0.self_attn.v_proj.weight" },
                                 &m.gt.w_bf16, &m.te_i8, &m.te_g8));
    RAD_ARCH_TRY(dit_probe_quant(b, nm, gd, m.dit_qkv0, "dit.blk.0.img_qkv",
                                 { "transformer.transformer_blocks.0.attn.to_q.weight",
                                   "transformer.transformer_blocks.0.attn.to_k.weight",
                                   "transformer.transformer_blocks.0.attn.to_v.weight" },
                                 &gd.w_bf16, &m.dit_i8, &m.dit_g8));

    if (ctx->max_enc_patches > 0)
        RAD_ARCH_TRY(m.vision.declare(b, meta, ctx, nm, false, "visual"));

    const int64_t lane_rows = m.lanes * m.max_image_tokens;
    m.b_state = decl_b(b, nm.f("lat_state"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_prev  = decl_b(b, nm.f("lat_preview"), RAD_BF16, { lane_rows, m.C }, RAD_BUF_PERSIST);
    m.b_store = decl_b(b, nm.f("cond_store"), RAD_BF16,
                       { 2 * m.lanes * m.store_rows, gd.n_embd }, RAD_BUF_PERSIST);
    if (!m.b_state || !m.b_prev || !m.b_store) return RAD_E_INVAL;

    RAD_ARCH_TRY(lora_names(b, "transformer.", kLoraDiffusionSpellings, {}));
    {
        const bool do_calib_te = ctx->calib_dir && *ctx->calib_dir &&
                                 (!ctx->calib_layer_hi || ctx->calib_layer_lo < m.gt.n_layer);
        const bool do_calib_dit = ctx->calib_dir && *ctx->calib_dir &&
                                  (!ctx->calib_layer_hi || ctx->calib_layer_lo < gd.n_layer);
        if (do_calib_te && do_calib_dit) {
            if (!rad_op_declared(b, "gram_accum")) {
                std::fprintf(stderr, "radiance: qwenimageeditplus: --calib-dir requires gram_accum\n");
                return RAD_E_UNSUPPORTED;
            }
            const int64_t kmax = std::max({ m.gt.n_embd, m.gt.q_dim() * m.gt.world, m.gt.n_ff * m.gt.world,
                                            gd.n_embd, gd.q_dim() * gd.world, gd.n_ff * gd.world });
            m.b_calib_scratch = decl_b(b, nm.f("calib.scratch"), RAD_F32, { kmax, kmax }, RAD_BUF_PERSIST);
            if (!m.b_calib_scratch) return RAD_E_INVAL;
        }
    }
    RAD_ARCH_TRY(declare_te(b, meta, m, ctx));
    RAD_ARCH_TRY(declare_dit(b, meta, m, ctx));
    RAD_ARCH_TRY(declare_reference_encoder(b, meta, m));
    RAD_ARCH_TRY(declare_decoder(b, meta, m));

    if (!ctx->shape_probe) {
        static thread_local std::string tmpl, edit;
        tmpl = std::string(kDropPrefix) + "{prompt}<|im_end|>\n<|im_start|>assistant\n";
        edit = std::string(kDropPrefixEdit) + "{images}{prompt}<|im_end|>\n<|im_start|>assistant\n";

        RadGeneratorDecl d{};
        d.name = "qwen-image-edit-plus";
        d.layout = RAD_GEN_LAYOUT_JOINT_STEP;
        d.tmpl_text = tmpl.c_str();
        d.tmpl_edit = edit.c_str();
        d.tmpl_image = "Picture {n}: {image}";
        d.tmpl_image_sep = "";
        d.drop_prefix = kDropPrefix;
        d.drop_prefix_edit = kDropPrefixEdit;
        d.latent_channels = m.C;
        d.latent_scale = 16;
        d.size_multiple = 32;
        d.pixel_channels = 3;
        d.slot_rows = 1;
        d.max_tokens = m.max_image_tokens;
        d.max_refs = m.max_refs;
        d.ref_area = kRefArea;
        d.vit_ref_area = kVitRefArea;
        d.default_width = 1024;
        d.default_height = 1024;
        d.default_steps = rad_meta_geti(meta, "pipeline.default_steps", 40);
        dit_fill_scheduler(d, meta, 1.0, 1, 0.5, 0.9, 256, 8192);
        d.default_cfg = rad_meta_getf(meta, "pipeline.default_cfg", 4.0);
        d.default_negative = " ";
        d.max_lanes = m.lanes;
        d.image_out = m.dec.b_img;
        d.cond_rows = m.store_rows;
        d.rope_hw_scale = 1.0;
        RAD_ARCH_TRY(rad_declare_generator(b, &d));
        /* Around the container's defaults: a guided checkpoint a range about them, one that runs
         * unguided (a step-distilled merge) its own steps. */
        if (d.default_cfg > 1.0)
            RAD_ARCH_TRY(rad_gen_recommend(b, std::max<int64_t>(1, d.default_steps * 3 / 4),
                                           std::max<int64_t>(50, d.default_steps),
                                           std::max(1.0, d.default_cfg - 1.5), d.default_cfg + 1.5));
        else RAD_ARCH_TRY(rad_gen_recommend(b, d.default_steps, d.default_steps, 1.0, 1.0));
    }
    rad_note(b, "rank %d/%d: Qwen-Image-Edit-2511 -- Qwen2.5-VL-7B (%lldL %s) + 60L Dual-Stream MMDiT (%s)",
             ctx->rank, m.gt.world, (long long)m.gt.n_layer,
             m.te_i8 ? "i8" : (m.gt.w_bf16 ? "bf16" : "fp8"),
             m.dit_i8 ? "i8" : (m.gd.w_bf16 ? "bf16" : "fp8"));
    return RAD_OK;
}

/* ================================================================== step: COND */
static void step_te(RadCtx* c, const RadBatch* batch, Model& m) {
    const int64_t T = batch->n_tok;
    const Geom& g = m.gt;
    const int64_t D = g.n_embd, q_dim = g.q_dim(), kv_dim = g.kv_dim();
    const bool run_vit = m.vision.active && batch->enc_n_patch > 0;
    if (run_vit) m.vision.step(c, batch);
    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_tx, T));
    if (run_vit) {
        const int64_t nmm = batch->n_mm_rows;
        RAD_ISSUE_N(c, m.op_mm, nmm, brows(m.vision.b_out, nmm),
                    praw(batch->mm_rows, RAD_I32, nmm), brows(m.b_tx, T));
    }
    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1);
    const RadOperand pos = batch->rope_pos ? praw2(batch->rope_pos, RAD_I32, 3, T)
                                           : praw(batch->positions, RAD_I32, T);

    for (const TeLayer& L : m.te) {
        RAD_ISSUE_N(c, L.op_n1, T, brows(m.b_tx, T), RAD_W(L.w_n1), brows(m.a_th.x, T));
        L.q_h.step(c, T);
        if (L.cs_in >= 0) m.calib_te.tap(c, (size_t)L.cs_in, T);
        L.qkv.step(c, m.a_th, m.b_tkv, T);
        RAD_ISSUE_N(c, L.op_qkv_b, T, brows(m.b_tkv, T), RAD_W(L.b_qkv), brows(m.b_tkv, T));
        RAD_ISSUE_N(c, L.op_rope, T, brows(m.b_tkv, T), pos);
        RAD_ISSUE_N(c, L.op_attn, T, bcol(m.b_tkv, 0, q_dim, T), bcol(m.b_tkv, q_dim, kv_dim, T),
                    bcol(m.b_tkv, q_dim + kv_dim, kv_dim, T), cu, brows(m.a_tattn.x, T));
        L.q_attn.step(c, T);
        if (L.cs_o >= 0) m.calib_te.tap(c, (size_t)L.cs_o, T);
        L.o.step(c, m.a_tattn, m.b_th2, T);
        if (L.op_ar1) RAD_ISSUE_N(c, L.op_ar1, T * D, brows(m.b_th2, T), RAD_NONE);
        RAD_ISSUE_N(c, L.op_add1, T, brows(m.b_tx, T), brows(m.b_th2, T), brows(m.b_tx, T));

        RAD_ISSUE_N(c, L.op_n2, T, brows(m.b_tx, T), RAD_W(L.w_n2), brows(m.a_th.x, T));
        L.q_h.step(c, T);
        if (L.cs_mlp >= 0) m.calib_te.tap(c, (size_t)L.cs_mlp, T);
        L.gate_up.step(c, m.a_th, m.b_tgu, T);
        L.gq.step(c, m.b_tgu, T);
        if (L.cs_down >= 0) m.calib_te.tap(c, (size_t)L.cs_down, T);
        L.down.step(c, m.a_tffn, m.b_th2, T);
        if (L.op_ar2) RAD_ISSUE_N(c, L.op_ar2, T * D, brows(m.b_th2, T), RAD_NONE);
        RAD_ISSUE_N(c, L.op_add2, T, brows(m.b_tx, T), brows(m.b_th2, T), brows(m.b_tx, T));
    }
    m.calib_te.after_step(c, T);
    RAD_ISSUE_N(c, m.op_te_norm, T, brows(m.b_tx, T), RAD_W(m.w_te_norm), brows(m.b_te_final, T));
}

static void step_cond(RadCtx* c, const RadBatch* batch, Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const int64_t P = G->n_px ? G->seg_h[1] : G->rows;
    const int64_t drop = batch->n_tok - P;
    if (P <= 0 || P > m.cond_rows || drop < 0 || batch->n_tok > m.te_rows) {
        rad_step_fail(c, "qwenimageeditplus: conditioning tokens exceed buffer capacity");
        return;
    }

    step_te(c, batch, m);

    const int64_t D_te = m.gt.n_embd, Dd = m.gd.n_embd;
    RAD_ISSUE_N(c, m.op_txtnorm, P, brow_slice(m.b_te_final, drop, P, D_te),
                RAD_W(m.w_txtnorm), brows(m.b_txtn, P));
    RAD_ISSUE_N(c, m.op_txtin, P, brows(m.b_txtn, P), RAD_W(m.w_txtin), RAD_W(m.b_txtin),
                RAD_NONE, brows(m.b_txt_proj, P));

    const int64_t base = (int64_t)G->branch * m.store_rows, store_total = 2 * m.lanes * m.store_rows;
    const RadOperand lanes = praw(G->lane, RAD_I32, G->n_lane);
    RAD_ISSUE_N(c, m.op_store_t, P, brows(m.b_txt_proj, P), lanes,
                brow_slice(m.b_store, base, store_total - base, Dd));

    CondMeta cm{};
    cm.txt_len = P;
    int64_t row = P;
    for (int64_t i = 0; i < G->n_px; ++i) {
        const int64_t h = G->px_h[3 * i + 1], w = G->px_h[3 * i + 2];
        const int64_t H = h / 8, W = w / 8, Z = m.C / 4, n = H * W / 4;
        if (row + n > m.store_rows) {
            rad_step_fail(c, "qwenimageeditplus: reference tokens exceed store_rows");
            return;
        }
        const auto* px = (const uint16_t*)G->px + 3LL * G->px_h[3 * i];
        RAD_ISSUE_N(c, m.op_enc_cu, 2, praw(G->px_cu + 2 * i + 1, RAD_I32, 1), brows(m.b_enc_cu, 2));
        m.enc.issue(c, h, w, brows(m.b_enc_cu, 2), px);
        RAD_ISSUE_N(c, m.op_enc_norm, H * W, bcol(m.enc_out.buf, 0, Z, H * W), brows(m.b_enc_norm, H * W));
        RAD_ISSUE_N(c, m.op_enc_zero, n, brows(m.b_enc_pack, n));
        RAD_ISSUE_N(c, m.op_enc_pack, n,
                    RAD_P_T2(rad_buf_ptr(c, m.b_enc_norm), RAD_BF16, H, W * Z),
                    RAD_P_T2(rad_buf_ptr(c, m.b_enc_pack), RAD_BF16, H / 2, (W / 2) * m.C));
        RAD_ISSUE_N(c, m.op_enc_project, n, brows(m.b_enc_pack, n),
                    RAD_W(m.w_imgin), RAD_W(m.b_imgin), RAD_NONE, brows(m.b_enc_embed, n));
        RAD_ISSUE_N(c, m.op_enc_store, n, brows(m.b_enc_embed, n), lanes,
                    brow_slice(m.b_store, base + row, store_total - base - row, Dd));
        cm.ref_hw.emplace_back(H / 2, W / 2);
        cm.ref_total += n;
        row += n;
    }

    for (int64_t l = 0; l < G->n_lane; ++l) {
        const int64_t ln = G->lane_h ? G->lane_h[l] : l;
        if (ln >= 0 && ln < m.lanes) m.cond_meta[2 * ln + G->branch] = cm;
    }
}

/* ================================================================== step: DENOISE */
static void step_denoise(RadCtx* c, const RadBatch* batch, Model& m) {
    const RadGenBatch* G = batch->gen_b;
    const Geom& g = m.gd;
    const int64_t N = batch->n_tok, S = batch->n_seq, MS = 2 * S;
    const int64_t D = g.n_embd, qd = g.q_dim(), L = g.n_layer;
    const int64_t NT = G->n_mode_h[0], NR = G->n_mode_h[1], NI = G->n_mode_h[2];
    const int64_t NI_all = NI + NR;

    if (N != NT + NR + NI || S <= 0 || S > g.max_seqs || N > g.max_tok) {
        rad_step_fail(c, "qwenimageeditplus: denoise batch geometry out of bounds");
        return;
    }

    /* ---- Build host routing tables & 3D M-RoPE positions for target/ref/text */
    std::vector<int32_t> img_pack_idx((size_t)NI_all), txt_cu((size_t)(S + 1), 0), mod_cu, img_colmap;
    mod_cu.reserve((size_t)(MS + 1));
    img_colmap.reserve((size_t)MS);
    mod_cu.push_back(0);

    std::vector<int32_t> img_pos((size_t)(3 * NI_all), 0), txt_pos((size_t)(3 * NT), 0);
    std::vector<int32_t> joint_from_streams((size_t)N, 0), img_from_joint((size_t)NI_all, 0);
    std::vector<int32_t> txt_from_joint((size_t)NT, 0), tgt_from_imgh((size_t)NI, 0);

    int64_t tgt_off = 0, ref_off = 0, imgh_off = 0, txt_off = 0, joint_off = 0;
    for (int64_t e = 0; e < S; ++e) {
        const int32_t ln = G->lane_dh ? G->lane_dh[e] : (int32_t)e;
        const int32_t br = G->entry_h[4 * e + 3];
        if (ln < 0 || ln >= m.lanes || (br != 0 && br != 1)) {
            rad_step_fail(c, "qwenimageeditplus: invalid lane/branch in entry_h");
            return;
        }
        const CondMeta& cm = m.cond_meta[2 * ln + br];
        const int64_t n_txt_e = cm.txt_len, n_ref_e = cm.ref_total;
        const int64_t h_tgt = G->entry_h[4 * e + 1] / 16, w_tgt = G->entry_h[4 * e + 2] / 16;
        const int64_t n_tgt_e = h_tgt * w_tgt;
        if (n_txt_e + n_ref_e != G->entry_h[4 * e + 0] ||
            txt_off + n_txt_e > NT || ref_off + n_ref_e > NR || tgt_off + n_tgt_e > NI) {
            rad_step_fail(c, "qwenimageeditplus: entry_h conditioning/image mismatch");
            return;
        }

        txt_cu[(size_t)(e + 1)] = (int32_t)(txt_off + n_txt_e);
        int64_t max_vid = std::max(h_tgt / 2, w_tgt / 2);
        for (const auto& rhw : cm.ref_hw)
            max_vid = std::max(max_vid, std::max(rhw.first / 2, rhw.second / 2));

        for (int64_t i = 0; i < n_txt_e; ++i) {
            const int32_t p = (int32_t)(max_vid + i);
            const int64_t ti = txt_off + i;
            txt_pos[(size_t)ti] = txt_pos[(size_t)(NT + ti)] = txt_pos[(size_t)(2 * NT + ti)] = p;
            joint_from_streams[(size_t)(joint_off + i)] = (int32_t)(-1 - ti);
            txt_from_joint[(size_t)ti] = (int32_t)(joint_off + i);
        }

        for (int64_t i = 0; i < n_tgt_e; ++i) {
            const int64_t r = i / w_tgt, cw = i % w_tgt, ii = imgh_off + i;
            img_pack_idx[(size_t)ii] = (int32_t)(tgt_off + i);
            tgt_from_imgh[(size_t)(tgt_off + i)] = (int32_t)ii;
            img_pos[(size_t)ii] = 0;
            img_pos[(size_t)(NI_all + ii)] = (int32_t)(r - (h_tgt + 1) / 2);
            img_pos[(size_t)(2 * NI_all + ii)] = (int32_t)(cw - (w_tgt + 1) / 2);
            joint_from_streams[(size_t)(joint_off + n_txt_e + i)] = (int32_t)ii;
            img_from_joint[(size_t)ii] = (int32_t)(joint_off + n_txt_e + i);
        }
        mod_cu.push_back((int32_t)(imgh_off + n_tgt_e));
        img_colmap.push_back((int32_t)e);
        imgh_off += n_tgt_e;
        tgt_off  += n_tgt_e;

        if (n_ref_e > 0) {
            int64_t local_ref = 0;
            for (size_t ri = 0; ri < cm.ref_hw.size(); ++ri) {
                const int64_t hr = cm.ref_hw[ri].first, wr = cm.ref_hw[ri].second;
                const int32_t frame = (int32_t)(ri + 1);
                for (int64_t rr = 0; rr < hr; ++rr) {
                    for (int64_t cc = 0; cc < wr; ++cc) {
                        const int64_t ii = imgh_off + local_ref, ro = ref_off + local_ref;
                        img_pack_idx[(size_t)ii] = (int32_t)(-1 - ro);
                        img_pos[(size_t)ii] = frame;
                        img_pos[(size_t)(NI_all + ii)] = (int32_t)(rr - (hr + 1) / 2);
                        img_pos[(size_t)(2 * NI_all + ii)] = (int32_t)(cc - (wr + 1) / 2);
                        joint_from_streams[(size_t)(joint_off + n_txt_e + n_tgt_e + local_ref)] = (int32_t)ii;
                        img_from_joint[(size_t)ii] = (int32_t)(joint_off + n_txt_e + n_tgt_e + local_ref);
                        ++local_ref;
                    }
                }
            }
            mod_cu.push_back((int32_t)(imgh_off + n_ref_e));
            img_colmap.push_back((int32_t)(S + e));
            imgh_off += n_ref_e;
            ref_off  += n_ref_e;
        }
        txt_off   += n_txt_e;
        joint_off += n_txt_e + n_tgt_e + n_ref_e;
    }

    const int64_t n_mod_seg = (int64_t)img_colmap.size();
    RadStream st = rad_stream(c);
    auto up_i32 = [&](rad_buf b, const void* src, int64_t cnt) {
        if (cnt <= 0) return true;
        void* dst = rad_buf_ptr(c, b);
        return dst && rad_memcpy_async(dst, src, cnt * (int64_t)sizeof(int32_t), st) >= 0;
    };
    if (!up_i32(m.b_img_pack_idx, img_pack_idx.data(), NI_all) ||
        !up_i32(m.b_txt_cu, txt_cu.data(), S + 1) ||
        !up_i32(m.b_mod_cu, mod_cu.data(), n_mod_seg + 1) ||
        !up_i32(m.b_img_colmap, img_colmap.data(), n_mod_seg) ||
        !up_i32(m.b_joint_from_streams, joint_from_streams.data(), N) ||
        !up_i32(m.b_from_joint[0], img_from_joint.data(), NI_all) ||
        !up_i32(m.b_from_joint[1], txt_from_joint.data(), NT) ||
        !up_i32(m.b_tgt_from_imgh, tgt_from_imgh.data(), NI) ||
        !up_i32(m.b_pos[0], img_pos.data(), 3 * NI_all) ||
        !up_i32(m.b_pos[1], txt_pos.data(), 3 * NT)) {
        (void)rad_stream_sync(st);
        rad_step_fail(c, "qwenimageeditplus: failed uploading denoise routing tables");
        return;
    }
    rad_stream_sync(st);

    const RadOperand cu = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const RadOperand icu = praw(G->img_cu, RAD_I32, S + 1);
    const RadOperand lanes = praw(G->lane, RAD_I32, S);
    const RadOperand stream_cu[2] = { brows(m.b_mod_cu, n_mod_seg + 1), brows(m.b_txt_cu, S + 1) };
    const RadOperand colmap_op = brows(m.b_img_colmap, n_mod_seg);
    const RadOperand pos_op[2] = { praw2(rad_buf_ptr(c, m.b_pos[0]), RAD_I32, 3, NI_all),
                                   praw2(rad_buf_ptr(c, m.b_pos[1]), RAD_I32, 3, NT) };
    const int64_t Ns[2] = { NI_all, NT }, Ms[2] = { MS, S };
    const int64_t LR = m.lanes * m.max_image_tokens;

    /* ---- timestep MLP (2*S rows: [0..S) = sigma, [S..2S) = 0) */
    RAD_ISSUE_N(c, m.op_tp, S, praw(G->sigma, RAD_F32, S), brows(m.b_tp, S));
    RAD_ISSUE_N(c, m.op_t_one, S, bcol_at(m.b_tp, S, m.t_ch, 0, m.t_ch / 2, S));
    RAD_ISSUE_N(c, m.op_t_zero, S, bcol_at(m.b_tp, S, m.t_ch, m.t_ch / 2, m.t_ch / 2, S));
    RAD_ISSUE_N(c, m.op_t1, MS, brows(m.b_tp, MS), RAD_W(m.w_t1), RAD_W(m.b_t1), RAD_NONE, brows(m.b_te1, MS));
    RAD_ISSUE_N(c, m.op_ts1, MS, brows(m.b_te1, MS), brows(m.b_te1s, MS));
    RAD_ISSUE_N(c, m.op_t2, MS, brows(m.b_te1s, MS), RAD_W(m.w_t2), RAD_W(m.b_t2), RAD_NONE, brows(m.b_temb, MS));
    RAD_ISSUE_N(c, m.op_ts2, MS, brows(m.b_temb, MS), brows(m.a_tembs.x, MS));
    m.q_tembs.step_n(c, MS);
    if (m.cs_tembs >= 0) m.calib_dit.tap(c, (size_t)m.cs_tembs, MS);
    RAD_ISSUE_N(c, m.op_fmod, S, brows(m.a_tembs.x, S), RAD_W(m.w_nout_mod), RAD_W(m.b_nout_mod),
                RAD_NONE, brows(m.b_fmod, S));

    /* ---- target latents + stored text & reference tokens -> img_h / txt streams */
    dit_issue_randn_gather(c, m.op_randn, m.op_lgather, NI, S, G, lanes, icu, m.b_state, LR, m.b_lat);
    RAD_ISSUE_N(c, m.op_imgin, NI, brows(m.b_lat, NI), RAD_W(m.w_imgin), RAD_W(m.b_imgin),
                RAD_NONE, brows(m.b_himg, NI));
    const int64_t store_rows_all = 2 * m.lanes * m.store_rows;
    RAD_ISSUE_N(c, m.op_gtxt, NT, brows(m.b_store, store_rows_all),
                praw(G->mode_src, RAD_I32, NT), brows(m.b_stream_h[1], NT));
    if (NR > 0)
        RAD_ISSUE_N(c, m.op_gref, NR, brows(m.b_store, store_rows_all),
                    praw(G->mode_src + NT, RAD_I32, NR), brows(m.b_href, NR));
    RAD_ISSUE_N(c, m.op_pack_img, NI_all, brows(m.b_himg, NI),
                brows(m.b_href, std::max<int64_t>(1, NR)),
                brows(m.b_img_pack_idx, NI_all), brows(m.b_stream_h[0], NI_all));

    auto issue_norm = [&](int si, rad_op op_n, const QuantAct& qn, bool gated,
                          const RadOperand& gop, const RadOperand& ss, const ActQ& a_hm) {
        const int64_t nr = Ns[si];
        const RadOperand yop = gated ? brows(m.b_stream_ao[si], nr) : RAD_NONE;
        if (m.dit_norm_i8) {
            if (si == 0)
                RAD_ISSUE_N(c, op_n, nr, yop, gop, ss, RAD_NONE, stream_cu[0],
                            brows(m.b_stream_h[0], nr), brows(a_hm.cq(), nr), brows(a_hm.cs(), nr),
                            RAD_NONE, colmap_op);
            else
                RAD_ISSUE_N(c, op_n, nr, yop, gop, ss, RAD_NONE, stream_cu[1],
                            brows(m.b_stream_h[1], nr), brows(a_hm.cq(), nr), brows(a_hm.cs(), nr),
                            RAD_NONE);
        } else {
            if (si == 0)
                RAD_ISSUE_N(c, op_n, nr, yop, gop, ss, RAD_NONE, stream_cu[0],
                            brows(m.b_stream_h[0], nr), brows(a_hm.x, nr), colmap_op);
            else
                RAD_ISSUE_N(c, op_n, nr, yop, gop, ss, RAD_NONE, stream_cu[1],
                            brows(m.b_stream_h[1], nr), brows(a_hm.x, nr));
            qn.step_n(c, nr);
        }
    };

    /* ---- 60 dual-stream MMDiT blocks */
    for (int64_t l = 0; l < L; ++l) {
        const DitLayer& B = m.dit[(size_t)l];
        const bool gated_n1 = l > 0;

        for (int si = 0; si < 2; ++si) {
            const DitStream& ds = B.s[si];
            const int64_t nr = Ns[si], ms = Ms[si];
            const rad_buf mod_cur = m.b_mod[si][l & 1], mod_prev = m.b_mod[si][(l - 1) & 1];
            ds.mod.step(c, m.a_tembs, m.b_mod_raw, MS, 0, ms, 0);
            RAD_ISSUE_N(c, ds.op_mod_b, ms, brows(m.b_mod_raw, ms), RAD_W(ds.b_mod), brows(mod_cur, ms));
            const RadOperand g_prev = gated_n1 ? bcol_at(mod_prev, 0, 6 * D, 5 * D, D, ms) : RAD_NONE;
            issue_norm(si, ds.op_n1, ds.q_n1, gated_n1, g_prev, bcol_at(mod_cur, 0, 6 * D, 0, 2 * D, ms), ds.a_hm);
            if (ds.cs_in >= 0) m.calib_dit.tap(c, (size_t)ds.cs_in, nr);
            ds.qkv.step(c, ds.a_hm, ds.t_qkv, nr);
            RAD_ISSUE_N(c, ds.op_qkv_b, nr, brows(ds.t_qkv, nr), RAD_W(ds.b_qkv), brows(ds.t_qkv, nr));
            RAD_ISSUE_N(c, ds.op_qkr, nr, brows(ds.t_qkv, nr), pos_op[si], RAD_W(ds.w_nq), RAD_W(ds.w_nk));
        }

        /* Join [txt_e, tgt_e, ref_e] -> joint attention -> split back */
        RAD_ISSUE_N(c, B.op_join_qkv, N, brows(B.s[0].t_qkv, NI_all), brows(B.s[1].t_qkv, NT),
                    brows(m.b_joint_from_streams, N), brows(B.b_joint_qkv, N));
        RAD_ISSUE_N(c, B.op_attn, N, bcol(B.b_joint_qkv, 0, qd, N), bcol(B.b_joint_qkv, qd, qd, N),
                    bcol(B.b_joint_qkv, 2 * qd, qd, N), cu, brows(B.b_joint_attn, N));

        for (int si = 0; si < 2; ++si) {
            const DitStream& ds = B.s[si];
            const int64_t nr = Ns[si], ms = Ms[si];
            const rad_buf mod_cur = m.b_mod[si][l & 1];
            RAD_ISSUE_N(c, ds.op_split, nr, brows(B.b_joint_attn, N),
                        brows(m.b_from_joint[si], nr), brows(ds.a_attn.x, nr));
            ds.q_attn.step_n(c, nr);
            if (ds.cs_out >= 0) m.calib_dit.tap(c, (size_t)ds.cs_out, nr);
            ds.out.step(c, ds.a_attn, m.b_stream_ao[si], nr);
            if (ds.op_ar_o) RAD_ISSUE_N(c, ds.op_ar_o, nr * D, brows(m.b_stream_ao[si], nr), RAD_NONE);
            RAD_ISSUE_N(c, ds.op_out_b, nr, brows(m.b_stream_ao[si], nr), RAD_W(ds.b_out),
                        brows(m.b_stream_ao[si], nr));

            issue_norm(si, ds.op_n2, ds.q_n2, true,
                       bcol_at(mod_cur, 0, 6 * D, 2 * D, D, ms),
                       bcol_at(mod_cur, 0, 6 * D, 3 * D, 2 * D, ms), ds.a_hm);
            if (ds.cs_mlp_in >= 0) m.calib_dit.tap(c, (size_t)ds.cs_mlp_in, nr);
            ds.mlp_in.step(c, ds.a_hm, ds.t_ff_in, nr);
            RAD_ISSUE_N(c, ds.op_ff_in_b, nr, brows(ds.t_ff_in, nr), RAD_W(ds.b_ff_in), brows(ds.t_ff_in, nr));
            RAD_ISSUE_N(c, ds.op_ff_act, nr, brows(ds.t_ff_in, nr), brows(ds.a_ffn.x, nr));
            ds.q_ff.step_n(c, nr);
            if (ds.cs_mlp_out >= 0) m.calib_dit.tap(c, (size_t)ds.cs_mlp_out, nr);
            ds.mlp_out.step(c, ds.a_ffn, m.b_stream_ao[si], nr);
            if (ds.op_ar_ff) RAD_ISSUE_N(c, ds.op_ar_ff, nr * D, brows(m.b_stream_ao[si], nr), RAD_NONE);
            RAD_ISSUE_N(c, ds.op_ff_out_b, nr, brows(m.b_stream_ao[si], nr), RAD_W(ds.b_ff_out),
                        brows(m.b_stream_ao[si], nr));
        }
    }

    m.calib_dit.after_step(c, NI_all);

    /* ---- target rows out -> final gate -> norm_out -> proj_out -> flow_euler (renorm=1) */
    RAD_ISSUE_N(c, m.op_gtgt_h, NI, brows(m.b_stream_h[0], NI_all), brows(m.b_tgt_from_imgh, NI), brows(m.b_hi, NI));
    RAD_ISSUE_N(c, m.op_gtgt_ao, NI, brows(m.b_stream_ao[0], NI_all), brows(m.b_tgt_from_imgh, NI), brows(m.b_hi_ao, NI));
    RAD_ISSUE_N(c, m.op_fgate, NI, brows(m.b_hi_ao, NI),
                bcol_at(m.b_mod[0][(L - 1) & 1], 0, 6 * D, 5 * D, D, MS), icu, brows(m.b_hi, NI));
    RAD_ISSUE_N(c, m.op_nout, NI, RAD_NONE, RAD_NONE, brows(m.b_fmod, S), RAD_NONE, icu,
                brows(m.b_hi, NI), brows(m.b_fz, NI));
    RAD_ISSUE_N(c, m.op_pout, NI, brows(m.b_fz, NI), RAD_W(m.w_pout), RAD_W(m.b_pout), RAD_NONE, brows(m.b_v, NI));
    dit_issue_flow_euler(c, m.op_euler, NI, S, G, lanes, icu, m.b_v, m.b_state, m.b_prev, LR);
}

/* ================================================================== step: DECODE */
static void step_decode(RadCtx* c, const RadBatch* batch, const Model& m) {
    step_wan21_decode(c, batch, m.dec, m.C, m.max_image_tokens, m.b_state, m.b_prev,
                      m.gt.world, m.gt.rank);
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    dit_step_dispatch(c, batch, "qwenimageeditplus",
                      [&]() { step_cond(c, batch, m); },
                      [&]() { step_denoise(c, batch, m); },
                      [&]() { step_decode(c, batch, m); });
}

/* ================================================================== probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    const int64_t tokens = image_tokens(out->gen_max_pixels);
    const int64_t refs   = reference_count(out->gen_max_refs);
    if (tokens == 0) return RAD_E_INVAL;
    out->gen_rows = 2 * (tokens + cond_text_rows(refs) + refs * ref_tokens_max());
    out->gen_patches = refs * kVitPatchesMax;
    return RAD_OK;
}

} /* namespace qwenimageeditplus */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(qwenimageeditplus)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(qwenimageeditplus, "qwenimageeditplus", "", "0.1.0",
                "Qwen-Image-Edit-2511: Qwen2.5-VL-7B + 60-layer Dual-Stream MMDiT + Wan 2.1 "
                "16ch VAE; bf16, fp8, or rotated int4/int8")
#endif
