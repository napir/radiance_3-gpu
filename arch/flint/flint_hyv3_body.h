/* flint_hyv3_body.h -- shared body for Recursive Flint (FLINT_MODE=1) and Tencent Hy-Memory HYV3
 * (FLINT_MODE=0): dense prefix layers followed by sigmoid-routed MoE + ungated shared expert. */
#include <arch/rad_arch.h>
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_mlp_q.h>
#include <arch/rad_block_moe_q.h>
#if FLINT_MODE
#include <arch/rad_block_dflash2.h>
#include <arch/rad_block_dflash1.h>   /* MuseTaps */
#endif
#include "rad_abi_layout.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace FLINT_NS {
using namespace rad::arch;

struct Layer {
    bool  dense = false;
#if FLINT_MODE
    bool  sliding = false;
#endif
    AttnQ attn{};
    MlpQ  dense_mlp{};
    MoeQ  moe{};
};

struct Model {
    Names   nm{};
    Geom    g{};
    int64_t n_ff_expert = 0, n_ff_shared = 0;
    rad_kvgroup kv_full = 0;
#if FLINT_MODE
    rad_kvgroup kv_win = 0;
    bool    trunk_rot = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;
    ActQ    hr{};
#endif

    rad_buf x = 0, h_out = 0, logits = 0;
    ActQ    h{};
    rad_buf q = 0, k = 0, v = 0;
    ActQ    attn{};
    rad_buf dense_gate_up = 0;
    ActQ    dense_ffn{};
    MoeQ::Wire mw{};

    rad_weight token = 0, final_norm = 0, lm_head = 0;
    rad_op embed = 0, embed_ar = 0, shared_one = 0, final_rms = 0, gather = 0, logits_op = 0;
    std::vector<Layer> layers;
#if FLINT_MODE
    /* incoai's DFlash2 drafter (Flint-DFlash2, arch/common/rad_block_dflash2.h), declared when the
     * container carries it (rad-convert --draft-model) and this serve speculates. The trunk copies
     * the residual stream after each layer the drafter names into `taps.src`; the drafter's own
     * layers take absolute indices after the trunk's. */
    MuseTaps      taps{};
    Dflash2       df{};
    Dflash2::Wire dfw{};
    rad_kvgroup   kv_draft = 0;
    bool          have_df = false;
#endif
};

static Model g_model[MAX_SLOTS];

#if FLINT_MODE
static bool is_full(int64_t l) {
    return l == 0 || l == 1 || l == 48 || (l >= 5 && l <= 45 && (l - 5) % 4 == 0);
}

static int64_t meta_i(const RadModelMeta* meta, const char* a, const char* b, int64_t def) {
    int64_t v = meta_text_geti(meta, a, INT64_MIN);
    if (v == INT64_MIN && b) v = meta_text_geti(meta, b, INT64_MIN);
    return v == INT64_MIN ? def : v;
}

static int check_model(const RadModelMeta* meta, const Geom& g, Model& m) {
    const int64_t sliding = meta_i(meta, "sliding_window", "flint.attention.sliding_window", 513);
    const int64_t n_expert = meta_text_geti(meta, "num_experts", meta->n_expert);
    const int64_t top_k = meta_text_geti(meta, "num_experts_per_tok", meta->n_expert_used);
    const int64_t moe_ff = meta_i(meta, "moe_intermediate_size",
                                  "flint.expert_feed_forward_length", 512);
    const int64_t shared = meta_i(meta, "shared_expert_intermediate_size",
                                  "flint.expert_shared_feed_forward_length", 1024);
    const int64_t dense_ff = meta_i(meta, "intermediate_size",
                                    "flint.feed_forward_length", 6144);
    if (g.n_layer != 49 || g.n_embd != 2048 || g.n_head_all != 32 || g.n_head_kv_all != 4 ||
        g.head_dim != 128 || g.n_vocab_all != 150144 || dense_ff != 6144 ||
        sliding != 513 || n_expert != 256 || top_k != 6 || moe_ff != 512 || shared != 1024) {
        fprintf(stderr, "radiance: flint: unsupported geometry (49 layers, 2048-wide, 32/4 "
                        "heads x 128, vocab 150144, 256 experts top-6, expert width 512, shared "
                        "1024, sliding 513); got %lld layers, %lld-wide, %lld/%lld heads, "
                        "vocab %lld, %lld experts top-%lld, expert %lld, shared %lld, "
                        "sliding %lld, dense %lld\n",
                (long long)g.n_layer, (long long)g.n_embd, (long long)g.n_head_all,
                (long long)g.n_head_kv_all, (long long)g.n_vocab_all, (long long)n_expert,
                (long long)top_k, (long long)moe_ff, (long long)shared, (long long)sliding,
                (long long)dense_ff);
        return RAD_E_UNSUPPORTED;
    }
    if (g.world != 1 && g.world != 2) {
        fprintf(stderr, "radiance: flint supports tensor-parallel world sizes 1 and 2\n");
        return RAD_E_UNSUPPORTED;
    }
    m.n_ff_expert = moe_ff;
    m.n_ff_shared = shared;
    return RAD_OK;
}
#else
static int check_format(const RadModelMeta* meta, bool* out_fp8, bool* out_gguf) {
    const char* q = meta && meta->quant ? meta->quant : "";
    const bool fp8_src  = std::strcmp(q, "fp8") == 0;
    const bool gguf_src = std::strcmp(q, "gguf_ftype_15") == 0;
    if (!fp8_src && !gguf_src && *q) {
        fprintf(stderr, "radiance: HYV3 expects '', 'fp8', or 'gguf_ftype_15'; got '%s'\n", q);
        return RAD_E_UNSUPPORTED;
    }
    if (fp8_src) {
        const char* fmt = rad_meta_gets(meta, "quantization_config.fmt", nullptr);
        if (fmt && std::strcmp(fmt, "e4m3") != 0) return RAD_E_UNSUPPORTED;
        const char* method = rad_meta_gets(meta, "quantization_config.quant_method", nullptr);
        if (method && std::strcmp(method, "fp8") != 0) return RAD_E_UNSUPPORTED;
    }
    *out_fp8  = fp8_src;
    *out_gguf = gguf_src;
    return RAD_OK;
}

static int check_model(const RadModelMeta* meta, const Geom& g, Model& model) {
    if (g.n_layer < 2 || g.n_embd != 2048 || g.n_head_all != 32 || g.n_head_kv_all != 4 ||
        g.head_dim != 128 || g.n_vocab_all != 120832 || (g.world != 1 && g.world != 2)) {
        fprintf(stderr, "radiance: hyv3 supports Hy-Memory's 2048-wide, 32/4-head, "
                        "head_dim=128 geometry at tensor-parallel world sizes 1 or 2\n");
        return RAD_E_UNSUPPORTED;
    }
    if (meta_text_geti(meta, "qk_norm", 0) != 1 ||
        meta_text_geti(meta, "moe_router_use_sigmoid", 0) != 1 ||
        meta_text_geti(meta, "moe_router_enable_expert_bias", 0) != 1 ||
        meta_text_geti(meta, "route_norm", 0) != 1 ||
        meta_text_geti(meta, "enable_moe_fp32_combine", 0) != 1 ||
        meta_text_geti(meta, "attention_bias", 0) != 0 ||
        meta_text_geti(meta, "mlp_bias", 0) != 0) {
        fprintf(stderr, "radiance: hyv3 requires QK norm, sigmoid routing with correction bias, "
                        "route normalization, FP32 MoE combine, and bias-free projections\n");
        return RAD_E_UNSUPPORTED;
    }
    const int64_t first_dense = meta_text_geti(meta, "first_k_dense_replace", -1);
    const int64_t n_expert = meta_text_geti(meta, "num_experts", 0);
    const int64_t top_k = meta_text_geti(meta, "num_experts_per_tok", 0);
    const int64_t n_shared = meta_text_geti(meta, "num_shared_experts", 0);
    const int64_t moe_intermediate = meta_text_geti(meta, "moe_intermediate_size", 0);
    const int64_t n_ff_shared = meta_text_geti(meta, "expert_hidden_dim", 0);
    model.n_ff_expert = n_ff_shared;
    const double route_scale = meta_text_getf(meta, "router_scaling_factor", 1.0);
    const char* schedule = meta_text_gets(meta, "mlp_layer_types", nullptr);
    std::vector<int> kinds;
    if (first_dense != 1 || n_expert != meta->n_expert || top_k != meta->n_expert_used ||
        n_expert != 128 || top_k != 8 || n_shared != 1 || model.n_ff_expert != 768 ||
        n_ff_shared != 768 || moe_intermediate != 1536 || !std::isfinite(route_scale) ||
        std::fabs(route_scale - 2.826) > 1e-6 || model.n_ff_expert % RAD_SCALE_GROUP != 0) {
        fprintf(stderr, "radiance: hyv3: unsupported MoE geometry/config; expected 128 experts, "
                        "top-8, 768-wide routed and shared experts, normalized "
                        "sigmoid routing scaled by 2.826, and one dense first layer\n");
        return RAD_E_UNSUPPORTED;
    }
    if (schedule && *schedule) {
        RAD_ARCH_TRY(parse_layer_kinds("hyv3", schedule, {"sparse"}, "dense", &kinds));
        if ((int64_t)kinds.size() != g.n_layer) {
            fprintf(stderr, "radiance: hyv3: mlp_layer_types names %zu layers; the model has %lld\n",
                    kinds.size(), (long long)g.n_layer);
            return RAD_E_UNSUPPORTED;
        }
        for (int64_t l = 0; l < g.n_layer; ++l)
            if (kinds[(size_t)l] != (l == 0 ? 0 : 1)) {
                fprintf(stderr, "radiance: hyv3: layer %lld has an unsupported MLP kind; expected "
                                "dense at layer 0 and sparse afterwards\n", (long long)l);
                return RAD_E_UNSUPPORTED;
            }
    }
    const int64_t shared_width = n_ff_shared * n_shared;
    if (shared_width <= 0 || shared_width % RAD_SCALE_GROUP != 0) return RAD_E_SHAPE;
    model.n_ff_shared = shared_width;
    return RAD_OK;
}
#endif

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);

#if !FLINT_MODE
    bool fp8_src = false, gguf_src = false;
    RAD_ARCH_TRY(check_format(meta, &fp8_src, &gguf_src));
#endif
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;
    Names& nm = m.nm;
    RAD_ARCH_TRY(check_model(meta, g, m));

    if (ctx->kv_dtype != RAD_DT_INVALID && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_I8) {
        fprintf(stderr, "radiance: %s serves a bf16 or an int8 KV cache, not %s\n",
                FLINT_MODE ? "flint" : "HYV3", rad_dtype_name((uint32_t)ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(yarn_from(g, meta, "", g.head_dim));

    const int64_t n_expert_all = meta_text_geti(meta, "num_experts", meta->n_expert);
    const int64_t top_k = meta_text_geti(meta, "num_experts_per_tok", meta->n_expert_used);
    if (n_expert_all % g.world != 0) return RAD_E_SHAPE;
    const int64_t n_expert_local = n_expert_all / g.world;

    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_FULL;
    kd.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
    kd.n_head_kv = g.n_head_kv;
    kd.head_dim = g.head_dim;
    m.kv_full = rad_decl_kv_group(b, nm.f(FLINT_MODE ? "kv_full" : "kv_attn"), &kd);
    if (!m.kv_full) return RAD_E_INVAL;
#if FLINT_MODE
    const int64_t sliding = meta_i(meta, "sliding_window", "flint.attention.sliding_window", 513);
    RadKVGroupDecl kw = kd;
    kw.kind = RAD_KV_WINDOW;
    kw.window = sliding;
    m.kv_win = rad_decl_kv_group(b, nm.f("kv_win"), &kw);
    if (!m.kv_win) return RAD_E_INVAL;
#endif
    g.kv_dtype = rad_dtype_name(kd.dtype);

    const int64_t T = g.max_tok, qd = g.q_dim(), kvd = g.kv_dim();
    m.layers.resize((size_t)g.n_layer);

    MoeQ::Config mc{};
    mc.n_expert_all = n_expert_all;
    mc.n_expert = n_expert_local;
    mc.expert_base = n_expert_local * g.rank;
    mc.probed_expert = mc.expert_base;
    mc.top_k = top_k;
    mc.n_ff_exp = m.n_ff_expert;
    mc.norm_topk = 1;
    mc.sigmoid_router = 1;
    mc.route_scale = meta_text_getf(meta, "router_scaling_factor", FLINT_MODE ? 1.0 : 2.826);
    mc.shared_ungated = 1;
    mc.shared_fp32_combine = FLINT_MODE ? 0 : 1;
    mc.shared_one_external = g.world == 1;
    mc.router_fuse = 1;
    mc.rows = T < 2048 ? T : 2048;
    block_slice_128(m.n_ff_shared, g.world, g.rank, &mc.shared_lo, &mc.shared_hi);
    mc.n_ff_shared = mc.shared_hi - mc.shared_lo;

#if FLINT_MODE
    RAD_ARCH_TRY(m.layers[0].attn.q.probe(b, nm, g, nm.f("blk.0.attn_q"),
                                          { nm.ckpt("model.layers.0.self_attn.q_proj.weight") }));
    {
        RadEncoding enc{};
        m.trunk_rot = weight_enc(b, nm.f("blk.0.attn_q.weight"), &enc) &&
                      trunk_rotation(enc, &m.trunk_g8);
    }
    const int64_t l_moe = 2;
    MoeQ::Src probe_src{};
    probe_src.experts = nm.ckpt("model.layers.%lld.mlp.experts", (long long)l_moe);
    RAD_ARCH_TRY(MoeQ::probe(b, nm, (int)l_moe, probe_src, &mc));
    if (m.trunk_rot && (mc.expert_bf16 || !mc.expert_rot)) {
        fprintf(stderr, "radiance: flint: the trunk is rotated int8 and the routed experts are "
                        "%s; a rotated trunk's experts read its int8 codes and are stored rotated "
                        "(data/recipes/flint-iq8r.recipe)\n",
                mc.expert_bf16 ? "plain bf16" : "unrotated");
        return RAD_E_UNSUPPORTED;
    }
    if (!m.trunk_rot && (mc.expert_i8 || mc.expert_iqr)) {
        fprintf(stderr, "radiance: flint: the routed experts are rotated int8 and the trunk is "
                        "not; they read the trunk's rotated int8 codes, so convert the trunk with "
                        "them (data/recipes/flint-iq8r.recipe)\n");
        return RAD_E_UNSUPPORTED;
    }
    const bool rot = m.trunk_rot;
    const int64_t g8 = m.trunk_g8;
    const bool h_fed = rot && rad_op_declared(b, "rmsnorm_had_quant_i8g") &&
                       (g.world != 2 || rad_op_declared(b, "ar_rmsnorm_had_quant_i8g"));
    m.x = decl_b(b, nm.f("x"), RAD_BF16, {T, g.n_embd});
    m.h.x = decl_b(b, nm.f("h"), RAD_BF16, {T, g.n_embd});
    RAD_ARCH_TRY(m.h.declare_qs(b, nm, g, "h", g.n_embd, 0, true, !h_fed,
                                rot ? g8 : (int64_t)RAD_SCALE_GROUP));
    m.h.q8_fed = m.h.q8_rot = h_fed;
    if (rot && !h_fed) {
        RAD_ARCH_TRY(m.hr.declare_qs(b, nm, g, "moe_hr", g.n_embd, 0, true, false,
                                     RAD_SCALE_GROUP));
        m.hr.q8_fed = m.hr.q8_rot = true;
    }
    m.q = decl_b(b, nm.f("attn_q"), RAD_BF16, {T, qd});
    m.k = decl_b(b, nm.f("attn_k"), RAD_BF16, {T, kvd});
    m.v = decl_b(b, nm.f("attn_v"), RAD_BF16, {T, kvd});
    m.attn.x = decl_b(b, nm.f("attn_out"), RAD_BF16, {T, qd});
    RAD_ARCH_TRY(m.attn.declare_qs(b, nm, g, "attn_out", qd, 0, true, false,
                                   rot ? g8 : (int64_t)RAD_SCALE_GROUP));
    m.attn.q8_fed = m.attn.q8_rot = rot;
    m.dense_gate_up = decl_b(b, nm.f("dense_gate_up"), RAD_BF16, {T, 2 * g.n_ff});
    m.dense_ffn.x = decl_b(b, nm.f("dense_ffn"), RAD_BF16, {T, g.n_ff});
    if (rot)
        RAD_ARCH_TRY(m.dense_ffn.declare_pair(b, nm, g, "dense_ffn", g.n_ff, 0, true, g8,
                                              "gated_had_quant_i8g"));
    else
        RAD_ARCH_TRY(m.dense_ffn.declare_qs(b, nm, g, "dense_ffn", g.n_ff, 0, true));
#else
    if (fp8_src) mc.expert_f32_scale = 1;
    m.x = decl_b(b, nm.f("x"), RAD_BF16, {T, g.n_embd});
    m.h.x = decl_b(b, nm.f("h"), RAD_BF16, {T, g.n_embd});
    RAD_ARCH_TRY(m.h.declare_qs(b, nm, g, "h", g.n_embd, 0, !fp8_src));
    m.q = decl_b(b, nm.f("attn_q"), RAD_BF16, {T, qd});
    m.k = decl_b(b, nm.f("attn_k"), RAD_BF16, {T, kvd});
    m.v = decl_b(b, nm.f("attn_v"), RAD_BF16, {T, kvd});
    m.attn.x = decl_b(b, nm.f("attn_out"), RAD_BF16, {T, qd});
    RAD_ARCH_TRY(m.attn.declare_qs(b, nm, g, "attn_out", qd, 0, !fp8_src));
    m.dense_gate_up = decl_b(b, nm.f("dense_gate_up"), RAD_BF16, {T, 2 * g.n_ff});
    m.dense_ffn.x = decl_b(b, nm.f("dense_ffn"), RAD_BF16, {T, g.n_ff});
    RAD_ARCH_TRY(m.dense_ffn.declare_qs(b, nm, g, "dense_ffn", g.n_ff, 0, !fp8_src));
#endif
    m.h_out = decl_b(b, nm.f("h_out"), RAD_BF16, {g.max_logit_rows, g.n_embd});
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    const int64_t R = T, S = mc.rows * top_k;
    m.mw.x = m.x;
    m.mw.h = m.h;
#if FLINT_MODE
    m.mw.hr = m.hr;
#endif
    m.mw.logits = decl_b(b, nm.f("moe_logits"), RAD_F32, {R, n_expert_all});
    m.mw.ids = decl_b(b, nm.f("moe_ids"), RAD_I32, {R, top_k});
    m.mw.ew = decl_b(b, nm.f("moe_weights"), RAD_F32, {R, top_k});
    m.mw.eoff = decl_b(b, nm.f("moe_offsets"), RAD_I32, {n_expert_local + 1});
    m.mw.ecnt = decl_b(b, nm.f("moe_counts"), RAD_I32, {n_expert_local}, RAD_BUF_PERSIST);
    m.mw.sorted = decl_b(b, nm.f("moe_sorted"), RAD_I32, {S});
    m.mw.egu = decl_b(b, nm.f("moe_gate_up"), RAD_BF16, {S, 2 * mc.n_ff_exp});
    m.mw.eff.x = decl_b(b, nm.f("moe_ffn"), RAD_BF16, {S, mc.n_ff_exp});
#if FLINT_MODE
    if (rot) {
        RAD_ARCH_TRY(m.mw.eff.declare_qs(b, nm, g, "moe_ffn", mc.n_ff_exp, S, true, false,
                                         RAD_SCALE_GROUP));
        m.mw.eff.q8_fed = m.mw.eff.q8_rot = true;
    } else {
        RAD_ARCH_TRY(m.mw.eff.declare_qs(b, nm, g, "moe_ffn", mc.n_ff_exp, S, true));
    }
#else
    RAD_ARCH_TRY(m.mw.eff.declare_qs(b, nm, g, "moe_ffn", mc.n_ff_exp, S, !fp8_src));
#endif
    m.mw.edn = decl_b(b, nm.f("moe_down"), RAD_BF16, {S, g.n_embd});
#if !FLINT_MODE
    m.mw.moe = decl_b(b, nm.f("moe_routed"), RAD_BF16, {T, g.n_embd});
#endif
    m.mw.sgu = decl_b(b, nm.f("shared_gate_up"), RAD_BF16, {T, 2 * mc.n_ff_shared});
    m.mw.sff.x = decl_b(b, nm.f("shared_ffn"), RAD_BF16, {T, mc.n_ff_shared});
#if FLINT_MODE
    if (rot) {
        LinearQ& sd = m.layers[(size_t)l_moe].moe.sh_down;
        RAD_ARCH_TRY(sd.probe(b, nm, g, nm.f("blk.%lld.ffn_down_shexp", (long long)l_moe),
                              { nm.ckpt("model.layers.%lld.mlp.shared_expert.down_proj.weight",
                                        (long long)l_moe) }));
        const int64_t sg = sd.probed_i8 ? sd.probed_g8 : g8;
        RAD_ARCH_TRY(m.mw.sff.declare_pair(b, nm, g, "shared_ffn", mc.n_ff_shared, 0, true, sg,
                                           "gated_had_quant_i8g"));
    } else {
        RAD_ARCH_TRY(m.mw.sff.declare_qs(b, nm, g, "shared_ffn", mc.n_ff_shared, 0, true));
    }
#else
    RAD_ARCH_TRY(m.mw.sff.declare_qs(b, nm, g, "shared_ffn", mc.n_ff_shared, 0, !fp8_src));
#endif
    m.mw.sout = decl_b(b, nm.f("shared_out"), RAD_BF16, {T, g.n_embd});
    m.mw.sgate = decl_b(b, nm.f("shared_one"), RAD_BF16, {T, 1});
    if (mc.shared_one_external) {
        m.shared_one = rw(b, RAD_OP(b, "fill",
                             RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", 1),
                                        RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0)),
                             RAD_NOWEIGHTS), {}, {m.mw.sgate});
        if (!m.shared_one) return RAD_E_INVAL;
    }

#if !FLINT_MODE
    if (gguf_src) {
        RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("token_embd.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("output_norm.weight")));
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("output.weight"),
                                  nm.ckpt("token_embd.weight")));
    } else
#endif
    {
        RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
        RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                                  nm.ckpt("model.embed_tokens.weight")));
    }
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.final_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.lm_head = decl_w(b, nm.f("output.weight"),
                       weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                       {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.embed = rw(b, RAD_OP(b, "embed_lookup",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                               RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                               RAD_INT("vocab_offset", g.vocab_off)),
                    RAD_WEIGHTS(m.token)), {}, {m.x});
    if (g.world > 1) m.embed_ar = decl_all_reduce_exact(b, g, m.x);

#if FLINT_MODE
    /* ---- the drafter's taps, declared before the trunk's layers: the buffer planner takes
     * lifetimes in declaration order, and layer_fold below keeps a tapped layer's residual add. */
    if (rad_ctx_draft_head(ctx) && rad_meta_gets(meta, "draft.architectures", "")[0]) {
        if (dflash_kind(meta) != 2) {
            fprintf(stderr, "radiance: flint: the container carries a '%s' drafter; this plugin "
                            "serves a DFlash2 one (incoai/Flint-DFlash2, rad-convert "
                            "--draft-model)\n", rad_meta_gets(meta, "draft.architectures", ""));
            return RAD_E_UNSUPPORTED;
        }
        if (m.taps.read(meta, g.n_layer) <= 0) {
            fprintf(stderr, "radiance: flint: the container carries a drafter whose "
                            "target_layer_ids name no layer of this %lld-layer trunk\n",
                    (long long)g.n_layer);
            return RAD_E_INVAL;
        }
        RAD_ARCH_TRY(m.taps.declare(b, nm, g, T, m.x, RAD_BF16));
    }
#endif

    AttnQ::Wire aw{};
    aw.x = m.x; aw.h = m.h; aw.q = m.q; aw.k = m.k; aw.v = m.v; aw.attn = m.attn;
    MlpQ::Wire dw{};
    dw.x = m.x; dw.h = m.h; dw.gate_up = m.dense_gate_up; dw.ffn = m.dense_ffn;

    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
#if FLINT_MODE
        lay.dense = (l < 2);
        lay.sliding = !is_full(l);
        const bool gguf = false;
#else
        lay.dense = (l == 0);
        const bool gguf = gguf_src;
#endif
        const char* pre = gguf ? nm.ckpt("blk.%lld", (long long)l)
                               : nm.ckpt("model.layers.%lld", (long long)l);
        AttnQ::Src as{};
        if (gguf) {
            as.norm   = nm.ckpt("%s.attn_norm.weight", pre);
            as.q      = nm.ckpt("%s.attn_q.weight", pre);
            as.k      = nm.ckpt("%s.attn_k.weight", pre);
            as.v      = nm.ckpt("%s.attn_v.weight", pre);
            as.q_norm = nm.ckpt("%s.attn_q_norm.weight", pre);
            as.k_norm = nm.ckpt("%s.attn_k_norm.weight", pre);
            as.o      = nm.ckpt("%s.attn_output.weight", pre);
        } else {
            as.norm   = nm.ckpt("%s.input_layernorm.weight", pre);
            as.q      = nm.ckpt("%s.self_attn.q_proj.weight", pre);
            as.k      = nm.ckpt("%s.self_attn.k_proj.weight", pre);
            as.v      = nm.ckpt("%s.self_attn.v_proj.weight", pre);
            as.q_norm = nm.ckpt("%s.self_attn.q_norm.weight", pre);
            as.k_norm = nm.ckpt("%s.self_attn.k_norm.weight", pre);
            as.o      = nm.ckpt("%s.self_attn.o_proj.weight", pre);
#if FLINT_MODE
            as.sink   = nm.ckpt("%s.self_attn.softmax_offset", pre);
            as.window = lay.sliding ? sliding : 0;
            as.qkr_i8 = true;
#endif
        }
#if FLINT_MODE
        const rad_kvgroup grp = lay.sliding ? m.kv_win : m.kv_full;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, grp));
        const LayerFold f = layer_fold(g, l, g.n_layer, m.taps.layer, m.taps.n, false);
        int status = lay.attn.declare(b, nm, g, (int)l, grp, lay.sliding ? g.head_dim : 0, aw, as,
                                      f.mix_fold, false, f.mix_ar_in, f.mix_ar_out);
#else
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_full));
        int status = lay.attn.declare(b, nm, g, (int)l, m.kv_full, g.head_dim, aw, as,
                                      l > 0, false);
#endif
        if (status < 0) {
            fprintf(stderr, "radiance: %s: attention layer %lld declaration failed (%d)\n",
                    FLINT_MODE ? "flint" : "hyv3", (long long)l, status);
            return status;
        }
        if (lay.dense) {
            MlpQ::Src ds{};
            if (gguf) {
                ds.norm = nm.ckpt("%s.ffn_norm.weight", pre);
                ds.gate = nm.ckpt("%s.ffn_gate.weight", pre);
                ds.up   = nm.ckpt("%s.ffn_up.weight", pre);
                ds.down = nm.ckpt("%s.ffn_down.weight", pre);
            } else {
                const char* mlp = nm.ckpt("%s.mlp", pre);
                ds.norm = nm.ckpt("%s.post_attention_layernorm.weight", pre);
                ds.gate = nm.ckpt("%s.gate_proj.weight", mlp);
                ds.up   = nm.ckpt("%s.up_proj.weight", mlp);
                ds.down = nm.ckpt("%s.down_proj.weight", mlp);
            }
#if FLINT_MODE
            status = lay.dense_mlp.declare(b, nm, g, (int)l, dw, ds, true, f.mlp_add,
                                           f.mlp_ar_in, f.mlp_ar_out);
#else
            status = lay.dense_mlp.declare(b, nm, g, (int)l, dw, ds, true, l + 1 == g.n_layer);
#endif
            if (status < 0) {
                fprintf(stderr, "radiance: %s: dense layer %lld declaration failed (%d)\n",
                        FLINT_MODE ? "flint" : "hyv3", (long long)l, status);
                return status;
            }
        } else {
            MoeQ::Src ms{};
            ms.cfg = mc;
            if (gguf) {
                ms.norm            = nm.ckpt("%s.ffn_norm.weight", pre);
                ms.router          = nm.ckpt("%s.ffn_gate_inp.weight", pre);
                ms.router_bias     = nm.ckpt("%s.exp_probs_b", pre);
                ms.experts_gate    = nm.ckpt("%s.ffn_gate_exps.weight", pre);
                ms.experts_up      = nm.ckpt("%s.ffn_up_exps.weight", pre);
                ms.experts_down    = nm.ckpt("%s.ffn_down_exps.weight", pre);
                ms.shared_mlp_gate = nm.ckpt("%s.ffn_gate_shexp.weight", pre);
                ms.shared_mlp_up   = nm.ckpt("%s.ffn_up_shexp.weight", pre);
                ms.shared_mlp_down = nm.ckpt("%s.ffn_down_shexp.weight", pre);
            } else {
                const char* mlp = nm.ckpt("%s.mlp", pre);
                ms.norm        = nm.ckpt("%s.post_attention_layernorm.weight", pre);
                ms.router      = nm.ckpt(FLINT_MODE ? "%s.gate.weight" : "%s.router.gate.weight", mlp);
                ms.router_bias = nm.ckpt("%s.expert_bias", mlp);
                ms.experts     = nm.ckpt("%s.experts", mlp);
                ms.shared      = nm.ckpt(FLINT_MODE ? "%s.shared_expert" : "%s.shared_mlp", mlp);
            }
#if FLINT_MODE
            status = lay.moe.declare(b, nm, g, (int)l, m.mw, ms, true, f.mlp_add, f.mlp_ar_in,
                                     f.mlp_ar_out);
#else
            if (!fp8_src) {
                status = MoeQ::probe(b, nm, (int)l, ms, &ms.cfg);
                if (status < 0) {
                    fprintf(stderr, "radiance: HYV3: expert format probe failed at layer %lld (%d)\n",
                            (long long)l, status);
                    return status;
                }
            }
            status = lay.moe.declare(b, nm, g, (int)l, m.mw, ms, true, l + 1 == g.n_layer);
#endif
            if (status < 0) {
                fprintf(stderr, "radiance: %s: MoE layer %lld declaration failed (%d)\n",
                        FLINT_MODE ? "flint" : "hyv3", (long long)l, status);
                return status;
            }
        }
    }

    m.final_rms = rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_WEIGHTS(m.final_norm)), {m.x}, {m.h.x});
    m.gather = rw(b, RAD_OP(b, "gather_rows",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS), {m.h.x}, {m.h_out});
    m.logits_op = rw(b, RAD_OP(b, "logits_gemm",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_WEIGHTS(m.lm_head)), {m.h_out}, {m.logits});

#if FLINT_MODE
    /* ---- the drafter, last: its passes run after the whole trunk, and declared earlier its
     * buffers could share bytes with the trunk's tail (arch/llama_fp8's note). */
    if (m.taps.n > 0) {
        Dflash2MetaOpts o{};
        o.tag          = "Flint DFlash2";
        o.log_prefix   = "radiance: flint";
        o.ck_head      = rad_meta_geti(meta, "tie_word_embeddings", 0)
                             ? "model.embed_tokens.weight" : "lm_head.weight";
        o.base_layer   = (int)g.n_layer;
        o.n_taps       = m.taps.n;
        o.prefetch     = (int64_t)12 << 20;
        o.trained_blk  = dflash_block(meta);
        o.src_buf      = m.taps.src;
        o.tok_embd     = m.token;
        o.head_w       = m.lm_head;
        o.kv_repl_ok   = true;
        o.check_embd   = true;
        o.short_block  = true;
        o.allow_couple = true;
        RAD_ARCH_TRY(declare_dflash2_from_meta(b, nm, meta, ctx, g, o, &m.df, &m.dfw,
                                               &m.kv_draft));
        m.have_df = true;
        char ids[64] = {};
        int  off = 0;
        for (int t = 0; t < m.taps.n && off < (int)sizeof(ids) - 8; ++t)
            off += snprintf(ids + off, sizeof(ids) - (size_t)off, t ? " %d" : "%d",
                            m.taps.layer[t]);
        rad_note(b, "the drafter reads the residual stream after layer(s) %s; those layers keep "
                    "their own residual add", ids);
    }
    rad_note(b, "Flint: %lld layers (2 dense, 47 top-%lld/%lld sigmoid MoE), %lld/%lld "
                "attention/KV heads x %lld; expert width %lld, shared %lld, window %lld on %s; "
                "per-head sink on every layer; %s trunk, %s KV cache",
             (long long)g.n_layer, (long long)top_k, (long long)n_expert_all,
             (long long)g.n_head_all, (long long)g.n_head_kv_all, (long long)g.head_dim,
             (long long)m.n_ff_expert, (long long)mc.n_ff_shared, (long long)sliding,
             g.world == 2 ? "both cards" : "one card",
             rot ? (g8 == RAD_I8_GROUP_WIDE ? "IQ8R (rotated int8)" : "rotated int8") : "unrotated",
             g.kv_dtype);
#else
    rad_note(b, "HYV3: %lld layers (dense first, then top-%lld/%lld sigmoid MoE), %lld/%lld "
                "attention/KV heads x %lld; expert width %lld, shared width %lld, router scale "
                "%.3f",
             (long long)g.n_layer, (long long)top_k, (long long)n_expert_all,
             (long long)g.n_head_all, (long long)g.n_head_kv_all, (long long)g.head_dim,
             (long long)m.n_ff_expert, (long long)m.n_ff_shared, mc.route_scale);
#endif
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
#if FLINT_MODE
    /* A drafter pass: positive is the query pass proposing the block, negative the context pass
     * turning the rows the trunk just committed into the drafter's own K and V. */
    if (batch->draft_pass != 0) {
        if (!m.have_df) {
            rad_step_fail(c, "the batch asks for a drafter pass and no drafter is declared: the "
                             "container carries no `draft.` block, or declare ran at max_spec 0");
            return;
        }
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }
#endif
    RAD_ISSUE(c, m.embed,
              praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.token),
              brows(m.x, batch->n_tok));
    if (m.embed_ar)
        RAD_ISSUE_N(c, m.embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.x, batch->n_tok), RAD_NONE);
    if (m.shared_one)
        RAD_ISSUE_N(c, m.shared_one, batch->n_tok, brows(m.mw.sgate, batch->n_tok));
    for (size_t li = 0; li < m.layers.size(); ++li) {
        Layer& layer = m.layers[li];
        layer.attn.step(c, batch);
        if (layer.dense) layer.dense_mlp.step(c, batch);
        else layer.moe.step(c, batch);
#if FLINT_MODE
        /* The drafter reads this layer's completed residual, if it taps it. */
        m.taps.step(c, m.x, batch->n_tok, (int64_t)li, m.g.n_embd);
#endif
    }
    RAD_ISSUE(c, m.final_rms, brows(m.x, batch->n_tok), RAD_W(m.final_norm),
              brows(m.h.x, batch->n_tok));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out,
                    brows(m.h.x, batch->n_tok), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.h_out, batch->n_out));
        RAD_ISSUE_N(c, m.logits_op, batch->n_out,
                    brows(m.h_out, batch->n_out), RAD_W(m.lm_head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
#if FLINT_MODE
    /* A DFlash2 drafter denoises `block_size` rows; the anchor proposes nothing. Block diffusion
     * is trained for one block length, so no other depth is offered. */
    if (dflash_kind(meta) == 2) {
        const long long bs = dflash_block(meta);
        if (bs > 1) {
            out->draft_depth       = (int)(bs - 1);
            out->draft_depth_fixed = 1;
        }
    }
#endif
    return RAD_OK;
}

}  // namespace FLINT_NS
