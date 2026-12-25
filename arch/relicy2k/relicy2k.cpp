/* GeneralReasoning/Relic-Y2K-20B-Chat. The checkpoint reports model_type=qwen3,
 * but alternates four local layers with one global layer, each with its own RoPE base.
 * Plain BF16 and the GPTQ recipe share the checkpoint descriptor. The mapped weights
 * choose the activation and GEMM paths at declaration time. */
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_mlp_q.h>
#include <cstring>
#include <vector>

namespace relicy2k {
using namespace rad::arch;

constexpr int kLayers = 50;
constexpr int kWindow = 1024;
constexpr float kLocalTheta = 10000.f;

struct Layer {
    AttnQ attn;
    MlpQ mlp;
};

struct Model {
    std::vector<Layer> layers;
    rad_buf x = 0, h = 0, selected = 0, logits = 0;
    rad_weight tok = 0, norm = 0, head = 0;
    rad_op embed = 0, embed_ar = 0, final_norm = 0, gather = 0, project = 0;
    int64_t width = 0;
};
static Model models[MAX_SLOTS];

static int check_config(const RadModelMeta* m, std::vector<int>& global) {
    if ((m->quant && *m->quant) ||
        std::strcmp(rad_meta_gets(m, "model_type", ""), "qwen3") ||
        std::strcmp(rad_meta_gets(m, "architectures", ""), "Y2kSwaForCausalLM") ||
        m->n_layers != kLayers || m->n_embd != 4480 || m->n_ff != 22400 || m->n_expert ||
        m->n_head != 64 || m->n_head_kv != 8 || m->head_dim != 128 || m->n_vocab != 131072 ||
        m->n_ctx_train != 131072 || m->rms_eps != 1e-6f || m->rope_theta != 1000000.f ||
        rad_meta_getf(m, "rope_local_base_freq", 0) != kLocalTheta ||
        rad_meta_getf(m, "partial_rotary_factor", 1) != 1 ||
        rad_meta_geti(m, "use_sliding_window", 0) != 1 ||
        rad_meta_geti(m, "sliding_window", 0) != kWindow ||
        rad_meta_geti(m, "tie_word_embeddings", 0) || rad_meta_geti(m, "attention_bias", 0) ||
        std::strcmp(rad_meta_gets(m, "hidden_act", ""), "silu")) {
        std::fprintf(stderr, "radiance: relicy2k requires the Relic-Y2K-20B-Chat configuration\n");
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(parse_layer_kinds("relicy2k", rad_meta_gets(m, "layer_types", ""),
                                   {"full_attention"}, "sliding_attention", &global));
    if (global.size() != kLayers) {
        std::fprintf(stderr, "radiance: relicy2k expected %d layer types, got %zu\n",
                     kLayers, global.size());
        return RAD_E_FORMAT;
    }
    for (int l = 0; l < kLayers; ++l) {
        if (global[l] != is_full_attention(l, 5)) {
            std::fprintf(stderr, "radiance: relicy2k unexpected attention type at layer %d\n", l);
            return RAD_E_UNSUPPORTED;
        }
    }
    return RAD_OK;
}

/* A fused producer may write only rotated codes. Refuse a partial recipe before a
 * plain linear can consume a stale BF16 plane. The vocabulary head is never rotated. */
static int check_matrix(RadBuilder* b, const char* name, bool i8, bool rotate) {
    RadEncoding e{};
    if (!weight_enc(b, name, &e)) return RAD_OK;  // a builder without a weight source
    const bool ok = i8 ? e.plane[0].dtype == RAD_I8 &&
                         enc_affine_scale(e, 2, rotate ? "fwht128" : nullptr,
                                          RAD_BF16, 1, RAD_SCALE_GROUP)
                       : rad_enc_is(&e, "plain") && e.n_planes == 1 && e.plane[0].dtype == RAD_BF16;
    if (ok) return RAD_OK;
    std::fprintf(stderr, "radiance: relicy2k expected %s for '%s'\n",
                 !i8 ? "BF16" : rotate ? "FWHT128 int8 G128" : "plain int8 G128", name);
    return RAD_E_DTYPE;
}

static AttnQ::Src attention_sources(Names& nm, int l) {
    AttnQ::Src a{};
    a.norm   = nm.ckpt("model.layers.%d.input_layernorm.weight", l);
    a.q      = nm.ckpt("model.layers.%d.self_attn.q_proj.weight", l);
    a.k      = nm.ckpt("model.layers.%d.self_attn.k_proj.weight", l);
    a.v      = nm.ckpt("model.layers.%d.self_attn.v_proj.weight", l);
    a.o      = nm.ckpt("model.layers.%d.self_attn.o_proj.weight", l);
    a.q_norm = nm.ckpt("model.layers.%d.self_attn.q_norm.weight", l);
    a.k_norm = nm.ckpt("model.layers.%d.self_attn.k_norm.weight", l);
    return a;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS) return RAD_E_INVAL;
    std::vector<int> global;
    RAD_ARCH_TRY(check_config(meta, global));
    Geom g{};
    RAD_ARCH_TRY(geom_from(g, meta, ctx, "bf16", RAD_BF16));
    RAD_ARCH_TRY(yarn_from(g, meta, "", g.head_dim));
    if (g.rope_mc || g.rope_scale != 1.f || g.yarn.factor != 0.f) {
        std::fprintf(stderr, "radiance: relicy2k requires unscaled split-half RoPE\n");
        return RAD_E_UNSUPPORTED;
    }
    Model& m = models[rad_build_slot(ctx)];
    m = Model{};
    m.layers.resize(kLayers);
    Names nm(ctx->scope);
    const int64_t T = g.max_tok, E = g.n_embd, Q = g.q_dim(), K = g.kv_dim(), F = g.n_ff;
    m.width = E;

    // LinearQ remembers the probe's mapping, so the first QKV is concatenated only once.
    const auto first = attention_sources(nm, 0);
    LinearQ& qkv = m.layers[0].attn.qkv;
    RAD_ARCH_TRY(qkv.probe(b, nm, g, nm.f("blk.0.attn_qkv"), {first.q, first.k, first.v}));
    const bool i8 = qkv.probed_i8;
    g.w_bf16 = !i8;
    // There are 175 groups in the down projection. Equal TP2 shards cut a group in half.
    if (i8 && F % RAD_SCALE_GROUP) {
        std::fprintf(stderr, "radiance: relicy2k int8 needs whole FFN groups of 128 per rank. "
                             "Use one rank for this container.\n");
        return RAD_E_UNSUPPORTED;
    }

    RadKVGroupDecl kd{};
    kd.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
    kd.head_dim = g.head_dim;
    kd.n_head_kv = g.n_head_kv;
    kd.kind = RAD_KV_WINDOW;
    kd.window = kWindow;
    const rad_kvgroup local = rad_decl_kv_group(b, nm.f("kv_sliding"), &kd);
    kd.kind = RAD_KV_FULL;
    kd.window = 0;
    const rad_kvgroup full = rad_decl_kv_group(b, nm.f("kv_global"), &kd);
    if (!local || !full) return RAD_E_INVAL;
    g.kv_dtype = rad_dtype_name(kd.dtype);

    AttnQ::Wire aw{};
    MlpQ::Wire mw{};
    m.x = aw.x = mw.x = decl_b(b, nm.f("x"), RAD_BF16, {T, E});
    m.h = aw.h.x = decl_b(b, nm.f("h"), RAD_BF16, {T, E});
    RAD_ARCH_TRY(aw.h.declare_pair(b, nm, g, "h", E, 0, i8, RAD_SCALE_GROUP,
                                   "rmsnorm_had_quant_i8g"));
    mw.h = aw.h;
    aw.qkv = decl_b(b, nm.f("attn_qkv"), RAD_BF16, {T, Q + 2 * K});
    aw.q = decl_b(b, nm.f("attn_q"), RAD_BF16, {T, Q});
    aw.k = decl_b(b, nm.f("attn_k"), RAD_BF16, {T, K});
    aw.attn.x = decl_b(b, nm.f("attn_out"), RAD_BF16, {T, Q});
    RAD_ARCH_TRY(aw.attn.declare_pair(b, nm, g, "attn_out", Q, 0, i8, RAD_SCALE_GROUP,
                                      "had_quant_act_i8g"));
    mw.gate_up = decl_b(b, nm.f("gate_up"), RAD_BF16, {T, 2 * F});
    mw.ffn.x = decl_b(b, nm.f("ffn"), RAD_BF16, {T, F});
    RAD_ARCH_TRY(mw.ffn.declare_pair(b, nm, g, "ffn", F, 0, i8, RAD_SCALE_GROUP,
                                     "gated_had_quant_i8g"));
    m.selected = decl_b(b, nm.f("h_out"), RAD_BF16, {g.max_logit_rows, E});
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    RAD_ARCH_TRY(check_matrix(b, nm.f("token_embd.weight"), false, false));
    RAD_ARCH_TRY(check_matrix(b, nm.f("output.weight"), i8, false));
    m.tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, E},
                   RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {E},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.head = decl_w(b, nm.f("output.weight"), i8 ? RAD_I8 : RAD_BF16, {g.n_vocab, E},
                    RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.embed = rw(b, RAD_OP(b, "embed_lookup",
                     RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                RAD_INT("vocab_offset", g.vocab_off)),
                     RAD_WEIGHTS(m.tok)), {}, {m.x});
    if (g.world > 1) m.embed_ar = decl_all_reduce_exact(b, g, m.x);

    for (int l = 0; l < kLayers; ++l) {
        Layer& layer = m.layers[l];
        const rad_kvgroup kv = global[l] ? full : local;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));
        // Only KV retention is window-relative. AttnQ rotates Q and K at absolute positions.
        Geom ag = g;
        AttnQ::Src a = l ? attention_sources(nm, l) : first;
        if (!global[l]) {
            ag.theta = kLocalTheta;
            a.window = kWindow;
        }
        // Each subsequent norm folds in the preceding delta. Commit the final residual here.
        RAD_ARCH_TRY(layer.attn.declare(b, nm, ag, l, kv, g.head_dim, aw, a, l > 0, false));
        MlpQ::Src f{};
        f.norm = nm.ckpt("model.layers.%d.post_attention_layernorm.weight", l);
        f.gate = nm.ckpt("model.layers.%d.mlp.gate_proj.weight", l);
        f.up   = nm.ckpt("model.layers.%d.mlp.up_proj.weight", l);
        f.down = nm.ckpt("model.layers.%d.mlp.down_proj.weight", l);
        RAD_ARCH_TRY(layer.mlp.declare(b, nm, g, l, mw, f, true, l + 1 == kLayers));
        for (const char* base : {"attn_qkv", "attn_output", "ffn_gate_up", "ffn_down"})
            RAD_ARCH_TRY(check_matrix(b, nm.f("blk.%d.%s.weight", l, base), i8, true));
    }

    m.final_norm = rmsnorm_op(b, T, E, g.eps, m.norm, m.x, m.h);
    m.gather = rw(b, RAD_OP(b, "gather_rows",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", E),
                                 RAD_STR("dtype", g.dtype)), RAD_NOWEIGHTS), {m.h}, {m.selected});
    m.project = rw(b, RAD_OP(b, "logits_gemm",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                                  RAD_INT("n_embd", E), RAD_STR("dtype", g.dtype)),
                       RAD_WEIGHTS(m.head)), {m.selected}, {m.logits});
    rad_note(b, "Relic-Y2K-20B-Chat: %s, 40 local layers (window 1024, theta 10000), "
                "10 global layers (theta 1000000), Q/K RMSNorm, no drafter",
             i8 ? "FWHT128 int8 G128 with unrotated int8 head" : "BF16");
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    if (batch->enc || batch->n_mm_rows) {
        rad_step_fail(c, "relicy2k supports text only");
        return;
    }
    if (batch->draft_pass) {
        rad_step_fail(c, "relicy2k has no drafter");
        return;
    }
    const Model& m = models[rad_slot(c)];
    const int64_t T = batch->n_tok, N = batch->n_out;
    RAD_ISSUE(c, m.embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.tok), brows(m.x, T));
    if (m.embed_ar)
        RAD_ISSUE_N(c, m.embed_ar, T * m.width, brows(m.x, T), RAD_NONE);
    for (const Layer& layer : m.layers) {
        layer.attn.step(c, batch);
        layer.mlp.step(c, batch);
    }
    RAD_ISSUE(c, m.final_norm, brows(m.x, T), RAD_W(m.norm), brows(m.h, T));
    if (N > 0) {
        RAD_ISSUE_N(c, m.gather, N, brows(m.h, T), praw(batch->out_ids, RAD_I32, N),
                    brows(m.selected, N));
        RAD_ISSUE_N(c, m.project, N, brows(m.selected, N), RAD_W(m.head), brows(m.logits, N));
    }
}
} // namespace relicy2k

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(relicy2k, "relicy2k", "", "0.1.0",
                "Relic-Y2K-20B-Chat with sliding and global attention, BF16 or rotated int8 G128")
#endif
