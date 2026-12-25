/* laguna.cpp -- Poolside Laguna S 2.1 (118B-A8B), the first cut.
 *
 * What this plugin declares today:
 *
 *   - the BF16 checkpoint: 48 hybrid-attention layers (12 global, 36 sliding at window 512),
 *     GQA with 48/72 query heads over 8 KV heads at head_dim 128, per-head q/k RMSNorm, partial
 *     rotary on the global layers, a per-head softplus gate on the attention output, and a
 *     sigmoid top-10 router over 256 experts plus one ungated shared expert.
 *   - layer 0 is the checkpoint's one dense MLP (mlp_only_layers [0]); 1..47 are MoE.
 *   - TP splits heads, experts and the dense FFN; the router stays replicated on every rank.
 *
 * Also declared: IQR (w8a8_fwht128) routed experts, the DFlash drafter, and the GPTQ calibration
 * tap on the routed experts (on when RADIANCE_CALIB_DIR is set). The source checkpoint is
 * poolside/Laguna-S-2.1 (BF16 safetensors + tokenizer).
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_dflash1.h>
#include <arch/rad_block_moe_q.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace laguna {
using namespace rad::arch;

struct Layer {
    Geom       lg{};
    bool       local = false;          /* sliding_attention layer */
    int64_t    heads = 0;              /* query heads on this rank */
    int64_t    kvh = 0;                /* KV heads on this rank */
    int64_t    qdim = 0, kvdim = 0;
    int64_t    rot = 0;                /* rotary width inside head_dim */
    rad_kvgroup kv = 0;
    rad_weight an = 0, q = 0, k = 0, v = 0, gate = 0, o = 0, fn = 0, qn = 0, kn = 0;
    rad_weight gu = 0, down = 0;       /* layer 0's dense MLP only */
    rad_buf    qb = 0, kb = 0, vb = 0, attn = 0, gatebuf = 0;
    rad_buf    gubuf = 0, ffbuf = 0;   /* dense MLP intermediates */
    rad_op     anorm = 0, qp = 0, kp = 0, vp = 0, qnorm = 0, knorm = 0;
    rad_op     rq = 0, rk = 0, store = 0, attnop = 0, gp = 0, gatemul = 0, op = 0;
    rad_op     reduce_attn = 0, add_attn = 0;
    rad_op     fnorm = 0, gup = 0, act = 0, dp = 0, reduce_ffn = 0, add_ffn = 0;
    bool       moe = true;
    MoeQ       mlp{};
};

struct Model {
    Names   nm{""};
    Geom    g{};
    bool    iqr = false;
    rad_kvgroup kv = 0;
    rad_kvgroup kv_win = 0;    /* the 36 sliding layers: paged, bounded by sliding_window */
    rad_buf x = 0, h = 0, hq8 = 0, hs8 = 0, hout = 0, logits = 0;
    rad_weight tok = 0, norm = 0, head = 0;
    rad_op  embed = 0, embed_ar = 0, final_norm = 0, gather = 0, logits_op = 0;
    MoeQ::Wire mw{};
    std::vector<Layer> layers;
    MuseTaps taps{};
    Dflash1 df{};
    rad_kvgroup kv_draft = 0;
    bool have_df = false;
};
static Model models[MAX_SLOTS];

/* The metadata flattens JSON arrays to whitespace-separated tokens. Read them tolerantly so a
 * change from "[1, 2]" to "1 2" in the converter cannot silently change the layer schedule. */
static int read_ints(const char* s, std::vector<int64_t>& out) {
    if (!s) return RAD_E_INVAL;
    const char* p = s;
    while (*p) {
        while (*p && !std::isdigit((unsigned char)*p) && *p != '-') ++p;
        if (!*p) break;
        char* end = nullptr;
        long long v = std::strtoll(p, &end, 10);
        if (end == p) break;
        out.push_back((int64_t)v);
        p = end;
    }
    return out.empty() ? RAD_E_INVAL : RAD_OK;
}

static int read_types(const char* s, std::vector<std::string>& out) {
    if (!s) return RAD_E_INVAL;
    std::istringstream in(s);
    std::string w;
    while (in >> w) out.push_back(w);
    return out.empty() ? RAD_E_INVAL : RAD_OK;
}

/* YaRN of one rotary section. rad_arch.h's yarn_from reads only a top-level rope_parameters
 * object; Laguna keeps one object per layer type, so read the nested one here and let decl_rope's
 * decl_rotary append the four coefficients, as it does for every other YaRN model. */
static int yarn_nested(Geom& g, const RadModelMeta* meta, const std::string& home, int64_t rot) {
    const std::string type_key = home + "rope_type";
    const char* type = rad_meta_gets(meta, type_key.c_str(), "default");
    if (!type || !std::strcmp(type, "default") || !std::strcmp(type, "mrope")) {
        g.yarn = {};
        g.rope_scale = 1.0f;
        return RAD_OK;
    }
    if (std::strcmp(type, "yarn")) {
        std::fprintf(stderr, "radiance: laguna: rotary type '%s' at %s is not implemented\n",
                     type, home.c_str());
        return RAD_E_UNSUPPORTED;
    }
    auto num = [&](const char* key, double dflt) {
        return rad_meta_getf(meta, (home + key).c_str(), dflt);
    };
    const double factor  = num("factor", 0.0);
    const double orig    = num("original_max_position_embeddings", 0.0);
    const double fast    = num("beta_fast", 32.0), slow = num("beta_slow", 1.0);
    const double mag     = num("attention_factor", factor > 1.0 ? 1.0 + 0.1 * std::log(factor) : 1.0);
    const char* tr       = rad_meta_gets(meta, (home + "truncate").c_str(), "true");
    const double trunc   = tr && !std::strcmp(tr, "false") ? 0.0 : 1.0;
    if (!std::isfinite(factor) || factor < 1.0 || !(orig >= 1.0) || orig != std::floor(orig) ||
        !std::isfinite(fast) || !std::isfinite(slow) || slow <= 0.0 || fast < slow ||
        !std::isfinite(mag) || mag <= 0.0 || !(g.theta > 1.0f) || rot < 2 || (rot & 1)) {
        std::fprintf(stderr, "radiance: laguna: invalid YaRN parameters at %s\n", home.c_str());
        return RAD_E_INVAL;
    }
    for (const char* k : {"mscale", "mscale_all_dim"})
        if (rad_meta_gets(meta, (home + k).c_str(), nullptr)) {
            std::fprintf(stderr, "radiance: laguna: YaRN %s is not implemented\n", k);
            return RAD_E_UNSUPPORTED;
        }
    auto corr = [&](double beta) {
        return rot * std::log(orig / (beta * 2.0 * 3.14159265358979323846)) /
               (2.0 * std::log((double)g.theta));
    };
    double lo = corr(fast), hi = corr(slow);
    if (trunc != 0.0) { lo = std::floor(lo); hi = std::ceil(hi); }
    const RadYarn y = {(float)factor, (float)std::max(0.0, lo),
                       (float)std::min((double)rot - 1, hi), (float)mag};
    if (!rad_yarn_valid(y)) {
        std::fprintf(stderr, "radiance: laguna: YaRN at %s has an empty correction range\n",
                     home.c_str());
        return RAD_E_INVAL;
    }
    g.yarn = y;
    g.rope_scale = 1.0f;
    return RAD_OK;
}

static int check_meta(const RadModelMeta* m, const Geom& g,
                      const std::vector<int64_t>& heads, const std::vector<std::string>& types,
                      bool* iqr) {
    /* XS 2.1 uses 40 layers with top-8 routing alongside S 2.1 (48 layers, top-10); everything else is read from the checkpoint meta. */
    const bool s21 = g.n_layer == 48 && m->n_expert_used == 10, xs21 = g.n_layer == 40 && m->n_expert_used == 8;
    if (m->n_expert != 256 || !(s21 || xs21) || m->n_expert_shared != 1 ||
        g.head_dim != 128 || g.n_head_kv_all != 8 ||
        std::strcmp(rad_meta_gets(m, "gating", "per-head"), "per-head") ||
        std::strcmp(rad_meta_gets(m, "hidden_act", "silu"), "silu") ||
        rad_meta_geti(m, "tie_word_embeddings", 0) ||
        rad_meta_geti(m, "attention_bias", 0) ||
        rad_meta_geti(m, "decoder_sparse_step", 1) != 1 ||
        !(rad_meta_getf(m, "sliding_window", 0) > 0)) {
        std::fprintf(stderr, "radiance: laguna: expected Laguna S 2.1 (48 layers, top-10) or XS 2.1 (40 layers, top-8) geometry: "
                             "256 experts plus one shared, head_dim 128, 8 KV heads, "
                             "per-head softplus gates, SiLU, untied, bias-free\n");
        return RAD_E_UNSUPPORTED;
    }
    if (heads.size() != (size_t)g.n_layer || types.size() != (size_t)g.n_layer) {
        std::fprintf(stderr, "radiance: laguna: layer lists have %zu heads and %zu types for "
                             "%lld layers\n", heads.size(), types.size(), (long long)g.n_layer);
        return RAD_E_FORMAT;
    }
    std::vector<int64_t> dense;
    RAD_ARCH_TRY(read_ints(rad_meta_gets(m, "mlp_only_layers", nullptr), dense));
    if (dense.size() != 1 || dense[0] != 0) {
        std::fprintf(stderr, "radiance: laguna: this plugin declares only mlp_only_layers [0]\n");
        return RAD_E_UNSUPPORTED;
    }
    *iqr = m->quant && !std::strcmp(m->quant, "w8a8_fwht128");
    if (m->quant && m->quant[0] && !*iqr) {
        std::fprintf(stderr, "radiance: laguna: only BF16 and the IQR-expert '#w8a8_fwht128' "
                             "container are declared so far; descriptor '%s' is not served\n",
                     m->quant);
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_SLOTS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = models[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;
    std::vector<int64_t> heads;
    std::vector<std::string> types;
    RAD_ARCH_TRY(read_ints(rad_meta_gets(meta, "num_attention_heads_per_layer", nullptr), heads));
    RAD_ARCH_TRY(read_types(rad_meta_gets(meta, "layer_types", nullptr), types));
    bool iqr = false;
    RAD_ARCH_TRY(check_meta(meta, g, heads, types, &iqr));
    m.iqr = iqr;
    /* The IQR-expert container keeps the trunk (attention, dense layer 0, shared expert, head) at
     * BF16; only the routed experts are int8/IQR, and MoeQ is the block that takes those codes. */
    g.w_bf16 = !iqr;

    /* Routed and shared expert widths come from the checkpoint (XS 2.1: 512 / 512; S 2.1: 1024 / 1024). */
    const int64_t moe_ff_all = rad_meta_geti(meta, "moe_intermediate_size", 1024);
    const int64_t shared_ff_all = rad_meta_geti(meta, "shared_expert_intermediate_size", moe_ff_all);
    if (moe_ff_all <= 0 || shared_ff_all <= 0) {
        std::fprintf(stderr, "radiance: laguna: expert widths %lld / %lld are not usable\n",
                     (long long)moe_ff_all, (long long)shared_ff_all);
        return RAD_E_FORMAT;
    }

    const int world = g.world > 0 ? g.world : 1;
    if (world > 8 || (world & (world - 1))) {
        std::fprintf(stderr, "radiance: laguna: TP %d is not served; use 1, 2, 4 or 8 ranks\n", world);
        return RAD_E_UNSUPPORTED;
    }
    for (int64_t h : heads)
        if (h % world || h < world || g.n_head_kv_all % world || g.n_ff_all % world ||
            meta->n_expert % world || moe_ff_all % world || shared_ff_all % world ||
            (iqr && (moe_ff_all % RAD_SCALE_GROUP || (shared_ff_all / world) % RAD_SCALE_GROUP))) {
            std::fprintf(stderr, "radiance: laguna: heads/FFN/experts do not divide over TP %d\n", world);
            return RAD_E_UNSUPPORTED;
        }

    if (rad_meta_geti(meta, "num_attention_heads", 0) != 48 ||
        std::strcmp(rad_meta_gets(meta, "rope_parameters.full_attention.rope_type", "yarn"), "yarn")) {
        std::fprintf(stderr, "radiance: laguna: expected the 48-head Laguna S 2.1 config with a "
                             "YaRN full-attention section\n");
        return RAD_E_UNSUPPORTED;
    }

    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_FULL;
    kd.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
    kd.n_head_kv = g.n_head_kv_all / world;
    kd.head_dim = g.head_dim;
    m.kv = rad_decl_kv_group(b, m.nm.f("kv_attn"), &kd);
    if (!m.kv) return RAD_E_INVAL;
    /* Sliding layers keep only the last sliding_window positions, so they get their own
     * RAD_KV_WINDOW group (as gptoss does) instead of full-length pages in kv_attn: the
     * worst-case KV reservation drops from 48 full layers to 12 (~4x). */
    RadKVGroupDecl kw = kd;
    kw.kind = RAD_KV_WINDOW;
    kw.window = rad_meta_geti(meta, "sliding_window", 512);
    m.kv_win = rad_decl_kv_group(b, m.nm.f("kv_win"), &kw);
    if (!m.kv_win) return RAD_E_INVAL;
    g.kv_dtype = rad_dtype_name(kd.dtype);

    const int64_t T = g.max_tok, E = g.n_embd;
    m.x = decl_b(b, m.nm.f("x"), RAD_BF16, {T, E});
    m.h = decl_b(b, m.nm.f("h"), RAD_BF16, {T, E});
    m.hout = decl_b(b, m.nm.f("h_out"), RAD_BF16, {g.max_logit_rows, E});
    m.logits = decl_b(b, m.nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    if (!m.x || !m.h || !m.hout || !m.logits) return RAD_E_INVAL;
    if (iqr) {
        /* The MoE norm's rotated int8 pair, written beside the bf16 plane the attention and the
         * shared expert read. */
        m.hq8 = decl_b(b, m.nm.f("h.q8"), RAD_I8, {T, E});
        m.hs8 = decl_b(b, m.nm.f("h.s8"), RAD_F32, {T, E / RAD_SCALE_GROUP});
        if (!m.hq8 || !m.hs8) return RAD_E_INVAL;
    }
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    auto weight = [&](const char* name, const char* src, uint32_t dt,
                      std::initializer_list<int64_t> shape, RadWeightGroup group,
                      int access = RAD_ACCESS_PER_TOKEN, int shard = RAD_SHARD_NONE) -> rad_weight {
        if (map_copy(b, name, src) != RAD_OK) return 0;
        return decl_w(b, name, dt, shape, access, shard, group);
    };
    m.tok = weight(m.nm.f("token_embd.weight"), m.nm.ckpt("model.embed_tokens.weight"), RAD_BF16,
                   {g.n_vocab, E}, grp_model(), RAD_ACCESS_VOCAB, RAD_SHARD_ROW);
    m.head = weight(m.nm.f("output.weight"), m.nm.ckpt("lm_head.weight"), RAD_BF16,
                    {g.n_vocab, E}, grp_model(), RAD_ACCESS_VOCAB, RAD_SHARD_ROW);
    m.norm = weight(m.nm.f("output_norm.weight"), m.nm.ckpt("model.norm.weight"), RAD_F32,
                    {E}, grp_model());
    if (!m.tok || !m.head || !m.norm) return RAD_E_INVAL;
    if (world > 1 && g.n_vocab_all % world) {
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.tok, g.vocab_off, g.vocab_off + g.n_vocab));
        RAD_ARCH_TRY(rad_weight_shard_span(b, m.head, g.vocab_off, g.vocab_off + g.n_vocab));
    }

    auto norm = [&](rad_weight w, rad_buf x, rad_buf y, int64_t n, int64_t rows) {
        return rw(b, RAD_OP(b, "rmsnorm", RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n),
            RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16")),
            RAD_WEIGHTS(w)), {x}, {y});
    };
    auto gemm = [&](int64_t N, int64_t K, rad_weight w, rad_buf x, rad_buf y) {
        return rw(b, RAD_OP(b, "gemm_nt", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("N", N),
            RAD_INT("K", K), RAD_STR("dtype", "bf16")), RAD_WEIGHTS(w)), {x}, {y});
    };
    auto add = [&]() {
        return rw(b, RAD_OP(b, "add", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
            RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.x, m.h}, {m.x});
    };
    auto reduce = [&](rad_buf x) {
        return world > 1 ? decl_all_reduce_exact(b, g, x, E, T, "bf16") : (rad_op)0;
    };
    m.embed = rw(b, RAD_OP(b, "embed_lookup", RAD_PARAMS(RAD_RANGE("M", 1, T),
        RAD_INT("n_embd", E), RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
        RAD_INT("vocab_offset", g.vocab_off)), RAD_WEIGHTS(m.tok)), {}, {m.x});
    /* The embedding table is sharded by vocabulary row: a rank only contributes the rows it
     * holds (the lookup yields zero for the rest), so the summed embedding needs one all-reduce
     * or each rank's residual stream starts from a different, half-empty embedding. */
    m.embed_ar = reduce(m.x);
    m.final_norm = norm(m.norm, m.x, m.h, E, T);
    m.gather = rw(b, RAD_OP(b, "gather_rows", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
        RAD_INT("n", E), RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.h}, {m.hout});
    m.logits_op = rw(b, RAD_OP(b, "logits_gemm", RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
        RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", E), RAD_STR("dtype", "bf16")),
        RAD_WEIGHTS(m.head)), {m.hout}, {m.logits});
    if (!m.embed || !m.final_norm || !m.gather || !m.logits_op) return RAD_E_INVAL;

    /* MoeQ's wire is shared by every routed layer; all of it is per-token or per-slot, never
     * dependent on a layer's query-head count. */
    const int64_t k = meta->n_expert_used, ne_rank = meta->n_expert / world;
    const int64_t ns_rank = shared_ff_all / world;
    m.mw.x = m.x;
    m.mw.h.x = m.h;
    if (iqr) {
        m.mw.h.q8 = m.hq8;
        m.mw.h.s8 = m.hs8;
        m.mw.h.q8_fed = true;
        m.mw.h.q8_rot = true;
        m.mw.h.group = RAD_SCALE_GROUP;
        m.mw.h.g8 = RAD_SCALE_GROUP;
    }
    m.mw.logits = decl_b(b, m.nm.f("moe_logits"), RAD_F32, {T, meta->n_expert});
    m.mw.ids = decl_b(b, m.nm.f("moe_ids"), RAD_I32, {T, k});
    m.mw.ew = decl_b(b, m.nm.f("moe_w"), RAD_F32, {T, k});
    m.mw.sorted = decl_b(b, m.nm.f("moe_sorted"), RAD_I32, {T * k});
    m.mw.eoff = decl_b(b, m.nm.f("moe_eoff"), RAD_I32, {ne_rank + 1});
    m.mw.ecnt = decl_b(b, m.nm.f("moe_ecnt"), RAD_I32, {ne_rank});
    m.mw.egu = decl_b(b, m.nm.f("moe_egu"), RAD_BF16, {T * k, 2 * moe_ff_all});
    m.mw.eff.x = decl_b(b, m.nm.f("moe_eff"), RAD_BF16, {T * k, moe_ff_all});
    if (iqr) {
        m.mw.eff.q8 = decl_b(b, m.nm.f("moe_eff.q8"), RAD_I8, {T * k, moe_ff_all});
        m.mw.eff.s8 = decl_b(b, m.nm.f("moe_eff.s8"), RAD_F32, {T * k, moe_ff_all / RAD_SCALE_GROUP});
        m.mw.eff.q8_fed = true;
        m.mw.eff.q8_rot = true;
        m.mw.eff.group = RAD_SCALE_GROUP;
        m.mw.eff.g8 = RAD_SCALE_GROUP;
        if (!m.mw.eff.q8 || !m.mw.eff.s8) return RAD_E_INVAL;
    }
    m.mw.edn = decl_b(b, m.nm.f("moe_edn"), RAD_BF16, {T * k, E});
    m.mw.moe = decl_b(b, m.nm.f("moe_out"), RAD_BF16, {T, E});
    m.mw.sgu = decl_b(b, m.nm.f("moe_sgu"), RAD_BF16, {T, 2 * ns_rank});
    m.mw.sff.x = decl_b(b, m.nm.f("moe_sff"), RAD_BF16, {T, ns_rank});
    if (iqr) {
        m.mw.sff.q8 = decl_b(b, m.nm.f("moe_sff.q8"), RAD_I8, {T, ns_rank});
        m.mw.sff.s8 = decl_b(b, m.nm.f("moe_sff.s8"), RAD_F32, {T, ns_rank / RAD_SCALE_GROUP});
        m.mw.sff.q8_fed = true;
        m.mw.sff.q8_rot = true;
        m.mw.sff.group = RAD_SCALE_GROUP;
        m.mw.sff.g8 = RAD_SCALE_GROUP;
        if (!m.mw.sff.q8 || !m.mw.sff.s8) return RAD_E_INVAL;
    }
    m.mw.sout = decl_b(b, m.nm.f("moe_sout"), RAD_BF16, {T, E});
    m.mw.sgate = decl_b(b, m.nm.f("moe_sgate"), RAD_BF16, {T, 1});
    if (!m.mw.logits || !m.mw.ids || !m.mw.ew || !m.mw.sorted || !m.mw.eoff || !m.mw.ecnt ||
        !m.mw.egu || !m.mw.eff.x || !m.mw.edn || !m.mw.moe || !m.mw.sgu || !m.mw.sff.x ||
        !m.mw.sout || !m.mw.sgate) return RAD_E_INVAL;

    MoeQ::Config mc{};
    mc.n_expert = ne_rank;
    mc.n_expert_all = meta->n_expert;
    mc.expert_base = g.rank * ne_rank;
    mc.top_k = k;
    mc.n_ff_exp = moe_ff_all;
    mc.n_ff_shared = ns_rank;
    if (world > 1) {
        mc.shared_lo = g.rank * ns_rank;
        mc.shared_hi = mc.shared_lo + ns_rank;
    }
    mc.norm_topk = 1;
    /* GPTQ calibration tap (MoeQ::Config::calib), on when the output directory is set. */
    mc.calib = calib_dir() != nullptr ? 1 : 0;
    mc.sigmoid_router = 1;
    mc.route_scale = rad_meta_getf(meta, "moe_routed_scaling_factor", 1.0);
    mc.shared_ungated = 1;
    mc.shared_fp32_combine = 1;
    mc.router_fuse = 0;
    if (iqr) {
        mc.expert_iqr = 1;
        mc.expert_rot = 1;
        MoeQ::Src ps{};
        ps.cfg = mc;
        ps.norm = m.nm.ckpt("model.layers.1.post_attention_layernorm.weight");
        ps.router = m.nm.ckpt("model.layers.1.mlp.gate.weight");
        ps.router_bias = m.nm.ckpt("model.layers.1.mlp.experts.e_score_correction_bias");
        ps.experts = m.nm.ckpt("model.layers.1.mlp.experts");
        ps.shared = m.nm.ckpt("model.layers.1.mlp.shared_expert");
        RAD_ARCH_TRY(MoeQ::probe(b, m.nm, 1, ps, &mc));
        /* The w8a8_fwht128 container serves both rotated computed trellis (expert_iqr, format 11)
         * and rotated plain int8 codes (expert_i8, format 10, IQ8R) against rotated int8 activations. */
        if (!mc.expert_iqr && !mc.expert_i8) {
            std::fprintf(stderr, "radiance: laguna: this is an IQR-expert container, but the "
                                 "recipe left the routed experts at %s\n",
                         mc.expert_bf16 ? "bf16" : "another format");
            return RAD_E_DTYPE;
        }
    } else {
        mc.expert_bf16 = 1;
    }

    m.layers.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& a = m.layers[(size_t)l];
        a.local = types[(size_t)l] == "sliding_attention";
        if (!a.local && types[(size_t)l] != "full_attention") {
            std::fprintf(stderr, "radiance: laguna: layer %lld has unknown type '%s'\n",
                         (long long)l, types[(size_t)l].c_str());
            return RAD_E_UNSUPPORTED;
        }
        a.moe = l != 0;
        const int64_t h_all = heads[(size_t)l];
        a.heads = h_all / world;
        a.kvh = g.n_head_kv_all / world;
        a.qdim = a.heads * g.head_dim;
        a.kvdim = a.kvh * g.head_dim;
        a.lg = g;
        a.lg.n_head_all = h_all;
        a.lg.n_head = a.heads;
        a.lg.n_head_kv_all = g.n_head_kv_all;
        a.lg.n_head_kv = a.kvh;
        a.lg.n_ff = g.n_ff_all / world;
        a.lg.world = world;
        a.lg.rank = g.rank;

        const char* kind = a.local ? "sliding_attention" : "full_attention";
        a.lg.theta = (float)rad_meta_getf(meta,
            m.nm.f("rope_parameters.%s.rope_theta", kind), a.local ? 10000.0 : 500000.0);
        const double pf = rad_meta_getf(meta,
            m.nm.f("rope_parameters.%s.partial_rotary_factor", kind), 1.0);
        const double rwid = g.head_dim * pf;
        if (!std::isfinite(pf) || pf <= 0.0 || pf > 1.0 || rwid != std::floor(rwid) ||
            (int64_t)rwid % 2) {
            std::fprintf(stderr, "radiance: laguna: layer %lld has an invalid %s rotary factor\n",
                         (long long)l, kind);
            return RAD_E_INVAL;
        }
        a.rot = (int64_t)rwid;
        RAD_ARCH_TRY(yarn_nested(a.lg, meta, m.nm.f("rope_parameters.%s.", kind), a.rot));

        auto lw = [&](const char* name, const char* src, uint32_t dt,
                      std::initializer_list<int64_t> shape, int shard = RAD_SHARD_NONE) {
            return weight(m.nm.f("blk.%lld.%s", (long long)l, name), src, dt, shape,
                          grp_layer((int)l), RAD_ACCESS_PER_TOKEN, shard);
        };
        auto src = [&](const char* suffix) {
            return m.nm.ckpt("model.layers.%lld.%s", (long long)l, suffix);
        };
        a.an = lw("attn_norm.weight", src("input_layernorm.weight"), RAD_F32, {E});
        /* MoeQ declares the routed layers' post-attention norm itself; only the dense layer 0
         * needs one declared here. */
        a.q  = lw("attn_q.weight", src("self_attn.q_proj.weight"), RAD_BF16, {a.qdim, E}, RAD_SHARD_ROW);
        a.k  = lw("attn_k.weight", src("self_attn.k_proj.weight"), RAD_BF16, {a.kvdim, E}, RAD_SHARD_ROW);
        a.v  = lw("attn_v.weight", src("self_attn.v_proj.weight"), RAD_BF16, {a.kvdim, E}, RAD_SHARD_ROW);
        a.gate = lw("attn_gate.weight", src("self_attn.g_proj.weight"), RAD_BF16, {a.heads, E}, RAD_SHARD_ROW);
        a.o  = lw("attn_output.weight", src("self_attn.o_proj.weight"), RAD_BF16, {E, a.qdim}, RAD_SHARD_COL);
        a.qn = lw("attn_q_norm.weight", src("self_attn.q_norm.weight"), RAD_F32, {g.head_dim});
        a.kn = lw("attn_k_norm.weight", src("self_attn.k_norm.weight"), RAD_F32, {g.head_dim});
        if (!a.an || !a.q || !a.k || !a.v || !a.gate || !a.o || !a.qn || !a.kn)
            return RAD_E_INVAL;

        a.qb = decl_b(b, m.nm.f("blk.%lld.q", (long long)l), RAD_BF16, {T, a.qdim});
        a.kb = decl_b(b, m.nm.f("blk.%lld.k", (long long)l), RAD_BF16, {T, a.kvdim});
        a.vb = decl_b(b, m.nm.f("blk.%lld.v", (long long)l), RAD_BF16, {T, a.kvdim});
        a.attn = decl_b(b, m.nm.f("blk.%lld.attn", (long long)l), RAD_BF16, {T, a.qdim});
        a.gatebuf = decl_b(b, m.nm.f("blk.%lld.attn_gate", (long long)l), RAD_BF16, {T, a.heads});
        if (!a.qb || !a.kb || !a.vb || !a.attn || !a.gatebuf) return RAD_E_INVAL;

        a.kv = a.local ? m.kv_win : m.kv;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, a.kv));
        a.anorm = norm(a.an, m.x, m.h, E, T);
        a.qp = gemm(a.qdim, E, a.q, m.h, a.qb);
        a.kp = gemm(a.kvdim, E, a.k, m.h, a.kb);
        a.vp = gemm(a.kvdim, E, a.v, m.h, a.vb);
        a.gp = gemm(a.heads, E, a.gate, m.h, a.gatebuf);
        a.qnorm = norm(a.qn, a.qb, a.qb, g.head_dim, T * a.heads);
        a.knorm = norm(a.kn, a.kb, a.kb, g.head_dim, T * a.kvh);
        a.rq = rw(b, decl_rope(b, a.lg, T, g.head_dim, a.heads, 0, a.rot, "neox"), {a.qb}, {a.qb});
        a.rk = rw(b, decl_rope(b, a.lg, T, g.head_dim, a.kvh, 0, a.rot, "neox"), {a.kb}, {a.kb});
        a.attnop = rw(b, rad_decl_op(b, "attn_paged",
            RAD_PARAMS(RAD_RANGE("q_len", 1, T), RAD_INT("head_dim", g.head_dim),
                RAD_INT("gqa", a.lg.gqa()), RAD_INT("causal", 1),
                RAD_INT("window", a.local ? (int64_t)rad_meta_geti(meta, "sliding_window", 512) : 0),
                RAD_INT("n_head", a.heads), RAD_INT("block_size", RAD_KV_BLOCK),
                RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                RAD_STR("q_dtype", "bf16"), RAD_STR("kv_dtype", g.kv_dtype)), RAD_NOWEIGHTS),
            {a.qb}, {a.attn});
        a.store = rw(b, RAD_OP(b, "kv_store", RAD_PARAMS(RAD_RANGE("M", 1, T),
            RAD_INT("head_dim", g.head_dim), RAD_INT("n_head_kv", a.kvh),
            RAD_INT("block_size", rad_kv_block_size(b, a.kv)), RAD_STR("kv_dtype", g.kv_dtype)),
            RAD_NOWEIGHTS), {a.kb, a.vb}, {});
        a.gatemul = rw(b, RAD_OP(b, "scale_rows", RAD_PARAMS(RAD_RANGE("M", 1, T * a.heads),
            RAD_INT("n", g.head_dim), RAD_STR("act", "softplus"), RAD_STR("dtype", "bf16")),
            RAD_NOWEIGHTS), {a.attn, a.gatebuf}, {a.attn});
        a.op = gemm(E, a.qdim, a.o, a.attn, m.h);
        a.reduce_attn = reduce(m.h);
        a.add_attn = add();
        if (!a.anorm || !a.qp || !a.kp || !a.vp || !a.gp || !a.qnorm || !a.knorm || !a.rq ||
            !a.rk || !a.store || !a.attnop || !a.gatemul || !a.op ||
            (world > 1 && !a.reduce_attn) || !a.add_attn) return RAD_E_INVAL;

        if (!a.moe) {
            const int64_t F = g.n_ff_all / world;
            const char* gu = m.nm.f("blk.%lld.ffn_gate_up.weight", (long long)l);
            RAD_ARCH_TRY(map_concat(b, gu, {src("mlp.gate_proj.weight"), src("mlp.up_proj.weight")}));
            a.fn = lw("ffn_norm.weight", src("post_attention_layernorm.weight"), RAD_F32, {E});
            a.gu = decl_w(b, gu, RAD_BF16, {2 * F, E}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                          grp_layer((int)l), 0, {F, F});
            a.down = lw("ffn_down.weight", src("mlp.down_proj.weight"), RAD_BF16, {E, F}, RAD_SHARD_COL);
            if (!a.fn || !a.gu || !a.down) return RAD_E_INVAL;
            a.gubuf = decl_b(b, m.nm.f("blk.%lld.gu", (long long)l), RAD_BF16, {T, 2 * F});
            a.ffbuf = decl_b(b, m.nm.f("blk.%lld.ff", (long long)l), RAD_BF16, {T, F});
            a.fnorm = norm(a.fn, m.x, m.h, E, T);
            a.gup = gemm(2 * F, E, a.gu, m.h, a.gubuf);
            a.act = rw(b, RAD_OP(b, "silu_mul", RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", F),
                RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {a.gubuf}, {a.ffbuf});
            a.dp = gemm(E, F, a.down, a.ffbuf, m.h);
            if (!a.gubuf || !a.ffbuf || !a.fnorm || !a.gup || !a.act || !a.dp) return RAD_E_INVAL;
            a.reduce_ffn = reduce(m.h);
            a.add_ffn = add();
            if (world > 1 && !a.reduce_ffn) return RAD_E_UNSUPPORTED;
        } else {
            MoeQ::Src ms{};
            ms.cfg = mc;
            ms.norm = src("post_attention_layernorm.weight");
            ms.router = src("mlp.gate.weight");
            ms.router_bias = src("mlp.experts.e_score_correction_bias");
            ms.experts = src("mlp.experts");
            ms.shared = src("mlp.shared_expert");
            RAD_ARCH_TRY(a.mlp.declare(b, m.nm, g, (int)l, m.mw, ms, false, true, kArNone,
                                       world > 1));
        }
        rad_note(b, "laguna layer %lld: %s, %lld query / %lld KV heads x %lld, rot %lld%s",
                 (long long)l, a.moe ? "MoE" : "dense", (long long)a.heads, (long long)a.kvh,
                 (long long)g.head_dim, (long long)a.rot, a.local ? ", swa 512" : "");
    }

    /* ---- Laguna's DFlash drafter, when the container carries one and this serve speculates. */
    const char* draft_arch = rad_meta_gets(meta, "draft.architectures", "");
    if (draft_arch[0] && dflash_kind(meta) != 1) {
        std::fprintf(stderr, "radiance: laguna: the container carries a '%s' drafter; this plugin "
                             "serves DFlash v1 only\n", draft_arch);
        return RAD_E_UNSUPPORTED;
    }
    if (dflash_kind(meta) == 1 && rad_ctx_draft_head(ctx)) {
        const long long trained = dflash_block(meta);
        if (trained < 2 || trained > 64) {
            std::fprintf(stderr, "radiance: laguna: the DFlash checkpoint states no usable "
                                 "block_size (%lld)\n", trained);
            return RAD_E_FORMAT;
        }
        if (ctx->max_spec + 1 > trained) {
            std::fprintf(stderr, "radiance: laguna: the DFlash drafter was trained at block %lld "
                                 "and this serve asks for %d drafts; use --max-spec at most %lld\n",
                         trained, ctx->max_spec, trained - 1);
            return RAD_E_UNSUPPORTED;
        }
        m.taps.read(meta, g.n_layer);
        if (m.taps.n <= 0) {
            std::fprintf(stderr, "radiance: laguna: the DFlash drafter names no target layer this "
                                 "model has\n");
            return RAD_E_FORMAT;
        }
        /* PERSIST: the tap buffer is written across the trunk pass and read by the draft pass
         * afterwards; a transient slot is recycled by trunk scratch between tap writes. */
        RAD_ARCH_TRY(m.taps.declare(b, m.nm, g, T, m.x, RAD_BF16, RAD_BF16, RAD_BUF_PERSIST));
        Geom dg{};
        RAD_ARCH_TRY(drafter_geom(dg, g, meta, "Laguna DFlash"));
        if (dg.n_layer != 6 || dg.n_head_all != 72 || dg.n_head_kv_all != 8 ||
            dg.head_dim != 128 || dg.n_ff_all != 12288) {
            std::fprintf(stderr, "radiance: laguna: the drafter is %lld layers, %lld/%lld heads "
                                 "x %lld, ffn %lld; Laguna S 2.1's DFlash is 6 layers, 72/8 x "
                                 "128, ffn 12288\n", (long long)dg.n_layer,
                         (long long)dg.n_head_all, (long long)dg.n_head_kv_all,
                         (long long)dg.head_dim, (long long)dg.n_ff_all);
            return RAD_E_UNSUPPORTED;
        }
        Dflash1::Config dc{};
        dc.n_taps       = m.taps.n;
        dc.block        = ctx->max_spec + 1;
        dc.window       = rad_meta_geti(meta, "draft.sliding_window", 512);
        dc.causal       = 1;
        dc.qk_norm      = 1;
        dc.gate         = 1;
        dc.gate_act     = "softplus";
        dc.ctx_layer_norm = 1;
        dc.fused_qkv    = 1;
        dc.shard_layers = 1;
        dc.tap_norm     = 1;
        dc.tap_norm_name = "aux_hidden_norms";
        dc.head         = Dflash1::HEAD_F32_LOGITS;
        dc.escale       = 1.0;
        dc.name_prefix  = "draft";
        for (int64_t i = 0; i < dg.n_layer; ++i) dc.full[i] = 0;
        RAD_ARCH_TRY(drafter_kv_group(b, m.nm, ctx, dg, dc.window, (int)g.n_layer, &m.kv_draft));
        RAD_ARCH_TRY(m.df.declare_core(b, m.nm, dg, dc, (int)g.n_layer, m.kv_draft, m.tok,
                                       "draft", m.head, nullptr, nullptr, nullptr, m.taps.src));
        RAD_ARCH_TRY(dflash_decl_drafter(b, "draft", ctx->max_spec, dc.block, m.df.w.tokens,
                                         dc.steps(), 0,
                                         (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id",
                                                                rad_meta_geti(meta, "draft.mask_token_id", -1)),
                                         "radiance: laguna"));
        m.have_df = true;
        rad_note(b, "the Laguna DFlash drafter is declared: %lld layers, %lld/%lld heads x %lld, "
                    "block %lld (%lld drafts), reading %d trunk tap(s)",
                 (long long)dg.n_layer, (long long)dg.n_head_all, (long long)dg.n_head_kv_all,
                 (long long)dg.head_dim, (long long)dc.block, (long long)dc.steps(),
                 m.taps.n);
    }
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = models[rad_slot(c)];
    if (batch->draft_pass != 0) {
        if (!m.have_df) {
            rad_step_fail(c, "the batch asks for a drafter pass and no DFlash drafter is declared");
            return;
        }
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }
    const int64_t T = batch->n_tok;
    const RadOperand pos = praw(batch->positions, RAD_I32, T);
    RAD_ISSUE(c, m.embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.tok), brows(m.x, T));
    if (m.embed_ar) RAD_ISSUE_N(c, m.embed_ar, T * m.g.n_embd, brows(m.x, T), RAD_NONE);
    for (size_t i = 0; i < m.layers.size(); ++i) {
        Layer& a = m.layers[i];
        const RadKVGroupBatch* kvb = kv_batch(batch, a.kv);
        const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
        const int32_t* table = kvb ? kvb->block_table : nullptr;
        const int32_t* used = kvb ? kvb->seqused : nullptr;
        RAD_ISSUE(c, a.anorm, brows(m.x, T), RAD_W(a.an), brows(m.h, T));
        RAD_ISSUE(c, a.qp, brows(m.h, T), RAD_W(a.q), brows(a.qb, T));
        RAD_ISSUE(c, a.kp, brows(m.h, T), RAD_W(a.k), brows(a.kb, T));
        RAD_ISSUE(c, a.vp, brows(m.h, T), RAD_W(a.v), brows(a.vb, T));
        RAD_ISSUE(c, a.gp, brows(m.h, T), RAD_W(a.gate), brows(a.gatebuf, T));
        RAD_ISSUE_N(c, a.qnorm, T * a.heads, brows(a.qb, T), RAD_W(a.qn), brows(a.qb, T));
        RAD_ISSUE_N(c, a.knorm, T * a.kvh, brows(a.kb, T), RAD_W(a.kn), brows(a.kb, T));
        RAD_ISSUE(c, a.rq, brows(a.qb, T), pos);
        RAD_ISSUE(c, a.rk, brows(a.kb, T), pos);
        RAD_ISSUE(c, a.store, brows(a.kb, T), brows(a.vb, T), praw(slot, RAD_I32, T),
                  kv_cache(a.kv, (int)i));
        RAD_ISSUE_N(c, a.attnop, batch->max_q_len, brows(a.qb, T), kv_cache(a.kv, (int)i),
            praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
            praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
            praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1), brows(a.attn, T));
        const RadOperand heads = RAD_P_T2(rad_buf_ptr(c, a.attn), RAD_BF16, T * a.heads,
                                          m.g.head_dim);
        const RadOperand gates = RAD_P_T2(rad_buf_ptr(c, a.gatebuf), RAD_BF16, T * a.heads, 1);
        RAD_ISSUE_N(c, a.gatemul, T * a.heads, heads, gates, RAD_NONE, heads);
        RAD_ISSUE(c, a.op, brows(a.attn, T), RAD_W(a.o), brows(m.h, T));
        if (a.reduce_attn) RAD_ISSUE_N(c, a.reduce_attn, T * m.g.n_embd, brows(m.h, T), RAD_NONE);
        RAD_ISSUE(c, a.add_attn, brows(m.x, T), brows(m.h, T), brows(m.x, T));
        if (!a.moe) {
            RAD_ISSUE(c, a.fnorm, brows(m.x, T), RAD_W(a.fn), brows(m.h, T));
            RAD_ISSUE(c, a.gup, brows(m.h, T), RAD_W(a.gu), brows(a.gubuf, T));
            RAD_ISSUE(c, a.act, brows(a.gubuf, T), brows(a.ffbuf, T));
            RAD_ISSUE(c, a.dp, brows(a.ffbuf, T), RAD_W(a.down), brows(m.h, T));
            if (a.reduce_ffn) RAD_ISSUE_N(c, a.reduce_ffn, T * m.g.n_embd, brows(m.h, T), RAD_NONE);
            RAD_ISSUE(c, a.add_ffn, brows(m.x, T), brows(m.h, T), brows(m.x, T));
        } else {
            a.mlp.step(c, batch);
        }
        m.taps.step(c, m.x, T, (int64_t)i, m.g.n_embd);
    }
    RAD_ISSUE(c, m.final_norm, brows(m.x, T), RAD_W(m.norm), brows(m.h, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.h, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.hout, batch->n_out));
        RAD_ISSUE_N(c, m.logits_op, batch->n_out, brows(m.hout, batch->n_out), RAD_W(m.head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
    out->draft_depth_fixed = 0;
    if (dflash_kind(meta) == 1) {
        const long long bs = dflash_block(meta);
        if (bs > 1) {
            out->draft_depth = (int)(bs - 1);
            out->draft_depth_fixed = 0;   /* a shorter block is valid */
            out->chain_pays = 1;
        }
    }
    return RAD_OK;
}

}  /* namespace laguna */

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(laguna)
/* BF16, and the first IQR form: the routed experts are the rotated four-bit computed trellis
 * (IQR-V4), while the trunk, shared expert and head stay BF16. */
RAD_ARCH_PLUGIN_CLAIMS_NAMED(laguna, "laguna", "0.1.0",
    "Poolside Laguna S 2.1: hybrid global/SWA attention, per-head softplus gate, sigmoid top-10 "
    "over 256 experts plus a shared expert; BF16 or IQR-V4 routed experts",
    { "laguna", "",              0, 0 },
    { "laguna", "w8a8_fwht128",  0, 0 })
#endif
