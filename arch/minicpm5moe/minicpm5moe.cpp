/* minicpm5moe -- MiniCPM5-15B-A2.5B: dense prefix + sigmoid MoE + gated attn (no QK norm) + DSpark. */
#include <arch/rad_arch.h>
#include <arch/rad_block_attn_gated_q.h>
#include <arch/rad_block_dflash1.h>
#include <arch/rad_block_mlp_q.h>
#include <arch/rad_block_moe_q.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace minicpm5moe {
using namespace rad::arch;

struct Layer {
    bool       dense = false;
    AttnGatedQ attn{};
    MlpQ       dense_mlp{};
    MoeQ       moe{};
};

struct Model {
    Names   nm{};
    Geom    g{};
    int64_t first_dense = 1;
    int64_t n_expert_all = 0;
    int64_t top_k = 0;
    int64_t n_ff_expert = 0;
    int64_t n_ff_shared = 0;
    int64_t norm_topk = 1;
    double  route_scale = 3.66;

    bool    trunk_rot = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;

    rad_kvgroup kv = 0;
    rad_buf x = 0, qg = 0, k = 0, v = 0, q = 0, gate = 0;
    ActQ    h{}, hr{}, attn{};
    rad_buf dense_gate_up = 0;
    ActQ    dense_ffn{};
    MoeQ::Wire mw{};
    rad_buf h_out = 0, logits = 0, b_rope_cs = 0;

    rad_weight token = 0, final_norm = 0, lm_head = 0;
    rad_op embed = 0, embed_ar = 0, shared_one = 0, op_rope_cs = 0,
           final_rms = 0, gather = 0, logits_op = 0;
    std::vector<Layer> layers;

    static constexpr int MAX_TAPS = Dspark::MAX_TAPS;
    int n_taps = 0;
    int tap_layer[MAX_TAPS] = {};
    rad_buf b_dfsrc = 0;
    rad_op op_tap = 0;
    rad_kvgroup kv_draft = 0;
    Dspark::Wire dsw{};
    Dspark ds{};
    bool have_ds = false;
};

static Model g_model[MAX_SLOTS];
static thread_local Model g_probe_model;

static int check_model(const RadModelMeta* meta, const Geom& g, Model& m) {
    if (!meta_text_getb(meta, "use_gated_attention", true)) {
        fprintf(stderr, "radiance: minicpm5moe requires use_gated_attention=true\n");
        return RAD_E_UNSUPPORTED;
    }
    if (meta_text_getb(meta, "attention_bias", false)) {
        fprintf(stderr, "radiance: minicpm5moe does not support attention_bias=true\n");
        return RAD_E_UNSUPPORTED;
    }
    if (meta_text_getb(meta, "mlp_bias", false)) {
        fprintf(stderr, "radiance: minicpm5moe does not support mlp_bias=true\n");
        return RAD_E_UNSUPPORTED;
    }
    const int64_t n_group = meta_text_geti(meta, "n_group", 1);
    const int64_t topk_group = meta_text_geti(meta, "topk_group", 1);
    if (n_group != 1 || topk_group != 1) {
        fprintf(stderr, "radiance: minicpm5moe supports single-group routing (got n_group=%lld, "
                        "topk_group=%lld)\n",
                (long long)n_group, (long long)topk_group);
        return RAD_E_UNSUPPORTED;
    }

    m.first_dense = meta_text_geti(meta, "first_k_dense_replace", 1);
    if (m.first_dense < 0 || m.first_dense > g.n_layer) {
        fprintf(stderr, "radiance: minicpm5moe invalid first_k_dense_replace=%lld for %lld layers\n",
                (long long)m.first_dense, (long long)g.n_layer);
        return RAD_E_UNSUPPORTED;
    }
    if (m.first_dense > 0 && g.n_ff <= 0) {
        fprintf(stderr, "radiance: minicpm5moe requires intermediate_size > 0 for dense layers\n");
        return RAD_E_INVAL;
    }

    m.n_expert_all = meta_text_geti(meta, "n_routed_experts",
                                    meta_text_geti(meta, "num_experts", meta->n_expert));
    m.top_k = meta_text_geti(meta, "num_experts_per_tok", meta->n_expert_used);
    m.n_ff_expert = meta_text_geti(meta, "moe_intermediate_size", 0);
    const int64_t n_shared = meta_text_geti(meta, "n_shared_experts",
                                            meta_text_geti(meta, "num_shared_experts",
                                                           meta->n_expert_shared));
    m.n_ff_shared = n_shared > 0 ? m.n_ff_expert * n_shared : 0;
    m.norm_topk = meta_text_getb(meta, "norm_topk_prob", true) ? 1 : 0;
    m.route_scale = meta_text_getf(meta, "routed_scaling_factor", 3.66);

    if (m.first_dense < g.n_layer) {
        if (m.n_expert_all <= 0 || m.top_k <= 0 || m.top_k > m.n_expert_all ||
            m.n_ff_expert <= 0 || !std::isfinite(m.route_scale) || m.route_scale <= 0.0) {
            fprintf(stderr, "radiance: minicpm5moe invalid MoE config (experts=%lld, top_k=%lld, "
                            "moe_intermediate_size=%lld, routed_scaling_factor=%g)\n",
                    (long long)m.n_expert_all, (long long)m.top_k, (long long)m.n_ff_expert,
                    m.route_scale);
            return RAD_E_UNSUPPORTED;
        }
        if (m.n_expert_all % g.world != 0) {
            fprintf(stderr, "radiance: minicpm5moe n_routed_experts=%lld is not divisible by "
                            "tp=%d\n",
                    (long long)m.n_expert_all, g.world);
            return RAD_E_SHAPE;
        }
    }
    return RAD_OK;
}

static int declare_dspark(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                          Model& m, int base_layer) {
    Names& nm = m.nm;
    Geom   dg{};
    RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "DSpark"));
    const int64_t d_hid = rad_meta_geti(meta, "draft.hidden_size", 0);
    if (d_hid > 0 && d_hid != dg.n_embd) {
        fprintf(stderr, "radiance: minicpm5moe: DSpark hidden_size %lld != target %lld\n",
                (long long)d_hid, (long long)dg.n_embd);
        return RAD_E_SHAPE;
    }

    Dspark::Config dc{};
    dc.sample_from_anchor = true;
    dc.n_taps = m.n_taps;
    dc.rank   = rad_meta_geti(meta, "draft.markov_rank", 0);
    dc.causal = rad_meta_geti(meta, "draft.is_causal", 0) ? 1 : 0;
    if (rad_meta_geti(meta, "draft.use_sliding_window", 0))
        dc.window = rad_meta_geti(meta, "draft.sliding_window", 0);
    dc.top_k  = rad_meta_geti(meta, "draft.markov_top_k", 16);
    if (dc.top_k < 1 || dc.top_k > 32) {
        fprintf(stderr, "radiance: minicpm5moe: draft.markov_top_k is %lld; must be in 1..32\n",
                (long long)dc.top_k);
        return RAD_E_UNSUPPORTED;
    }

    const long long trained = dflash_block(meta);
    if (trained < 2) {
        fprintf(stderr, "radiance: minicpm5moe: DSpark checkpoint declares no draft.block_size\n");
        return RAD_E_FORMAT;
    }
    if ((long long)ctx->max_spec != trained) {
        fprintf(stderr, "radiance: minicpm5moe: DSpark was trained at block_size %lld, and this "
                        "serve asks for %d\n", trained, ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    dc.block = trained;

    const char* mh = rad_meta_gets(meta, "draft.markov_head_type", "vanilla");
    if (dc.rank <= 0 || !mh || std::strcmp(mh, "vanilla") != 0) {
        fprintf(stderr, "radiance: minicpm5moe: unsupported DSpark markov head (rank=%lld type='%s')\n",
                (long long)dc.rank, mh ? mh : "(none)");
        return RAD_E_UNSUPPORTED;
    }
    if (dc.rank % 32 || dc.rank > 512) {
        fprintf(stderr, "radiance: minicpm5moe: DSpark markov_rank %lld must be a multiple of 32 <= 512\n",
                (long long)dc.rank);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(Dspark::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    auto dqcols = [dqg](int64_t n) { return (n + dqg - 1) / dqg; };

    RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, dc.window, base_layer, &m.kv_draft));

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    const int64_t sr   = dg.max_seqs * dc.steps();
    const int64_t spad = ((sr + 15) / 16) * 16;

    if (dc.act_i8 && (qd % dqg || dg.n_embd % dqg || dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: minicpm5moe: DSpark int8 scale group %lld does not divide "
                        "(hidden %lld, q %lld, ffn %lld)\n",
                (long long)dqg, (long long)dg.n_embd, (long long)qd, (long long)dg.n_ff);
        return RAD_E_UNSUPPORTED;
    }

    Dspark::Wire& dw = m.dsw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("ds_c"),       dg.act_dtype, {dg.max_tok, dg.n_embd});
    dw.ck      = decl_b(b, nm.f("ds_ck"),      dg.act_dtype, {dg.max_tok, kvd});
    dw.cv      = decl_b(b, nm.f("ds_cv"),      dg.act_dtype, {dg.max_tok, kvd});
    dw.srcq    = decl_b(b, nm.f("ds_srcq"),    dqt,          {dg.max_tok, dc.n_taps * dg.n_embd});
    dw.srcs    = decl_b(b, nm.f("ds_srcs"),    RAD_F32,      {dg.max_tok, dqcols(dc.n_taps * dg.n_embd)});
    dw.cq      = decl_b(b, nm.f("ds_cq"),      dqt,          {dg.max_tok, dg.n_embd});
    dw.cs      = decl_b(b, nm.f("ds_cs"),      RAD_F32,      {dg.max_tok, dqcols(dg.n_embd)});
    dw.x       = decl_b(b, nm.f("ds_x"),       dg.act_dtype, {qr, dg.n_embd});
    dw.h.x     = decl_b(b, nm.f("ds_h"),       dg.act_dtype, {qr, dg.n_embd});
    dw.h.q     = decl_b(b, nm.f("ds_h.q"),     dqt,          {qr, dg.n_embd});
    dw.h.s     = decl_b(b, nm.f("ds_h.s"),     RAD_F32,      {qr, dqcols(dg.n_embd)});
    dw.q       = decl_b(b, nm.f("ds_q"),       dg.act_dtype, {qr, qd});
    dw.k       = decl_b(b, nm.f("ds_k"),       dg.act_dtype, {qr, kvd});
    dw.v       = decl_b(b, nm.f("ds_v"),       dg.act_dtype, {qr, kvd});
    dw.attn.x  = decl_b(b, nm.f("ds_attn"),    dg.act_dtype, {qr, qd});
    dw.attn.q  = decl_b(b, nm.f("ds_attn.q"),  dqt,          {qr, qd});
    dw.attn.s  = decl_b(b, nm.f("ds_attn.s"),  RAD_F32,      {qr, dqcols(qd)});
    dw.gate_up = decl_b(b, nm.f("ds_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
    dw.ffn.x   = decl_b(b, nm.f("ds_ffn"),     dg.act_dtype, {qr, dg.n_ff});
    dw.ffn.q   = decl_b(b, nm.f("ds_ffn.q"),   dqt,          {qr, dg.n_ff});
    dw.ffn.s   = decl_b(b, nm.f("ds_ffn.s"),   RAD_F32,      {qr, dqcols(dg.n_ff)});
    dw.sel_h   = decl_b(b, nm.f("ds_selh"),    dg.act_dtype, {sr, dg.n_embd});
    dw.dq      = decl_b(b, nm.f("ds_dq"),      RAD_I8,       {sr, dg.n_embd});
    dw.ds      = decl_b(b, nm.f("ds_ds"),      RAD_F32,      {sr, 1});
    dw.dsum    = decl_b(b, nm.f("ds_dsum"),    RAD_F32,      {dg.n_embd / 128, spad});
    dw.dlog    = decl_b(b, nm.f("ds_dlog"),    dg.act_dtype, {sr, Dspark::head_rows(dg)});
    dw.cand    = decl_b(b, nm.f("dspark_cand"), RAD_I32,     {sr, dc.top_k});
    dw.unary   = decl_b(b, nm.f("ds_unary"),   RAD_F32,      {sr, dc.top_k});
    if (Dspark::head_sharded(dg)) {
        dw.dpair = decl_b(b, nm.f("ds_dpair"), RAD_F32,      {sr, dc.top_k, 2});
        dw.dgath = decl_b(b, nm.f("ds_dgath"), RAD_F32,      {sr, (int64_t)dg.world * dc.top_k, 2});
    }
    dw.tokens  = decl_b(b, nm.f("dspark_tokens"), RAD_I32,   {dg.max_seqs, dc.steps()});

    RAD_ARCH_TRY(m.ds.declare(b, nm, dg, dc, base_layer, m.kv_draft, m.token, "draft",
                              nm.ckpt("lm_head.weight"), nm.ckpt("model.embed_tokens.weight"),
                              dw));
    m.have_ds = true;

    RadDrafterDecl drf{};
    drf.name           = "dspark";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = dc.window;
    drf.mask_token     = (int32_t)rad_meta_geti(meta, "draft.mask_token_id", -1);
    if (drf.mask_token < 0)
        drf.mask_token = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id", -1);
    if (drf.mask_token < 0) {
        fprintf(stderr, "radiance: minicpm5moe: DSpark checkpoint declares no mask_token_id\n");
        return RAD_E_FORMAT;
    }
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));

    rad_note(b, "DSpark drafter: %lld layers at %d..%d, %lld/%lld heads x %lld, ffn %lld, "
                "%d tap(s), rank-%lld Markov top-%lld, %lld draft tokens",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dg.n_ff, m.n_taps, (long long)dc.rank, (long long)dc.top_k,
             (long long)dc.steps());
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) < 0 || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    Model& m = ctx->shape_probe ? g_probe_model : g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);

    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;
    Names& nm = m.nm;
    RAD_ARCH_TRY(check_model(meta, g, m));

    if (ctx->kv_dtype != RAD_DT_INVALID && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_I8) {
        fprintf(stderr, "radiance: minicpm5moe serves a bf16 or int8 KV cache, not %s\n",
                rad_dtype_name((uint32_t)ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(yarn_from(g, meta, "", g.head_dim));

    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_FULL;
    kd.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
    kd.n_head_kv = g.n_head_kv;
    kd.head_dim = g.head_dim;
    m.kv = rad_decl_kv_group(b, nm.f("kv_attn"), &kd);
    if (!m.kv) return RAD_E_INVAL;
    g.kv_dtype = rad_dtype_name(kd.dtype);

    const int64_t T = g.max_tok, qd = g.q_dim(), kvd = g.kv_dim();
    m.layers.resize((size_t)g.n_layer);

    /* Probe the trunk encoding before declaring any activation planes or blocks. */
    RAD_ARCH_TRY(m.layers[0].attn.qg.probe(b, nm, g, nm.f("blk.0.attn_qg"),
                                           { nm.ckpt("model.layers.0.self_attn.q_proj.weight") }));
    RadEncoding trunk_enc{};
    const bool trunk_known = weight_enc(b, nm.f("blk.0.attn_qg.weight"), &trunk_enc);
    const bool trunk_plain_bf16 = !trunk_known ||
        (rad_enc_is(&trunk_enc, "plain") && trunk_enc.n_planes == 1 &&
         trunk_enc.plane[0].dtype == RAD_BF16);
    m.trunk_rot = trunk_known && trunk_rotation(trunk_enc, &m.trunk_g8);
    g.w_bf16 = !m.trunk_rot && trunk_plain_bf16;

    MoeQ::Config mc{};
    const int64_t l_moe = m.first_dense;
    const bool has_moe = (l_moe < g.n_layer);
    if (has_moe) {
        const int64_t n_expert_local = m.n_expert_all / g.world;
        mc.n_expert_all = m.n_expert_all;
        mc.n_expert = n_expert_local;
        mc.expert_base = n_expert_local * g.rank;
        mc.probed_expert = mc.expert_base;
        mc.top_k = m.top_k;
        mc.n_ff_exp = m.n_ff_expert;
        mc.norm_topk = (int)m.norm_topk;
        mc.sigmoid_router = 1;
        mc.route_scale = m.route_scale;
        mc.shared_ungated = (m.n_ff_shared > 0) ? 1 : 0;
        mc.shared_fp32_combine = 0;
        mc.shared_one_external = (m.n_ff_shared > 0 && g.world == 1);
        mc.router_fuse = 1;
        mc.rows = std::min<int64_t>(T, 1024);
        if (m.n_ff_shared > 0) {
            block_slice_128(m.n_ff_shared, g.world, g.rank, &mc.shared_lo, &mc.shared_hi);
            mc.n_ff_shared = mc.shared_hi - mc.shared_lo;
        }
        MoeQ::Src probe_src{};
        probe_src.experts = nm.ckpt("model.layers.%lld.mlp.experts", (long long)l_moe);
        RAD_ARCH_TRY(MoeQ::probe(b, nm, (int)l_moe, probe_src, &mc));

        if (!mc.expert_bf16 && (m.n_ff_expert % RAD_SCALE_GROUP) != 0) {
            fprintf(stderr, "radiance: minicpm5moe moe_intermediate_size=%lld must be a multiple "
                            "of %d for quantised experts\n",
                    (long long)m.n_ff_expert, RAD_SCALE_GROUP);
            return RAD_E_SHAPE;
        }
        if (m.n_ff_shared > 0 && !g.w_bf16 && (m.n_ff_shared % RAD_SCALE_GROUP) != 0) {
            fprintf(stderr, "radiance: minicpm5moe shared expert width %lld must be a multiple "
                            "of %d for a quantised trunk\n",
                    (long long)m.n_ff_shared, RAD_SCALE_GROUP);
            return RAD_E_SHAPE;
        }

        if (m.trunk_rot && (mc.expert_bf16 || !mc.expert_rot)) {
            fprintf(stderr, "radiance: minicpm5moe: the trunk is rotated int8 and the routed "
                            "experts are %s; a rotated trunk's experts read its int8 codes and "
                            "must be stored rotated\n",
                    mc.expert_bf16 ? "plain bf16" : "unrotated");
            return RAD_E_UNSUPPORTED;
        }
        if (!m.trunk_rot && mc.expert_rot) {
            fprintf(stderr, "radiance: minicpm5moe: the routed experts are rotated and the trunk "
                            "is not; convert the trunk with a rotated recipe too\n");
            return RAD_E_UNSUPPORTED;
        }
    }

    const bool rot = m.trunk_rot;
    const int64_t g8 = m.trunk_g8;
    const bool h_fed = rot && rad_op_declared(b, "rmsnorm_had_quant_i8g") &&
                       (g.world != 2 || rad_op_declared(b, "ar_rmsnorm_had_quant_i8g"));

    m.x = decl_b(b, nm.f("x"), RAD_BF16, {T, g.n_embd});
    m.h.x = decl_b(b, nm.f("h"), RAD_BF16, {T, g.n_embd});
    RAD_ARCH_TRY(m.h.declare_qs(b, nm, g, "h", g.n_embd, 0, true, !h_fed,
                                rot ? g8 : (int64_t)RAD_SCALE_GROUP));
    if (rot) m.h.q8_fed = m.h.q8_rot = h_fed;
    if (rot && !h_fed) {
        RAD_ARCH_TRY(m.hr.declare_qs(b, nm, g, "moe_hr", g.n_embd, 0, true, false,
                                     RAD_SCALE_GROUP));
        m.hr.q8_fed = m.hr.q8_rot = true;
    }

    m.qg = decl_b(b, nm.f("attn_qg"), RAD_BF16, {T, g.n_head, 2 * g.head_dim});
    m.k = decl_b(b, nm.f("attn_k"), RAD_BF16, {T, kvd});
    m.v = decl_b(b, nm.f("attn_v"), RAD_BF16, {T, kvd});
    m.q = decl_b(b, nm.f("attn_q"), RAD_BF16, {T, qd});
    m.attn.x = decl_b(b, nm.f("attn_out"), RAD_BF16, {T, qd});
    int64_t attn_g8 = g8;
    if (rot) {
        LinearQ& ao = m.layers[0].attn.o;
        RAD_ARCH_TRY(ao.probe(b, nm, g, nm.f("blk.0.attn_output"),
                              { nm.ckpt("model.layers.0.self_attn.o_proj.weight") }));
        if (ao.probed_i8) attn_g8 = ao.probed_g8;
    }
    RAD_ARCH_TRY(m.attn.declare_qs(b, nm, g, "attn_out", qd, 0, true, !rot,
                                   rot ? attn_g8 : (int64_t)RAD_SCALE_GROUP));
    if (rot) m.attn.q8_fed = m.attn.q8_rot = true;
    if (g.w_bf16) m.gate = decl_b(b, nm.f("attn_gate"), RAD_BF16, {T, qd});

    if (m.first_dense > 0) {
        m.dense_gate_up = decl_b(b, nm.f("dense_gate_up"), RAD_BF16, {T, 2 * g.n_ff});
        m.dense_ffn.x = decl_b(b, nm.f("dense_ffn"), RAD_BF16, {T, g.n_ff});
        if (rot)
            RAD_ARCH_TRY(m.dense_ffn.declare_pair(b, nm, g, "dense_ffn", g.n_ff, 0, true, g8,
                                                  "gated_had_quant_i8g"));
        else
            RAD_ARCH_TRY(m.dense_ffn.declare_qs(b, nm, g, "dense_ffn", g.n_ff, 0, true));
    }

    if (has_moe) {
        const int64_t n_expert_local = mc.n_expert;
        const int64_t S = mc.rows * m.top_k;
        m.mw.x = m.x;
        m.mw.h = m.h;
        m.mw.hr = m.hr;
        m.mw.logits = decl_b(b, nm.f("moe_logits"), RAD_F32, {T, m.n_expert_all});
        m.mw.ids = decl_b(b, nm.f("moe_ids"), RAD_I32, {T, m.top_k});
        m.mw.ew = decl_b(b, nm.f("moe_weights"), RAD_F32, {T, m.top_k});
        m.mw.eoff = decl_b(b, nm.f("moe_offsets"), RAD_I32, {n_expert_local + 1});
        m.mw.ecnt = decl_b(b, nm.f("moe_counts"), RAD_I32, {n_expert_local}, RAD_BUF_PERSIST);
        m.mw.sorted = decl_b(b, nm.f("moe_sorted"), RAD_I32, {S});
        m.mw.egu = decl_b(b, nm.f("moe_gate_up"), RAD_BF16, {S, 2 * mc.n_ff_exp});
        m.mw.eff.x = decl_b(b, nm.f("moe_ffn"), RAD_BF16, {S, mc.n_ff_exp});
        if (rot) {
            RAD_ARCH_TRY(m.mw.eff.declare_qs(b, nm, g, "moe_ffn", mc.n_ff_exp, S, true, false,
                                             RAD_SCALE_GROUP));
            m.mw.eff.q8_fed = m.mw.eff.q8_rot = true;
        } else {
            RAD_ARCH_TRY(m.mw.eff.declare_qs(b, nm, g, "moe_ffn", mc.n_ff_exp, S, true));
        }
        m.mw.edn = decl_b(b, nm.f("moe_down"), RAD_BF16, {S, g.n_embd});
        if (m.n_ff_shared > 0) {
            if (mc.n_ff_shared > 0) {
                m.mw.sgu = decl_b(b, nm.f("shared_gate_up"), RAD_BF16, {T, 2 * mc.n_ff_shared});
                m.mw.sff.x = decl_b(b, nm.f("shared_ffn"), RAD_BF16, {T, mc.n_ff_shared});
                if (rot) {
                    LinearQ& sd = m.layers[(size_t)l_moe].moe.sh_down;
                    RAD_ARCH_TRY(sd.probe(b, nm, g,
                                          nm.f("blk.%lld.ffn_down_shexp", (long long)l_moe),
                                          { nm.ckpt("model.layers.%lld.mlp.shared_experts.down_proj.weight",
                                                    (long long)l_moe) }));
                    const int64_t sg = sd.probed_i8 ? sd.probed_g8 : g8;
                    RAD_ARCH_TRY(m.mw.sff.declare_pair(b, nm, g, "shared_ffn", mc.n_ff_shared, 0,
                                                       true, sg, "gated_had_quant_i8g"));
                } else {
                    RAD_ARCH_TRY(m.mw.sff.declare_qs(b, nm, g, "shared_ffn", mc.n_ff_shared, 0,
                                                     true));
                }
                m.mw.sout = decl_b(b, nm.f("shared_out"), RAD_BF16, {T, g.n_embd});
                m.mw.sgate = decl_b(b, nm.f("shared_one"), RAD_BF16, {T, 1});
                if (mc.shared_one_external) {
                    m.shared_one = rw(b, RAD_OP(b, "fill",
                                         RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", 1),
                                                    RAD_STR("dtype", g.dtype), RAD_F64("value", 1.0)),
                                         RAD_NOWEIGHTS), {}, {m.mw.sgate});
                    if (!m.shared_one) return RAD_E_INVAL;
                }
            }
        }
    }

    m.h_out = decl_b(b, nm.f("h_out"), RAD_BF16, {g.max_logit_rows, g.n_embd});
    if (rad_ctx_draft_head(ctx)) {
        const char* da = rad_meta_gets(meta, "draft.architectures", "");
        if (da && std::strstr(da, "DSpark")) {
            const char* ids = rad_meta_gets(meta, "draft.target_layer_ids", nullptr);
            if (!ids) ids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
            m.n_taps = parse_layer_ids(ids, g.n_layer, m.tap_layer, Model::MAX_TAPS);
            if (m.n_taps > 0) {
                m.b_dfsrc = decl_b(b, nm.f("draft_src"), g.act_dtype,
                                   {T, (int64_t)m.n_taps * g.n_embd});
                m.op_tap = cast_op(b, T, g.n_embd, g.dtype, g.dtype, m.x, m.b_dfsrc);
                if (!m.op_tap) return RAD_E_INVAL;
            } else {
                fprintf(stderr, "radiance: minicpm5moe: container carries '%s' drafter with no "
                                "valid target_layer_ids\n", da);
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("model.embed_tokens.weight")));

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

    const bool fold_ar = g.world == 2 &&
        rad_op_declared(b, g.w_bf16 ? "ar_rmsnorm"
                                    : (h_fed ? "ar_rmsnorm_had_quant_i8g" : "ar_rmsnorm_quant_fp8"));

    if (!g.w_bf16 && qk_fuse_rows(g) > 0 && rad_op_declared(b, "rope_table") &&
        rad_op_declared(b, "qk_norm_rope_gate")) {
        m.b_rope_cs = decl_b(b, nm.f("rope_cs"), RAD_F32, {rope_table_rows(g), g.head_dim},
                             RAD_BUF_PERSIST);
        m.op_rope_cs = rw(b, decl_rotary(b, g, "rope_table",
                             RAD_PARAMS(RAD_RANGE("M", 1, qk_fuse_rows(g)),
                                        RAD_INT("rot", g.head_dim),
                                        RAD_F64("theta", g.theta), RAD_F64("scale", g.rope_scale),
                                        RAD_STR("dtype", "f32")),
                             RAD_NOWEIGHTS),
                         {}, {m.b_rope_cs});
    }

    AttnGatedQ::Wire aw{};
    aw.x = m.x; aw.h = m.h; aw.qg = m.qg; aw.k = m.k; aw.v = m.v;
    aw.q = m.q; aw.attn = m.attn; aw.gate = m.gate;
    aw.cos_sin = m.op_rope_cs ? m.b_rope_cs : 0;

    MlpQ::Wire dw{};
    dw.x = m.x; dw.h = m.h; dw.gate_up = m.dense_gate_up; dw.ffn = m.dense_ffn;

    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.dense = (l < m.first_dense);

        LayerFold f = layer_fold(g, l, g.n_layer, m.tap_layer, m.n_taps, false);
        if (!fold_ar) {
            f.mix_ar_in = f.mlp_ar_in = kArNone;
            f.mix_ar_out = f.mlp_ar_out = false;
        }

        const char* pre = nm.ckpt("model.layers.%lld", (long long)l);
        AttnGatedQ::Src as{};
        as.norm = nm.ckpt("%s.input_layernorm.weight", pre);
        as.qg   = nm.ckpt("%s.self_attn.q_proj.weight", pre);
        as.k    = nm.ckpt("%s.self_attn.k_proj.weight", pre);
        as.v    = nm.ckpt("%s.self_attn.v_proj.weight", pre);
        as.o    = nm.ckpt("%s.self_attn.o_proj.weight", pre);
        lay.attn.mode = "neox";
        lay.attn.bf16_pack = g.w_bf16;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv));
        int status = lay.attn.declare(b, nm, g, (int)l, m.kv, g.head_dim, aw, as,
                                      f.mix_fold, false, f.mix_ar_in, f.mix_ar_out);
        if (status < 0) {
            fprintf(stderr, "radiance: minicpm5moe: attention layer %lld declaration failed (%d)\n",
                    (long long)l, status);
            return status;
        }

        if (lay.dense) {
            const char* mlp = nm.ckpt("%s.mlp", pre);
            MlpQ::Src ds{};
            ds.norm = nm.ckpt("%s.post_attention_layernorm.weight", pre);
            ds.gate = nm.ckpt("%s.gate_proj.weight", mlp);
            ds.up   = nm.ckpt("%s.up_proj.weight", mlp);
            ds.down = nm.ckpt("%s.down_proj.weight", mlp);
            lay.dense_mlp.bf16_pack = g.w_bf16;
            status = lay.dense_mlp.declare(b, nm, g, (int)l, dw, ds, true, f.mlp_add,
                                           f.mlp_ar_in, f.mlp_ar_out);
            if (status < 0) {
                fprintf(stderr, "radiance: minicpm5moe: dense layer %lld declaration failed (%d)\n",
                        (long long)l, status);
                return status;
            }
        } else {
            const char* mlp = nm.ckpt("%s.mlp", pre);
            MoeQ::Src ms{};
            ms.cfg         = mc;
            ms.norm        = nm.ckpt("%s.post_attention_layernorm.weight", pre);
            ms.router      = nm.ckpt("%s.gate.weight", mlp);
            ms.router_bias = nm.ckpt("%s.gate.e_score_correction_bias", mlp);
            ms.experts     = nm.ckpt("%s.experts", mlp);
            if (m.n_ff_shared > 0)
                ms.shared  = nm.ckpt("%s.shared_experts", mlp);
            status = lay.moe.declare(b, nm, g, (int)l, m.mw, ms, true, f.mlp_add,
                                     f.mlp_ar_in, f.mlp_ar_out);
            if (status < 0) {
                fprintf(stderr, "radiance: minicpm5moe: MoE layer %lld declaration failed (%d)\n",
                        (long long)l, status);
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

    /* Declare the drafter last so buffer-planner liveness keeps trunk and drafter disjoint. */
    if (m.n_taps > 0)
        RAD_ARCH_TRY(declare_dspark(b, meta, ctx, m, (int)g.n_layer));

    rad_note(b, "MiniCPM5-MoE: %lld layers (%lld dense, %lld top-%lld/%lld sigmoid MoE), "
                "%lld/%lld attention/KV heads x %lld (gated, no QK norm), expert %lld, shared %lld, "
                "%s trunk, %s KV cache",
             (long long)g.n_layer, (long long)m.first_dense,
             (long long)(g.n_layer - m.first_dense), (long long)m.top_k,
             (long long)m.n_expert_all, (long long)g.n_head_all, (long long)g.n_head_kv_all,
             (long long)g.head_dim, (long long)m.n_ff_expert, (long long)m.n_ff_shared,
             g.w_bf16 ? "bf16" : (rot ? "IQ8R (rotated int8)" : "quantized"), g.kv_dtype);
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    if (batch->draft_pass != 0) {
        if (m.have_ds) {
            if (batch->draft_pass > 0) m.ds.step(c, batch);
            else                       m.ds.context(c, batch);
            return;
        }
        rad_step_fail(c, "batch asks for a drafter pass and no DSpark drafter is declared");
        return;
    }
    RAD_ISSUE(c, m.embed,
              praw(batch->token_ids, RAD_I32, batch->n_tok), RAD_W(m.token),
              brows(m.x, batch->n_tok));
    if (m.embed_ar)
        RAD_ISSUE_N(c, m.embed_ar, (int64_t)batch->n_tok * m.g.n_embd,
                    brows(m.x, batch->n_tok), RAD_NONE);
    if (m.shared_one)
        RAD_ISSUE_N(c, m.shared_one, batch->n_tok, brows(m.mw.sgate, batch->n_tok));
    if (m.op_rope_cs && batch->n_tok <= qk_fuse_rows(m.g) && !rope_mixed(batch))
        RAD_ISSUE_N(c, m.op_rope_cs, batch->n_tok, rope_pos1(batch, batch->n_tok),
                    RAD_B(m.b_rope_cs));
    for (size_t li = 0; li < m.layers.size(); ++li) {
        Layer& layer = m.layers[li];
        layer.attn.step(c, batch);
        if (layer.dense) layer.dense_mlp.step(c, batch);
        else layer.moe.step(c, batch);
        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] != (int)li) continue;
            RAD_ISSUE(c, m.op_tap, brows(m.x, batch->n_tok),
                      bcol(m.b_dfsrc, (int64_t)t * m.g.n_embd, m.g.n_embd, batch->n_tok));
        }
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
    out->shape_probe_ok = 1;
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    if (da && std::strstr(da, "DSpark")) {
        const long long bs = dflash_block(meta);
        if (bs > 1) {
            out->draft_depth       = (int)bs;
            out->draft_depth_fixed = 1;
        }
    }
    return RAD_OK;
}

}  // namespace minicpm5moe

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(minicpm5moe)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(minicpm5moe, "minicpm5moe", "", "0.1.0",
                "MiniCPM5-MoE: dense prefix + sigmoid-routed MoE + gated attention")
#endif
