/* glm5next_test.cpp -- the declared graph and the steps of GLM-5.3-Flash's plugin and its blocks,
 * asserted statically against the recording builder of arch_fakes.h. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <sys/stat.h>
#include <vector>

/* ==================================================================== the plugin under test */

/* GLM-5.3-Flash: its blocks (through the plugin's includes) and the plugin. */
#include "../arch/glm5next/glm5next.cpp"

/* ==================================================================== the 2.x container */

/* The 2.x container's encodings: an IQ8R trunk (rotated int8, a u8 scale a 256 of K under a bf16
 * scale a row) and IQR routed experts (the rotated computed trellis at one f32 scale a row). */
static RadEncoding glm_iq8r() {
    RadEncoding e = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&e, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}
static RadEncoding glm_iqr() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[t].block[0] = 128;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}
/* The encodings by declared name: every trunk linear but KDA's (dense, MLA q_a/kv_a/q_b/output,
 * shared experts) IQ8R, the routed experts `experts`, the rest as declared. The MLA layers' output
 * projections are named by layer: KDA's share the name and stay bf16. */
static std::vector<std::pair<std::string, RadEncoding>> glm_v2_encs(const RadEncoding& experts) {
    const RadEncoding q = glm_iq8r();
    std::vector<std::pair<std::string, RadEncoding>> e = {
        { "ffn_gate_up_exps", experts }, { "ffn_down_exps", experts },
        { "ffn_gate_up_shexp", q },      { "ffn_down_shexp", q },
        { "ffn_gate_up.weight", q },     { "ffn_down.weight", q },
        { "attn_q_a.weight", q },        { "attn_kv_a.weight", q },
        { "attn_q_b.weight", q } };
    for (int l = 3; l < 45; l += 4) e.push_back({ "blk." + std::to_string(l) + ".attn_output.", q });
    e.push_back({ "blk.45.attn_output.", q });
    return e;
}
static RadModelMeta glm_meta() {
    static const char* keys[] = { "num_nextn_predict_layers", "hc_mult", "n_routed_experts",
                                  "index_topk" };
    static const char* vals[] = { "1", "4", "288", "2048" };
    RadModelMeta meta{};
    meta.n_layers = 45;
    meta.n_embd = 4096;
    meta.n_vocab = 154880;
    meta.rms_eps = 1e-5f;
    meta.n_kv = 4;
    meta.kv_key = keys;
    meta.kv_val = vals;
    return meta;
}

/* The shipped MXFP4 + block-FP8 container's encodings. */
static std::vector<std::pair<std::string, RadEncoding>> glm_mx_encs() {
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto fp8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 128, 128);
    return { { "mtp.blk.45.ffn_gate_up_exps", fp8 },
             { "mtp.blk.45.ffn_down_exps", fp8 },
             { "ffn_gate_up_exps", mx },
             { "ffn_down_exps", mx },
             { "ffn_gate_up_shexp", mx },
             { "ffn_down_shexp", mx },
             { "ffn_gate_up.weight", fp8 },
             { "ffn_down.weight", fp8 } };
}

/* One GLM-5.3 declare harness: meta + builder + build context, defaulted for either the 2.x
 * IQ8R/IQR container (`v2`) or the shipped MXFP4/FP8 container (`mx`). */
struct GlmRig {
    RadModelMeta meta = glm_meta();
    RadBuilder b;
    RadBuildCtx ctx{};

    static GlmRig v2(int rank = 0, int world = 4, int max_spec = 0,
                     int64_t max_tok = 256, int64_t max_seqs = 4, int64_t max_ctx = 32768) {
        GlmRig r;
        r.b.kv_block = 4;
        r.b.encs = glm_v2_encs(glm_iqr());
        r.ctx = spec_ctx(rank, world, max_spec);
        r.ctx.max_tok = max_tok;
        r.ctx.max_seqs = max_seqs;
        r.ctx.max_ctx = max_ctx;
        return r;
    }
    static GlmRig mx(int rank = 0, int world = 4, int max_spec = 3,
                     int64_t max_tok = 512, int64_t max_seqs = 4, int64_t max_ctx = 4096) {
        GlmRig r;
        r.b.kv_block = 4;
        r.b.encs = glm_mx_encs();
        r.ctx = spec_ctx(rank, world, max_spec);
        r.ctx.max_tok = max_tok;
        r.ctx.max_seqs = max_seqs;
        r.ctx.max_ctx = max_ctx;
        return r;
    }
    int declare() { return glm5next::declare(&b, &meta, &ctx); }
};

/* Every declared weight is resolved by one map. A repeated target would make conversion-time
 * resolution order-dependent; the checkpoint resolver takes maps for one name in declaration
 * order. */
static bool glm_maps_are_unique(const RadBuilder& b) {
    std::set<std::string> seen;
    for (const RecMap& m : b.maps)
        if (!seen.insert(m.declared).second) return false;
    return true;
}

/* ==================================================================== the blocks */

TEST(manifold_connections_preserve_saved_coefficients_and_use_a_separate_residual_destination) {
    using namespace rad::arch;
    RadBuilder b;
    Names nm("");
    Geom g{};
    g.n_embd = 4096;
    g.max_tok = 32;
    g.world = 4;
    ManifoldConn::Config cfg;
    ManifoldConn::Src src{ "model.layers.3.hc_attn_fn", "model.layers.3.hc_attn_scale",
                           "model.layers.3.hc_attn_base" };
    ManifoldConn::Wire w;
    w.h = decl_b(&b, "h", RAD_BF16, { 32, 16384 });
    w.x = decl_b(&b, "x", RAD_BF16, { 32, 4096 });
    w.y = decl_b(&b, "y", RAD_BF16, { 32, 4096 });
    w.out = decl_b(&b, "out", RAD_BF16, { 32, 16384 });
    w.post = decl_b(&b, "post", RAD_F32, { 32, 4 });
    w.comb = decl_b(&b, "comb", RAD_F32, { 32, 16 });
    ManifoldConn conn;
    REQUIRE_EQ(conn.declare(&b, nm, g, 3, "blk.3.mhc_attn", cfg, w, src), RAD_OK);
    REQUIRE_EQ(b.weights.size(), (size_t)3);
    CHECK_EQ(b.weights[0].d.shape[0], 24);
    CHECK_EQ(b.weights[0].d.shape[1], 16384);
    CHECK_EQ(b.weights[1].d.shape[0], 3);
    CHECK_EQ(b.weights[2].d.shape[0], 24);
    for (const auto& weight : b.weights) {
        CHECK_EQ(weight.d.dtype, RAD_F32);
        CHECK_EQ(weight.d.shard, RAD_SHARD_NONE);
    }
    CHECK(b.ops[conn.op_pre - 1].reads == std::vector<rad_buf>({ w.h }));
    CHECK(b.ops[conn.op_pre - 1].writes == std::vector<rad_buf>({ w.x, w.post, w.comb }));
    CHECK(b.ops[conn.op_post - 1].reads == std::vector<rad_buf>({ w.y, w.h, w.post, w.comb }));
    CHECK(b.ops[conn.op_post - 1].writes == std::vector<rad_buf>({ w.out }));
    RadCtx ctx;
    conn.read(&ctx, 4);
    conn.write(&ctx, 4);
    REQUIRE_EQ(ctx.issues.size(), (size_t)2);
    CHECK_EQ(ctx.issues[0].op, conn.op_pre);
    CHECK_EQ(ctx.issues[1].op, conn.op_post);
    CHECK_EQ(ctx.issues[0].n, 4);
    CHECK_EQ(ctx.issues[1].n, 4);
    REQUIRE_EQ(ctx.issues[0].opd.size(), (size_t)7);
    CHECK_EQ(ctx.issues[0].opd[0].handle, w.h);
    const rad_weight coefficients[] = { conn.w_fn, conn.w_scale, conn.w_base };
    for (int i = 0; i < 3; ++i) {
        CHECK_EQ(ctx.issues[0].opd[i + 1].kind, RAD_OPK_WEIGHT);
        CHECK_EQ(ctx.issues[0].opd[i + 1].handle, coefficients[i]);
    }
    CHECK_EQ(ctx.issues[0].opd[4].handle, w.x);
    CHECK_EQ(ctx.issues[0].opd[5].handle, w.post);
    CHECK_EQ(ctx.issues[0].opd[6].handle, w.comb);
    REQUIRE_EQ(ctx.issues[1].opd.size(), (size_t)5);
    const rad_buf expected[] = { w.y, w.h, w.post, w.comb, w.out };
    for (int i = 0; i < 5; ++i) {
        CHECK_EQ(ctx.issues[1].opd[i].handle, expected[i]);
        CHECK_EQ(ctx.issues[1].opd[i].rows, 4);
    }
    auto invalid = w;
    invalid.out = w.h;
    ManifoldConn refused;
    CHECK_EQ(refused.declare(&b, nm, g, 3, "bad", cfg, invalid, src), RAD_E_INVAL);
}

TEST(manifold_read_splits_its_projection_by_chunks_over_ranks_from_the_row_threshold) {
    using namespace rad::arch;
    for (int world : { 1, 2, 4, 8 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            Names nm("");
            Geom g{};
            g.n_embd = 4096;
            g.max_tok = 512;
            g.world = world;
            g.rank = rank;
            ManifoldConn::Config cfg;
            ManifoldConn::Src src{ "model.layers.3.hc_attn_fn", "model.layers.3.hc_attn_scale",
                                   "model.layers.3.hc_attn_base" };
            ManifoldConn::Wire w;
            w.h = decl_b(&b, "h", RAD_BF16, { 512, 16384 });
            w.x = decl_b(&b, "x", RAD_BF16, { 512, 4096 });
            w.y = decl_b(&b, "y", RAD_BF16, { 512, 4096 });
            w.out = decl_b(&b, "out", RAD_BF16, { 512, 16384 });
            w.post = decl_b(&b, "post", RAD_F32, { 512, 4 });
            w.comb = decl_b(&b, "comb", RAD_F32, { 512, 16 });
            ManifoldConn conn;
            REQUIRE_EQ(conn.declare(&b, nm, g, 3, "blk.3.mhc_attn", cfg, w, src), RAD_OK);
            const bool split = world > 1;
            const int64_t mine = 8 / world;
            CHECK_EQ(count_op(b, "mhc_pre"), 1);
            CHECK_EQ(count_op(b, "mhc_pre_partial"), split ? 1 : 0);
            CHECK_EQ(count_op(b, "all_gather"), split ? 1 : 0);
            CHECK_EQ(count_op(b, "mhc_pre_finish"), split ? 1 : 0);
            CHECK_EQ(b.weights[0].d.shard, RAD_SHARD_NONE);
            if (split) {
                const RecOp* part = find_op(b, "mhc_pre_partial");
                const RecOp* gather = find_op(b, "all_gather");
                const RecOp* finish = find_op(b, "mhc_pre_finish");
                REQUIRE(part && gather && finish);
                CHECK_EQ(pint(part, "chunk"), 2048);
                CHECK_EQ(pint(part, "first"), rank * mine);
                CHECK_EQ(pint(part, "chunks"), mine);
                CHECK(part->w == std::vector<rad_weight>({ conn.w_fn }));
                CHECK(part->reads == std::vector<rad_buf>({ w.h }));
                CHECK(part->writes == std::vector<rad_buf>({ conn.part }));
                CHECK_EQ(pint(gather, "world_size"), world);
                CHECK_EQ(pint(gather, "row"), mine * 28);
                CHECK_EQ(param(gather, "numel")->kind, RAD_P_RANGE);
                CHECK_EQ(param(gather, "numel")->ival, mine * 28);
                CHECK_EQ(param(gather, "numel")->ihi, 512 * mine * 28);
                CHECK_EQ(pstr(gather, "dtype"), "f32");
                CHECK(gather->reads == std::vector<rad_buf>({ conn.part }));
                CHECK(gather->writes == std::vector<rad_buf>({ conn.parts }));
                CHECK_EQ(pint(finish, "chunk"), 2048);
                CHECK_EQ(pint(finish, "iterations"), 20);
                CHECK(finish->w == std::vector<rad_weight>({ conn.w_scale, conn.w_base }));
                CHECK(finish->reads == std::vector<rad_buf>({ conn.parts, w.h }));
                CHECK(finish->writes == std::vector<rad_buf>({ w.x, w.post, w.comb }));
                CHECK_EQ(find_b(b, "blk.3.mhc_attn.parts")->d.shape[1], 8 * 28);
            }
            RadCtx ctx;
            conn.read(&ctx, 300);
            conn.read(&ctx, 255);
            if (split) {
                REQUIRE_EQ(ctx.issues.size(), (size_t)4);
                CHECK_EQ(ctx.issues[0].op, conn.op_partial);
                CHECK_EQ(ctx.issues[0].opd[0].handle, w.h);
                CHECK_EQ(ctx.issues[0].opd[0].rows, 300);
                CHECK_EQ(ctx.issues[0].opd[1].handle, conn.w_fn);
                CHECK_EQ(ctx.issues[0].opd[2].handle, conn.part);
                CHECK_EQ(ctx.issues[1].op, conn.op_gather);
                CHECK_EQ(ctx.issues[1].n, 300 * mine * 28);
                CHECK_EQ(ctx.issues[1].opd[1].handle, conn.parts);
                CHECK_EQ(ctx.issues[1].opd[1].rows, 300);
                CHECK_EQ(ctx.issues[2].op, conn.op_finish);
                REQUIRE_EQ(ctx.issues[2].opd.size(), (size_t)7);
                const uint32_t expected[] = { conn.parts, w.h,    conn.w_scale, conn.w_base,
                                              w.x,        w.post, w.comb };
                for (int i = 0; i < 7; ++i) CHECK_EQ(ctx.issues[2].opd[i].handle, expected[i]);
                CHECK_EQ(ctx.issues[3].op, conn.op_pre);
            } else {
                REQUIRE_EQ(ctx.issues.size(), (size_t)2);
                CHECK_EQ(ctx.issues[0].op, conn.op_pre);
                CHECK_EQ(ctx.issues[1].op, conn.op_pre);
            }
        }
}

TEST(glm_routing_keeps_f32_logits_and_correction_replicated_under_tp4) {
    using namespace rad::arch;
    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b;
        Names nm("");
        Geom g{};
        g.n_embd = 4096;
        g.max_tok = 128;
        g.world = 4;
        g.rank = rank;
        GlmRouter::Config cfg;
        GlmRouter::Wire w;
        w.input = decl_b(&b, "hidden", RAD_BF16, { 128, 4096 });
        w.logits = decl_b(&b, "logits", RAD_F32, { 32, 288 });
        w.ids = decl_b(&b, "ids", RAD_I32, { 32, 8 });
        w.weights = decl_b(&b, "weights", RAD_F32, { 32, 8 });
        GlmRouter::Src src{ "model.layers.3.mlp.gate.weight",
                            "model.layers.3.mlp.gate.e_score_correction_bias" };
        GlmRouter router;
        REQUIRE_EQ(router.declare(&b, nm, g, 3, "blk.3.router", cfg, w, src), RAD_OK);
        REQUIRE_EQ(b.weights.size(), (size_t)2);
        for (const auto& weight : b.weights) {
            CHECK_EQ(weight.d.dtype, RAD_F32);
            CHECK_EQ(weight.d.shard, RAD_SHARD_NONE);
        }
        CHECK_EQ(b.weights[0].d.shape[0], 288);
        CHECK_EQ(b.weights[0].d.shape[1], 4096);
        CHECK_EQ(b.ops[router.op_project - 1].op, std::string("gemm_nt_f32"));
        CHECK_EQ(b.ops[router.op_select - 1].op, std::string("router_sigmoid_topk"));
        RadCtx ctx;
        router.step(&ctx, 7, 4);
        REQUIRE_EQ(ctx.issues.size(), (size_t)2);
        CHECK_EQ(ctx.issues[0].opd[0].handle, w.input);
        CHECK_EQ(ctx.issues[0].opd[0].offset, 7 * 4096);
        CHECK_EQ(ctx.issues[0].opd[0].rows, 4);
        CHECK_EQ(ctx.issues[1].opd[1].handle, router.correction);
        CHECK_EQ(ctx.issues[1].opd[2].handle, w.ids);
        CHECK_EQ(ctx.issues[1].opd[3].handle, w.weights);
    }
}

TEST(glm_router_and_index_head_split_columns_over_ranks_from_the_row_threshold) {
    using namespace rad::arch;
    for (int world : { 1, 2, 4, 8 })
        for (int rank = 0; rank < world; ++rank) {
            RadBuilder b;
            Names nm("");
            Geom g{};
            g.n_embd = 4096;
            g.max_tok = 512;
            g.world = world;
            g.rank = rank;
            GlmRouter::Config cfg;
            cfg.rows = 512;
            GlmRouter::Wire w;
            w.input = decl_b(&b, "hidden", RAD_BF16, { 512, 4096 });
            w.logits = decl_b(&b, "logits", RAD_F32, { 512, 288 });
            w.ids = decl_b(&b, "ids", RAD_I32, { 512, 8 });
            w.weights = decl_b(&b, "weights", RAD_F32, { 512, 8 });
            GlmRouter::Src src{ "model.layers.3.mlp.gate.weight",
                                "model.layers.3.mlp.gate.e_score_correction_bias" };
            GlmRouter router;
            REQUIRE_EQ(router.declare(&b, nm, g, 3, "blk.3.router", cfg, w, src), RAD_OK);
            const bool split = world > 1;
            const int64_t cols = 288 / world;
            /* 1 column-split logit gather + 2 row-split (ids, weights) gathers at world > 1. */
            CHECK_EQ(count_op(b, "all_gather"), split ? 3 : 0);
            CHECK_EQ(count_op(b, "gemm_nt_f32"), split ? 2 : 1);
            // The weight stays whole and replicated: decode keeps the unsplit projection.
            CHECK_EQ(b.weights[0].d.shape[0], 288);
            CHECK_EQ(b.weights[0].d.shard, RAD_SHARD_NONE);
            if (split) {
                const RecOp* part = find_op(b, "gemm_nt_f32", 1);
                const RecOp* gather = find_op(b, "all_gather");
                REQUIRE(part && gather);
                CHECK_EQ(pint(part, "N"), cols);
                CHECK_EQ(pint(part, "K"), 4096);
                CHECK(part->w == std::vector<rad_weight>({ router.projection }));
                CHECK(part->reads == std::vector<rad_buf>({ w.input }));
                CHECK(part->writes == std::vector<rad_buf>({ router.split.part }));
                CHECK_EQ(pint(gather, "world_size"), world);
                CHECK_EQ(pint(gather, "row"), cols);
                CHECK_EQ(param(gather, "numel")->kind, RAD_P_RANGE);
                CHECK_EQ(param(gather, "numel")->ival, cols);
                CHECK_EQ(param(gather, "numel")->ihi, 512 * cols);
                CHECK_EQ(pstr(gather, "dtype"), "f32");
                CHECK(gather->reads == std::vector<rad_buf>({ router.split.part }));
                CHECK(gather->writes == std::vector<rad_buf>({ w.logits }));
            }
            RadCtx ctx;
            router.step(&ctx, 7, 300, 7);
            if (split) {
                REQUIRE_EQ(ctx.issues.size(), (size_t)3);
                CHECK_EQ(ctx.issues[0].op, router.split.op_part);
                CHECK_EQ(ctx.issues[0].n, 300);
                CHECK_EQ(ctx.issues[0].opd[0].handle, w.input);
                CHECK_EQ(ctx.issues[0].opd[0].offset, 7 * 4096);
                CHECK_EQ(ctx.issues[0].opd[0].rows, 300);
                CHECK_EQ(ctx.issues[0].opd[1].kind, RAD_OPK_WEIGHT);
                CHECK_EQ(ctx.issues[0].opd[1].handle, router.projection);
                CHECK_EQ(ctx.issues[0].opd[1].offset, rank * cols * 4096);
                CHECK_EQ(ctx.issues[0].opd[1].rows, cols);
                CHECK_EQ(ctx.issues[0].opd[2].handle, router.split.part);
                CHECK_EQ(ctx.issues[0].opd[2].rows, 300);
                CHECK_EQ(ctx.issues[1].op, router.split.op_gather);
                CHECK_EQ(ctx.issues[1].n, 300 * cols);
                CHECK_EQ(ctx.issues[1].opd[0].handle, router.split.part);
                CHECK_EQ(ctx.issues[1].opd[1].handle, w.logits);
                CHECK_EQ(ctx.issues[1].opd[1].offset, 7 * 288);
                CHECK_EQ(ctx.issues[1].opd[1].rows, 300);
                CHECK_EQ(ctx.issues[2].op, router.op_select);
            } else {
                REQUIRE_EQ(ctx.issues.size(), (size_t)2);
                CHECK_EQ(ctx.issues[0].op, router.op_project);
            }
            ctx.issues.clear();
            router.step(&ctx, 0, 255);
            REQUIRE_EQ(ctx.issues.size(), (size_t)2);
            CHECK_EQ(ctx.issues[0].op, router.op_project);
        }
}

TEST(absorbed_mla_shards_complete_heads_and_reads_one_latent_cache) {
    using namespace rad::arch;
    for (int rank = 0; rank < 4; ++rank) {
        RadBuilder b;
        b.kv_block = 4;
        Names nm("");
        Geom g{};
        g.n_embd = 4096;
        g.max_tok = 32;
        g.world = 4;
        g.rank = rank;
        RadKVGroupDecl kd{};
        kd.kind = RAD_KV_FULL;
        kd.dtype = RAD_BF16;
        kd.n_head_kv = 1;
        kd.head_dim = 256;
        const rad_kvgroup kv = rad_decl_kv_group(&b, "latent", &kd);
        MlaLatent::Config cfg;
        MlaLatent::Wire w;
        w.q = decl_b(&b, "q", RAD_BF16, { 32, 16, 256 });
        w.q_latent = decl_b(&b, "ql", RAD_BF16, { 32, 16, 512 });
        w.attn_latent = decl_b(&b, "al", RAD_BF16, { 32, 16, 512 });
        w.out = decl_b(&b, "out", RAD_BF16, { 32, 16, 256 });
        w.selected = decl_b(&b, "selected", RAD_I32, { 32, 513 });
        w.length = decl_b(&b, "length", RAD_I32, { 32 });
        MlaLatent block;
        REQUIRE_EQ(
            block.declare(&b, nm, g, 3, kv, cfg, w, "model.layers.3.self_attn.kv_b_proj.weight"),
            RAD_OK);
        REQUIRE_EQ(b.weights.size(), (size_t)1);
        CHECK_EQ(b.weights[0].d.dtype, RAD_BF16);
        CHECK_EQ(b.weights[0].d.shard, RAD_SHARD_ROW);
        CHECK_EQ(b.weights[0].d.shape[0], 8192);
        CHECK_EQ(b.weights[0].d.shape[1], 512);
        RadCtx ctx;
        block.step(&ctx, 4);
        REQUIRE_EQ(ctx.issues.size(), (size_t)3);
        CHECK_EQ(b.ops[ctx.issues[0].op - 1].op, std::string("mla_project"));
        CHECK_EQ(b.ops[ctx.issues[1].op - 1].op, std::string("mla_attn"));
        CHECK_EQ(b.ops[ctx.issues[2].op - 1].op, std::string("mla_project"));
        CHECK_EQ(ctx.issues[1].opd[1].kind, RAD_OPK_KV);
        CHECK_EQ(ctx.issues[1].opd[2].handle, w.selected);
        CHECK_EQ(ctx.issues[1].opd[3].handle, w.length);
        CHECK_EQ(ctx.issues[2].opd[1].handle, block.projection);
    }
}

/* GLM's MLA from the TP split threshold: each rank runs its run of the step's rows with all 64
 * heads, through q_b, kv_b and o at full width, and an all_gather lays the runs out, instead of
 * its heads over every row and an all-reduce. Runs are ceil(T / world) rows, the last one short;
 * the gather sends whole runs into an output of world runs. Below the threshold, and at TP1, the
 * head form is unchanged, as it is unless the row form is opted into (the default). */
/* From the split threshold each rank scores its run of the step's query rows (rows past the step
 * included, which score -inf) and selects for the rows of it that exist, against the bounds the
 * scorer rebased to the run's first row; two all_gathers join the runs' page tables and lengths
 * into planes that hold every run. The query side (projection, cast, quantiser, head gates) runs
 * on the run's rows that exist. Below the threshold the indexer stays replicated. */
/* The engine's arena levels declare again at a smaller max_tok (RadBuildCtx::shape_probe) and
 * must get the real declare's graph: the same ops with the same fixed parameters, only ranged row
 * counts and buffer rows smaller. The 2.x fixture is head-form only: an IQ8R trunk refuses the
 * MLA row form. */
TEST(glm53_sizing_declares_match_the_real_graph_at_every_arena_level) {
    const RadModelMeta meta = glm_meta();
    const int world = 8, rank = 3;
    for (int64_t R : { 256, 3072 }) {
        auto encs = [&](RadBuilder& b) {
            b.kv_block = 4;
            b.encs = glm_v2_encs(glm_iqr());
        };
        RadBuildCtx c = spec_ctx(rank, world, 0);
        c.max_tok = 4096;
        c.max_seqs = 8;
        c.max_ctx = 32768;
        RadBuilder full;
        encs(full);
        REQUIRE_EQ(glm5next::declare(&full, &meta, &c), RAD_OK);
        RadBuildCtx p = c;
        p.max_tok = R;
        p.shape_probe = 1;
        RadBuilder small;
        encs(small);
        REQUIRE_EQ(glm5next::declare(&small, &meta, &p), RAD_OK);
        REQUIRE_EQ(small.ops.size(), full.ops.size());
        int differ = 0;
        for (size_t i = 0; i < full.ops.size(); ++i) {
            if (small.ops[i].op != full.ops[i].op) {
                ++differ;
                continue;
            }
            REQUIRE_EQ(small.ops[i].p.size(), full.ops[i].p.size());
            for (size_t k = 0; k < full.ops[i].p.size(); ++k) {
                const RecParam& a = full.ops[i].p[k];
                const RecParam& q = small.ops[i].p[k];
                if (a.kind == RAD_P_RANGE) continue;
                // A capacity may shrink: its kernel writes by its operands' extents.
                if (full.ops[i].op == "qsa_work" && a.key == "work" && q.ival <= a.ival)
                    continue;
                if (a.ival != q.ival || a.sval != q.sval || a.dval != q.dval) {
                    fprintf(stderr,
                            "    R %lld: op %zu '%s' param '%s': "
                            "%lld real, %lld small\n",
                            (long long)R, i, full.ops[i].op.c_str(), a.key.c_str(),
                            a.ival, q.ival);
                    ++differ;
                }
            }
        }
        CHECK_EQ(differ, 0);
        REQUIRE_EQ(small.bufs.size(), full.bufs.size());
        for (size_t i = 0; i < full.bufs.size(); ++i)
            for (uint32_t d = 1; d < full.bufs[i].d.rank; ++d)
                CHECK_EQ(small.bufs[i].d.shape[d], full.bufs[i].d.shape[d]);
    }
}

/* Each deployment or checkpoint the plugin cannot serve is refused with a line that names the
 * setting and the reason, not a bare status. */
/* --kv-cache-dtype fp8 narrows the latent attention cache alone to E4M3: its group, every latent
 * store (plain and streamed) and every latent attention (head form, row form, the MTP layer's)
 * name fp8_e4m3, and the index tail, DSA index and KDA groups keep their dtypes. Under bf16 the
 * attention states no kv_dtype, the op it always declared. */
/* The KDA state cache's width is the deployment's: f32 by default, f16 under
 * RadBuildCtx::state_dtype (--state-cache-dtype f16), which the probe says the plugin serves. The
 * group's dtype and every kda_update's `state_fp16` agree, and the declare log names it. */
TEST(glm53_v2_kda_state_is_f32_unless_the_deployment_asks_f16) {
    const RadModelMeta meta = glm_meta();
    RadArchProbe pb{};
    CHECK_OK(glm5next::probe(&meta, &pb));
    CHECK_EQ(pb.state_f16_ok, 1);
    for (uint32_t want : { (uint32_t)0, (uint32_t)RAD_F16 }) {
        RadBuilder b;
        b.kv_block = 4;
        b.encs = glm_v2_encs(glm_iqr());
        RadBuildCtx ctx = spec_ctx(0, 4, 0);
        ctx.max_tok = 256;
        ctx.max_seqs = 4;
        ctx.max_ctx = 32768;
        ctx.state_dtype = want;
        REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
        std::map<std::string, RadKVGroupDecl> groups;
        for (const auto& g : b.kv_groups) groups[g.name] = g.d;
        CHECK_EQ(groups["kv_kda"].dtype, want == RAD_F16 ? (uint32_t)RAD_F16 : (uint32_t)RAD_F32);
        CHECK_EQ(groups["kv_kda"].n_head_kv, 16);   /* GlmTp::heads at four ranks */
        CHECK_EQ(groups["kv_kda"].state_dim[0], 128);
        CHECK_EQ(groups["kv_kda"].state_dim[1], 128);
        int kdas = 0;
        for (const auto& o : b.ops) {
            if (o.op != "kda_update") continue;
            ++kdas;
            CHECK_EQ(param(&o, "state_fp16") ? pint(&o, "state_fp16") : 0, want == RAD_F16 ? 1 : 0);
        }
        CHECK(kdas > 0);
        bool noted = false;
        for (const std::string& n : b.notes)
            noted = noted || n == "KDA state cache f16 (--state-cache-dtype f16)";
        CHECK_EQ(noted, want == RAD_F16);
    }
    /* Refused dtype values never reach the group: anything but RAD_F16 is f32. */
    RadBuilder b;
    b.kv_block = 4;
    b.encs = glm_v2_encs(glm_iqr());
    RadBuildCtx ctx = spec_ctx(0, 4, 0);
    ctx.max_tok = 256;
    ctx.max_seqs = 4;
    ctx.max_ctx = 32768;
    ctx.state_dtype = RAD_BF16;
    REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
    for (const auto& g : b.kv_groups)
        if (g.name == "kv_kda") CHECK_EQ(g.d.dtype, (uint32_t)RAD_F32);
}

/* The MoE block's decode fusions: over a two-row trunk step, its draft pass and a 512-row prefill
 * (past the router fusion's one-workgroup sort), each fused launch stands where it fits and the
 * launches it replaces are gone, with the step lint clean throughout. The sort writes each slot's
 * row (`moe_scatter_inv`) and the gather reads it (`moe_gather_inv`) in every MoE pass. */
TEST(dsa_cache_uses_distinct_index_and_attention_pages_and_a_speculative_tail_ring) {
    using namespace rad::arch;
    for (bool front : { false, true }) {
        RadBuilder b;
        b.kv_block = 4;
        Names nm("");
        Geom g{};
        g.n_embd = 4096;
        g.max_tok = 32;
        g.max_seqs = 4;
        g.max_spec = 3;
        RadKVGroupDecl ad{};
        ad.kind = RAD_KV_FULL;
        ad.dtype = RAD_BF16;
        ad.n_head_kv = 1;
        ad.head_dim = 256;
        const auto attn = rad_decl_kv_group(&b, "attn", &ad);
        // Claim the attention group's consumer before declaring the index group.
        RAD_OP(&b, "mla_attn", RAD_PARAMS(RAD_INT("block_size", 4)), RAD_NOWEIGHTS);
        RadKVGroupDecl td{};
        td.kind = RAD_KV_LINEAR;
        td.dtype = RAD_BF16;
        td.n_head_kv = 1;
        td.state_dim[0] = 7;
        td.state_dim[1] = 256;
        const auto tail = rad_decl_kv_group(&b, "tail", &td);
        DsaCache::Wire w;
        w.query = decl_b(&b, "query", RAD_BF16, { 1024, 128 });
        w.codes = decl_b(&b, "codes", RAD_F8E4M3, { 1024, 128 });
        w.scales = decl_b(&b, "scales", RAD_F32, { 1024, 1 });
        w.gate = decl_b(&b, "gates", RAD_F32, { 32, 32 });
        w.kg = decl_b(&b, "kg", RAD_BF16, { 32, 256 });
        w.stage = decl_b(&b, "stage", RAD_BF16, { 48, 256 });
        w.page = decl_b(&b, "page", RAD_I32, { 12 });
        w.bpos = decl_b(&b, "bpos", RAD_I32, { 12 });
        w.nc = decl_b(&b, "nc", RAD_I32, { 4 });
        w.pooled = decl_b(&b, "pooled", RAD_F8E4M3, { 12, 128 });
        w.pool_scale = decl_b(&b, "pool_scale", RAD_F32, { 12, 1 });
        w.score = decl_b(&b, "score", RAD_F32, { 32, 1024 });
        w.unscored = decl_b(&b, "unscored", RAD_F32, { 32, 513 });
        w.selected = decl_b(&b, "sel", RAD_I32, { 32, 513 });
        w.nsel = decl_b(&b, "nsel", RAD_I32, { 32 });
        w.length = decl_b(&b, "len", RAD_I32, { 32 });
        DsaCache block;
        DsaCache::Config cfg;
        cfg.blocks = 1024;
        cfg.work = 12;
        cfg.ring = 7;
        rad_kvgroup index = 0;
        GlmIndexer indexer;
        if (front) {
            GlmIndexer::Wire iw;
            iw.cache = w;
            iw.input = decl_b(&b, "input", RAD_BF16, { 32, 4096 });
            iw.q_low = decl_b(&b, "q_low", RAD_BF16, { 32, 1536 });
            iw.q_wide = decl_b(&b, "q_wide", RAD_BF16, { 32, 4096 });
            iw.kg_raw = decl_b(&b, "kg_raw", RAD_BF16, { 32, 256 });
            REQUIRE_EQ(indexer.declare(&b, nm, g, 3, iw, "indexer", cfg, attn, tail, &index),
                       RAD_OK);
            block = indexer.cache;
            CHECK_EQ(b.weights[indexer.head_weight - 1].d.dtype, RAD_F32);
            CHECK_EQ(b.weights[indexer.query.w - 1].d.shard, RAD_SHARD_NONE);
            CHECK_EQ(b.weights[indexer.key_gate.w - 1].d.shard, RAD_SHARD_NONE);
        } else
            REQUIRE_EQ(block.declare(&b, nm, g, 3, cfg, w, attn, tail, &index, "indexer.pool.ape"),
                       RAD_OK);
        CHECK_EQ(b.kv_groups[index - 1].d.dtype, RAD_U8);
        CHECK_EQ(b.kv_groups[index - 1].d.head_dim, 17);
        /* Eight table columns cap the live reach below the selection, so every row takes all its
         * blocks (DsaCache::takes_all); 4000 tokens of history over 1024 columns reach 1004 blocks,
         * past it, and score. */
        for (const int64_t pitch : { 8, 1024 }) {
            const bool scores = pitch > 8;
            std::vector<int32_t> ibt((size_t)(2 * pitch)), abt((size_t)(2 * pitch));
            int32_t sidx[12]{}, cu[] = { 0, 3, 8 }, pos[8]{};
            RadKVGroupBatch kv[3]{};
            kv[0].group = index;
            kv[0].block_table = ibt.data();
            kv[0].block_table_pitch = pitch;
            kv[1].group = tail;
            kv[1].state_index = sidx;
            kv[1].state_index_pitch = 6;
            kv[2].group = attn;
            kv[2].block_table = abt.data();
            kv[2].block_table_pitch = pitch;
            RadBatch batch{};
            batch.n_tok = 8;
            batch.n_seq = 2;
            batch.n_spec = 2;
            batch.kv = kv;
            batch.n_kv_groups = 3;
            batch.positions = pos;
            batch.cu_seqlens = cu;
            // At eight columns the mixed-row bound exceeds the physical table.
            batch.max_ctx_len = scores ? 4000 : 64;
            const int64_t live = scores ? 1004 : 8;
            CHECK_EQ(block.live_blocks(&batch), live);
            CHECK_EQ(block.takes_all(&batch), !scores);
            RadCtx ctx;
            ctx.b = &b;
            ctx.batch = &batch;
            if (front) {
                indexer.step(&ctx, &batch);
                if (scores) {
                    REQUIRE_EQ(ctx.issues.size(), (size_t)12);
                    CHECK_EQ(ctx.issues[1].op, indexer.op_query_copy);
                    CHECK_EQ(ctx.issues[1].opd[1].rows, 256);
                    CHECK_EQ(ctx.issues[3].op, indexer.op_norm);
                    CHECK_EQ(ctx.issues[4].opd[0].offset, 128);
                    CHECK_EQ(ctx.issues[5].op, indexer.op_head);
                    ctx.issues.erase(ctx.issues.begin(), ctx.issues.begin() + 6);
                } else {
                    // The key side alone: key and gate projection, norm, gate copy.
                    REQUIRE_EQ(ctx.issues.size(), (size_t)8);
                    CHECK_EQ(ctx.issues[1].op, indexer.op_norm);
                    CHECK_EQ(ctx.issues[2].op, indexer.op_gate_copy);
                    ctx.issues.erase(ctx.issues.begin(), ctx.issues.begin() + 3);
                }
            } else
                block.step(&ctx, &batch);
            const size_t q = scores ? 1 : 0;   // the query quantiser leads a scored step
            REQUIRE_EQ(ctx.issues.size(), 5 + q);
            if (scores) CHECK_EQ(ctx.issues[0].n, 256);
            CHECK(ctx.issues[q].opd[5].raw == ibt.data());
            CHECK_EQ(ctx.issues[q].opd[4].cols, 6);
            CHECK_EQ(ctx.issues[q + 1].op, block.op_pool);
            CHECK_EQ(ctx.issues[q + 1].opd[5].handle, index);
            CHECK_EQ(ctx.issues[q + 2].op, block.op_tail);
            const auto& fill = ctx.issues[q + 3];
            if (scores) {
                CHECK_EQ(fill.op, block.op_score);
                CHECK_EQ(fill.opd[0].rows, 256);
                CHECK_EQ(fill.opd[3].handle, index);
                CHECK_EQ(fill.opd[4].kind, RAD_OPK_NONE);
                CHECK(fill.opd[5].raw == ibt.data());
                CHECK_EQ(fill.opd[8].cols, live);
            } else {
                CHECK_EQ(fill.op, block.op_unscored);
                CHECK_EQ(fill.n, 8);
                CHECK_EQ(fill.opd[0].handle, w.unscored);
                CHECK_EQ(fill.opd[0].rows, 8);
            }
            CHECK_EQ(ctx.issues[q + 4].op, scores ? block.op_select : block.op_select_all);
            CHECK_EQ(ctx.issues[q + 4].opd[0].handle, scores ? w.score : w.unscored);
            CHECK_EQ(ctx.issues[q + 4].opd[0].cols, live);
            CHECK(ctx.issues[q + 4].opd[1].raw == abt.data());
        }
    }
}

/* One rank's MLA declaration and step, with q_a + kv_a fused where `fused` is true and as the
 * two separate linears where the op is undeclared or the weights are encoded. */
static void check_glm_mla_rank(int rank, bool fused) {
    using namespace rad::arch;
    RadBuilder b;
    if (!fused) b.undeclared = { "gemm_nt_multi", "rmsnorm_kv_store" };
    b.kv_block = 4;
    Names nm("");
    Geom g{};
    g.n_embd = 4096;
    g.max_tok = 32;
    g.world = 4;
    g.rank = rank;
    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_FULL;
    kd.dtype = RAD_BF16;
    kd.n_head_kv = 1;
    kd.head_dim = 256;
    const auto kv = rad_decl_kv_group(&b, "latent", &kd);
    auto buf = [&](const char* name, int64_t n) {
        return decl_b(&b, name, RAD_BF16, { 32, n });
    };
    GlmMla::Wire w;
    w.input.x = buf("input", 4096);
    w.q_raw = buf("q_raw", 1536);
    w.kv_raw = buf("kv_raw", 512);
    w.q_low.x = buf("q_low", 1536);
    w.latent = buf("latent_out", 512);
    w.out = buf("out", 4096);
    REQUIRE_EQ(w.input.declare_qs(&b, nm, g, "input", 4096), RAD_OK);
    REQUIRE_EQ(w.q_low.declare_qs(&b, nm, g, "q_low", 1536), RAD_OK);
    w.core.q = buf("q", 4096);
    w.core.q_latent = decl_b(&b, "q_latent", RAD_BF16, { 32, 16, 512 });
    w.core.attn_latent = decl_b(&b, "attn_latent", RAD_BF16, { 32, 16, 512 });
    w.core.out = buf("expanded", 4096);
    w.attn.x = w.core.out;
    REQUIRE_EQ(w.attn.declare_qs(&b, nm, g, "expanded", 4096), RAD_OK);
    w.core.selected = decl_b(&b, "selected", RAD_I32, { 32, 513 });
    w.core.length = decl_b(&b, "length", RAD_I32, { 32 });
    GlmMla block;
    REQUIRE_EQ(block.declare(&b, nm, g, 3, w, "attn", kv), RAD_OK);
    CHECK_EQ(b.weights[block.q_b.w - 1].d.shard, RAD_SHARD_ROW);
    CHECK_EQ(b.weights[block.output.w - 1].d.shard, RAD_SHARD_COL);
    if (fused) {
        /* The two weights are declared as the separate linears would, with one op over them and
         * the two existing output buffers. */
        REQUIRE(block.op_project != 0);
        CHECK_EQ(b.op_of(block.op_project)->op, "gemm_nt_multi");
        CHECK_EQ(b.op_of(block.op_project)->w.size(), (size_t)2);
        CHECK_EQ(b.weights[block.w_q_a - 1].name, "blk.3.attn_q_a.weight");
        CHECK_EQ(b.weights[block.w_q_a - 1].d.shard, RAD_SHARD_NONE);
        CHECK_EQ(b.weights[block.w_q_a - 1].d.shape[0], 1536);
        CHECK_EQ(b.weights[block.w_q_a - 1].d.shape[1], 4096);
        CHECK_EQ(b.weights[block.w_kv_a - 1].name, "blk.3.attn_kv_a.weight");
        CHECK_EQ(b.weights[block.w_kv_a - 1].d.shard, RAD_SHARD_NONE);
        CHECK_EQ(b.weights[block.w_kv_a - 1].d.shape[0], 512);
        CHECK_EQ(b.weights[block.w_kv_a - 1].d.shape[1], 4096);
        CHECK_EQ(block.q_a.w, (rad_weight)0);
        CHECK_EQ(block.kv_a.w, (rad_weight)0);
        /* The normalized latent and its store, one op over the norm's gain. */
        REQUIRE(block.op_kv_store != 0);
        CHECK_EQ(b.op_of(block.op_kv_store)->op, "rmsnorm_kv_store");
        CHECK_EQ(b.op_of(block.op_kv_store)->w.size(), (size_t)1);
        CHECK_EQ(b.op_of(block.op_kv_store)->w[0], block.kv_gain);
    } else {
        CHECK_EQ(block.op_project, (rad_op)0);
        CHECK_EQ(block.op_kv_store, (rad_op)0);
        CHECK_EQ(b.weights[block.q_a.w - 1].d.shard, RAD_SHARD_NONE);
        CHECK_EQ(b.weights[block.q_a.w - 1].d.shape[0], 1536);
        CHECK_EQ(b.weights[block.kv_a.w - 1].d.shard, RAD_SHARD_NONE);
        CHECK_EQ(b.weights[block.kv_a.w - 1].d.shape[0], 512);
    }
    int32_t slots[4]{};
    RadKVGroupBatch kb{};
    kb.group = kv;
    kb.slot_mapping = slots;
    RadBatch batch{};
    batch.n_tok = 4;
    batch.kv = &kb;
    batch.n_kv_groups = 1;
    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &batch;
    block.prepare(&ctx, &batch);
    auto find_issue = [&](rad_op op) -> const RecIssue* {
        for (const auto& issue : ctx.issues)
            if (issue.op == op) return &issue;
        return nullptr;
    };
    if (fused) {
        const auto* proj = find_issue(block.op_project);
        REQUIRE(proj);
        REQUIRE_EQ(proj->opd.size(), (size_t)7);
        CHECK_EQ(proj->opd[0].handle, w.input.x);
        CHECK_EQ(proj->opd[1].handle, block.w_q_a);
        CHECK_EQ(proj->opd[2].handle, block.w_kv_a);
        CHECK_EQ(proj->opd[3].kind, RAD_OPK_NONE);
        CHECK_EQ(proj->opd[4].handle, w.q_raw);
        CHECK_EQ(proj->opd[5].handle, w.kv_raw);
        CHECK_EQ(proj->opd[6].kind, RAD_OPK_NONE);
        CHECK(find_issue(block.q_a.op) == nullptr);
        CHECK(find_issue(block.kv_a.op) == nullptr);
    } else {
        CHECK(find_issue(block.op_project) == nullptr);
        CHECK(find_issue(block.q_a.op) != nullptr);
        CHECK(find_issue(block.kv_a.op) != nullptr);
    }
    if (fused) {
        const auto* st = find_issue(block.op_kv_store);
        REQUIRE(st);
        REQUIRE_EQ(st->opd.size(), (size_t)5);
        CHECK_EQ(st->opd[0].handle, w.kv_raw);
        CHECK_EQ(st->opd[1].kind, RAD_OPK_WEIGHT);
        CHECK_EQ(st->opd[1].handle, block.kv_gain);
        CHECK_EQ(st->opd[2].handle, w.latent);
        CHECK(st->opd[3].raw == slots);
        CHECK_EQ(st->opd[4].kind, RAD_OPK_KV);
        CHECK_EQ(st->opd[4].handle, kv);
        CHECK(find_issue(block.op_kv_norm) == nullptr);
        CHECK(find_issue(block.op_store) == nullptr);
    } else {
        const auto* norm = find_issue(block.op_kv_norm);
        REQUIRE(norm);
        CHECK_EQ(norm->opd[0].handle, w.kv_raw);
        CHECK_EQ(norm->opd[2].handle, w.latent);
        const auto* store = find_issue(block.op_store);
        REQUIRE(store);
        CHECK_EQ(store->opd[0].handle, w.latent);
        CHECK_EQ(store->opd[0].cols, 256);
        CHECK_EQ(store->opd[1].offset, 256);
        CHECK_EQ(store->opd[1].cols, 256);
        CHECK(store->opd[2].raw == slots);
    }
    const auto before = issued_ops(b, ctx);
    CHECK(std::find(before.begin(), before.end(), "mla_attn") == before.end());
    block.finish(&ctx, &batch);
    const auto* attn = find_issue(block.core.op_attn);
    REQUIRE(attn);
    CHECK_EQ(attn->opd[2].handle, w.core.selected);
    CHECK_EQ(ctx.issues.back().op, block.op_ar);
}

TEST(glm_mla_stores_one_normalized_latent_and_exposes_q_lora_before_sparse_attention) {
    for (int rank = 0; rank < 4; ++rank)
        for (const bool fused : { true, false }) check_glm_mla_rank(rank, fused);
}

/* The same block at --kv-cache-dtype i6r (abi/rad_kv_i4r.h): the latent group is the rotated int6
 * cache, the normalized-latent store is the pair (rmsnorm, then kv_store of the two 256-wide
 * halves) because the fused rmsnorm_kv_store is declared for bf16, fp8 and i8 only, the streamed
 * store is declared beside it, and every mla_attn names i6r. The device rows are plugin/glm's
 * glm_mla_attn_i6rkv and libr4d's kv_store_i6r / kv_store_streamed_i6r. */
TEST(glm_mla_i6r_runs_the_store_pair_and_names_the_rotated_cache) {
    using namespace rad::arch;
    RadBuilder b;
    b.kv_block = 4;
    Names nm("");
    Geom g{};
    g.n_embd = 4096;
    g.max_tok = 32;
    g.world = 4;
    g.rank = 1;
    g.kv_dtype = "i6r";
    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_FULL;
    kd.dtype = RAD_I6R;
    kd.n_head_kv = 1;
    kd.head_dim = 256;
    const auto kv = rad_decl_kv_group(&b, "latent", &kd);
    auto buf = [&](const char* name, int64_t n) { return decl_b(&b, name, RAD_BF16, { 32, n }); };
    GlmMla::Wire w;
    w.input.x = buf("input", 4096);
    w.q_raw = buf("q_raw", 1536);
    w.kv_raw = buf("kv_raw", 512);
    w.q_low.x = buf("q_low", 1536);
    w.latent = buf("latent_out", 512);
    w.out = buf("out", 4096);
    REQUIRE_EQ(w.input.declare_qs(&b, nm, g, "input", 4096), RAD_OK);
    REQUIRE_EQ(w.q_low.declare_qs(&b, nm, g, "q_low", 1536), RAD_OK);
    w.core.q = buf("q", 16384);
    w.core.q_latent = decl_b(&b, "q_latent", RAD_BF16, { 32, 16, 512 });
    w.core.attn_latent = decl_b(&b, "attn_latent", RAD_BF16, { 32, 16, 512 });
    w.core.out = buf("expanded", 4096);
    w.attn.x = w.core.out;
    REQUIRE_EQ(w.attn.declare_qs(&b, nm, g, "expanded", 4096), RAD_OK);
    w.core.selected = decl_b(&b, "selected", RAD_I32, { 32, 513 });
    w.core.length = decl_b(&b, "length", RAD_I32, { 32 });
    GlmMla block;
    REQUIRE_EQ(block.declare(&b, nm, g, 3, w, "attn", kv), RAD_OK);
    /* The fused store is not declared: the i6r row is kv_store's, and the pair is what runs. */
    CHECK_EQ(block.op_kv_store, (rad_op)0);
    const RecOp* norm = b.op_of(block.op_kv_norm);
    REQUIRE(norm != nullptr);
    CHECK_EQ(norm->op, std::string("rmsnorm"));
    const RecOp* store = b.op_of(block.op_store);
    REQUIRE(store != nullptr);
    CHECK_EQ(store->op, std::string("kv_store"));
    CHECK_EQ(std::string(pstr(store, "kv_dtype")), std::string("i6r"));
    CHECK_EQ(pint(store, "head_dim"), 256);
    CHECK_EQ(pint(store, "block_size"), 4);
    const RecOp* stream = b.op_of(block.op_store_stream);
    REQUIRE(stream != nullptr);
    CHECK_EQ(stream->op, std::string("kv_store_streamed"));
    CHECK_EQ(std::string(pstr(stream, "kv_dtype")), std::string("i6r"));
    const RecOp* attn = b.op_of(block.core.op_attn);
    REQUIRE(attn != nullptr);
    CHECK_EQ(attn->op, std::string("mla_attn"));
    CHECK_EQ(std::string(pstr(attn, "kv_dtype")), std::string("i6r"));
    CHECK_EQ(pint(attn, "block_size"), 4);
    CHECK_EQ(pint(attn, "latent_dim"), 512);
    int32_t slots[4]{};
    RadKVGroupBatch kb{};
    kb.group = kv;
    kb.slot_mapping = slots;
    RadBatch batch{};
    batch.n_tok = 4;
    batch.kv = &kb;
    batch.n_kv_groups = 1;
    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &batch;
    block.prepare(&ctx, &batch);
    /* The store is the pair: the norm into the latent, then kv_store of its two halves (the q_b
     * projection runs between them, as with every unfused store). */
    auto at = [&](rad_op op) {
        for (size_t i = 0; i < ctx.issues.size(); ++i)
            if (ctx.issues[i].op == op) return (int)i;
        return -1;
    };
    const int norm_i = at(block.op_kv_norm), store_i = at(block.op_store);
    CHECK(norm_i >= 0);
    CHECK(store_i > norm_i);
    if (norm_i >= 0 && store_i > norm_i) {
        CHECK_EQ(ctx.issues[(size_t)store_i].opd[0].cols, 256);
        CHECK_EQ(ctx.issues[(size_t)store_i].opd[1].offset, 256);   /* the latent's second half */
        CHECK_EQ(ctx.issues[(size_t)store_i].opd[1].cols, 256);
    }
    block.finish(&ctx, &batch);
    const auto ops = issued_ops(b, ctx);
    CHECK_EQ(std::count(ops.begin(), ops.end(), "mla_attn"), 1);
}

/* One rank's KDA declaration and prefill step, with the fused down-projection where `fused` is
 * true and the three separate linears where the op is undeclared. */
static void check_glm_kda_rank(int rank, bool fused) {
    using namespace rad::arch;
    RadBuilder b;
    if (!fused) b.undeclared = { "gemm_nt_multi" };
    Names nm("");
    Geom g{};
    g.n_embd = 4096;
    g.max_tok = 32;
    g.world = 4;
    g.rank = rank;
    g.max_spec = 3;
    RadKVGroupDecl sd{};
    sd.kind = RAD_KV_LINEAR;
    sd.dtype = RAD_F32;
    sd.n_head_kv = 16;
    sd.state_dim[0] = sd.state_dim[1] = 128;
    RadKVGroupDecl cd{};
    cd.kind = RAD_KV_CONV;
    cd.dtype = RAD_BF16;
    cd.n_head_kv = 1;
    cd.head_dim = 6144;
    cd.conv_width = 4;
    const auto state = rad_decl_kv_group(&b, "state", &sd),
               history = rad_decl_kv_group(&b, "conv", &cd);
    auto buf = [&](const char* name, int64_t width) {
        return decl_b(&b, name, RAD_BF16, { 32, width });
    };
    GlmKda::Wire w;
    w.input = buf("input", 4096);
    w.forget_low = buf("forget_low", 128);
    w.gate_low = buf("gate_low", 128);
    w.out = buf("out", 4096);
    w.core.qkv = buf("qkv", 6144);
    w.core.conv = buf("conv_out", 6144);
    w.core.a = buf("a", 2048);
    w.core.beta = buf("beta", 16);
    w.core.gate = buf("gate", 2048);
    w.core.out = buf("core_out", 2048);
    KdaState::Src src{ "attn.q_conv1d.weight", "attn.k_conv1d.weight", "attn.v_conv1d.weight",
                       "attn.A_log",           "attn.dt_bias",         "attn.o_norm.weight" };
    GlmKda block;
    REQUIRE_EQ(block.declare(&b, nm, g, 0, w, "attn", src, state, history), RAD_OK);
    CHECK_EQ(b.weights[block.qkv.w - 1].d.n_row_parts, 3);
    CHECK_EQ(b.weights[block.output.w - 1].d.shard, RAD_SHARD_COL);
    if (fused) {
        /* The three weights are declared as the separate linears would, with one op over them
         * and the three existing output buffers. */
        REQUIRE(block.op_low != 0);
        CHECK_EQ(b.op_of(block.op_low)->op, "gemm_nt_multi");
        CHECK_EQ(b.op_of(block.op_low)->w.size(), (size_t)3);
        CHECK_EQ(b.weights[block.w_beta - 1].name, "blk.0.attn_beta.weight");
        CHECK_EQ(b.weights[block.w_beta - 1].d.shard, RAD_SHARD_ROW);
        CHECK_EQ(b.weights[block.w_beta - 1].d.shape[0], 16);
        CHECK_EQ(b.weights[block.w_forget_a - 1].d.shard, RAD_SHARD_NONE);
        CHECK_EQ(b.weights[block.w_forget_a - 1].d.shape[0], 128);
        CHECK_EQ(b.weights[block.w_gate_a - 1].d.shard, RAD_SHARD_NONE);
        CHECK_EQ(b.weights[block.w_gate_a - 1].d.shape[0], 128);
        CHECK_EQ(block.beta.w, (rad_weight)0);
        CHECK_EQ(block.forget_a.w, (rad_weight)0);
        CHECK_EQ(block.gate_a.w, (rad_weight)0);
        /* The two up-projection weights, one op over the two low-rank outputs. */
        REQUIRE(block.op_up != 0);
        const RecOp* up = b.op_of(block.op_up);
        CHECK_EQ(up->op, "gemm_nt_multi");
        CHECK_EQ(up->w.size(), (size_t)2);
        CHECK_EQ(pint(up, "K"), 128);
        CHECK_EQ(pint(up, "N0"), 2048);
        CHECK_EQ(pint(up, "N1"), 2048);
        CHECK_EQ(pint(up, "src0"), 0);
        CHECK_EQ(pint(up, "src1"), 1);
        CHECK_EQ(b.weights[block.w_forget_b - 1].name, "blk.0.attn_forget_b.weight");
        CHECK_EQ(b.weights[block.w_forget_b - 1].d.shard, RAD_SHARD_ROW);
        CHECK_EQ(b.weights[block.w_forget_b - 1].d.shape[0], 2048);
        CHECK_EQ(b.weights[block.w_forget_b - 1].d.shape[1], 128);
        CHECK_EQ(b.weights[block.w_gate_b - 1].name, "blk.0.attn_gate_b.weight");
        CHECK_EQ(b.weights[block.w_gate_b - 1].d.shard, RAD_SHARD_ROW);
        CHECK_EQ(b.weights[block.w_gate_b - 1].d.shape[0], 2048);
        CHECK_EQ(block.forget_b.w, (rad_weight)0);
        CHECK_EQ(block.gate_b.w, (rad_weight)0);
    } else {
        CHECK_EQ(block.op_low, (rad_op)0);
        CHECK_EQ(block.op_up, (rad_op)0);
        CHECK_EQ(b.weights[block.forget_a.w - 1].d.shard, RAD_SHARD_NONE);
        CHECK_EQ(b.weights[block.gate_a.w - 1].d.shard, RAD_SHARD_NONE);
        CHECK_EQ(b.weights[block.forget_b.w - 1].d.shard, RAD_SHARD_ROW);
        CHECK_EQ(b.weights[block.gate_b.w - 1].d.shard, RAD_SHARD_ROW);
    }
    int32_t cu[] = { 0, 4 }, ctxlens[] = { 0 }, indices[] = { 0, 0, 0, 1, 1, 1 }, ci[] = { 0 };
    RadKVGroupBatch kv[2]{};
    kv[0].group = state;
    kv[0].state_index = indices;
    kv[0].state_index_pitch = 6;
    kv[1].group = history;
    kv[1].state_index = ci;
    RadBatch batch{};
    batch.phase = RAD_PHASE_PREFILL;
    batch.n_tok = 4;
    batch.n_seq = 1;
    batch.cu_seqlens = cu;
    batch.ctx_lens = ctxlens;
    batch.kv = kv;
    batch.n_kv_groups = 2;
    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &batch;
    block.step(&ctx, &batch);
    const auto ops = issued_ops(b, ctx);
    CHECK_EQ(std::count(ops.begin(), ops.end(), "gemm_nt"), fused ? 2 : 7);
    CHECK_EQ(std::count(ops.begin(), ops.end(), "gemm_nt_multi"), fused ? 2 : 0);
    CHECK_EQ(std::count(ops.begin(), ops.end(), "silu"), 0);
    if (fused) {
        /* qkv, the fused down-projection, the fused pair, conv, kda_update, norm, output,
         * all_reduce: three launches fewer than the five separate projections here. */
        REQUIRE_EQ(ctx.issues.size(), (size_t)8);
        CHECK_EQ(ctx.issues[0].op, block.qkv.op);
        CHECK_EQ(ctx.issues[1].op, block.op_low);
        REQUIRE_EQ(ctx.issues[1].opd.size(), (size_t)7);
        CHECK_EQ(ctx.issues[1].opd[0].handle, w.input);
        CHECK_EQ(ctx.issues[1].opd[1].handle, block.w_beta);
        CHECK_EQ(ctx.issues[1].opd[2].handle, block.w_forget_a);
        CHECK_EQ(ctx.issues[1].opd[3].handle, block.w_gate_a);
        CHECK_EQ(ctx.issues[1].opd[4].handle, w.core.beta);
        CHECK_EQ(ctx.issues[1].opd[5].handle, w.forget_low);
        CHECK_EQ(ctx.issues[1].opd[6].handle, w.gate_low);
        CHECK_EQ(ctx.issues[2].op, block.op_up);
        REQUIRE_EQ(ctx.issues[2].opd.size(), (size_t)8);
        CHECK_EQ(ctx.issues[2].opd[0].handle, w.forget_low);
        CHECK_EQ(ctx.issues[2].opd[1].handle, block.w_forget_b);
        CHECK_EQ(ctx.issues[2].opd[2].handle, block.w_gate_b);
        CHECK_EQ(ctx.issues[2].opd[3].kind, RAD_OPK_NONE);
        CHECK_EQ(ctx.issues[2].opd[4].handle, w.core.a);
        CHECK_EQ(ctx.issues[2].opd[5].handle, w.core.gate);
        CHECK_EQ(ctx.issues[2].opd[6].kind, RAD_OPK_NONE);
        CHECK_EQ(ctx.issues[2].opd[7].handle, w.gate_low);
        CHECK_EQ(ctx.issues[4].op, block.core.op_prefill);
        CHECK_EQ(ctx.issues[6].op, block.output.op);
        CHECK_EQ(ctx.issues[7].op, block.op_ar);
        CHECK_EQ(ctx.issues[7].opd[0].handle, w.out);
    } else {
        /* The five linears, in the order the recorded pass had before: the input's four readers,
         * then both up-projections. */
        REQUIRE_EQ(ctx.issues.size(), (size_t)11);
        CHECK_EQ(ctx.issues[2].op, block.forget_a.op);
        CHECK_EQ(ctx.issues[3].op, block.gate_a.op);
        CHECK_EQ(ctx.issues[4].op, block.forget_b.op);
        CHECK_EQ(ctx.issues[5].op, block.gate_b.op);
        CHECK_EQ(ctx.issues[9].op, block.output.op);
        CHECK_EQ(ctx.issues[10].op, block.op_ar);
        CHECK_EQ(ctx.issues[10].opd[0].handle, w.out);
    }
}

TEST(glm_kda_projects_local_heads_and_reduces_only_after_the_output_projection) {
    for (int rank = 0; rank < 4; ++rank)
        for (const bool fused : { true, false }) check_glm_kda_rank(rank, fused);
}

/* ==================================================================== the fusion's arithmetic
 *
 * One `gemm_nt_multi` over the shared input must give each slice the bytes `gemm_nt` gives that
 * linear alone. This holds the host kernels to it at the shapes the block declares, for the two
 * host libraries the engine can run: libref (the reference) and libavx (the host backend). */
namespace {

struct GemmFuseKernel {
    void* handle = nullptr;
    RadLaunchFn gemm_nt = nullptr;
    RadLaunchFn gemm_nt_multi = nullptr;
};

/* The library's kernel rows, through the plugin's own exports, or false. */
bool gemm_fuse_open(const char* lib, GemmFuseKernel* k) {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return false;
    const std::string path = std::string(home) + "/kernels/" + lib;
    k->handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!k->handle) {
        std::fprintf(stderr, "    cannot load %s: %s\n", path.c_str(), dlerror());
        return false;
    }
    auto open = (int (*)(void))dlsym(k->handle, "rad_plugin_open");
    if (open && open() < 0) return false;
    auto count = (int (*)(void))dlsym(k->handle, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(k->handle, "rad_kernel_at");
    if (!count || !at) return false;
    for (int i = 0; i < count(); ++i) {
        const RadKernelInfo* row = at(i);
        if (!row || !row->op) continue;
        if (!std::strcmp(row->op, "gemm_nt")) k->gemm_nt = row->launch;
        if (!std::strcmp(row->op, "gemm_nt_multi")) k->gemm_nt_multi = row->launch;
    }
    return true;
}

uint16_t gemm_fuse_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

RadTensor gemm_fuse_tensor(void* p, int64_t rows, int64_t cols) {
    RadTensor t{};
    t.data = p;
    t.dtype = RAD_BF16;
    t.rank = 2;
    t.shape[0] = rows;
    t.shape[1] = cols;
    t.stride[0] = cols;
    t.stride[1] = 1;
    return t;
}

/* One slice through the separate op: y = a @ b^T. */
int gemm_fuse_one(const GemmFuseKernel& k, const RadTensor& a, const RadTensor& b,
                  const RadTensor& y, int64_t M, int64_t N, int64_t K) {
    const RadParam ps[] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                            RAD_STR("dtype", "bf16") };
    const RadTensor ts[] = { a, b, y };
    RadArgs args{};
    args.t = ts;
    args.n_t = 3;
    args.p = ps;
    args.n_p = (int)(sizeof ps / sizeof ps[0]);
    args.world_size = 1;
    return k.gemm_nt(&args, nullptr);
}

/* The three slices through the fused op: one launch over the shared input. */
int gemm_fuse_multi(const GemmFuseKernel& k, const RadTensor& a, const RadTensor& b0,
                    const RadTensor& b1, const RadTensor& b2, const RadTensor& y0,
                    const RadTensor& y1, const RadTensor& y2, int64_t M, int64_t N0,
                    int64_t N1, int64_t N2, int64_t K) {
    const RadParam ps[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("N0", N0),
                            RAD_INT("N1", N1), RAD_INT("N2", N2), RAD_STR("dtype", "bf16") };
    const RadTensor ts[] = { a, b0, b1, b2, y0, y1, y2 };
    RadArgs args{};
    args.t = ts;
    args.n_t = 7;
    args.p = ps;
    args.n_p = (int)(sizeof ps / sizeof ps[0]);
    args.world_size = 1;
    return k.gemm_nt_multi(&args, nullptr);
}

/* The block's shapes at one `heads` (64 at one rank, 8 at eight) and one row count. Returns the
 * number of byte differences between the fused slices and the separate GEMMs. */
int gemm_fuse_check_kda(const GemmFuseKernel& k, int64_t M, int64_t heads) {
    const int64_t K = 4096, n[3] = { heads, 128, 128 };
    std::mt19937 rng((uint32_t)(M * 131 + heads));
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<uint16_t> a((size_t)(M * K)), b((size_t)((heads + 256) * K));
    for (auto& v : a) v = gemm_fuse_bf16(u(rng));
    for (auto& v : b) v = gemm_fuse_bf16(u(rng));
    std::vector<uint16_t> sep[3], fused[3];
    int64_t n0 = 0;
    const RadTensor at = gemm_fuse_tensor(a.data(), M, K);
    for (int i = 0; i < 3; ++i) {
        sep[i].assign((size_t)(M * n[i]), 0);
        fused[i].assign((size_t)(M * n[i]), 0);
        const RadTensor bt = gemm_fuse_tensor(b.data() + n0 * K, n[i], K);
        const int rc = gemm_fuse_one(k, at, bt, gemm_fuse_tensor(sep[i].data(), M, n[i]), M, n[i], K);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "    M=%lld heads=%lld: separate slice %d returned %d\n",
                         (long long)M, (long long)heads, i, rc);
            return 1;
        }
        n0 += n[i];
    }
    const int rc = gemm_fuse_multi(
        k, at, gemm_fuse_tensor(b.data(), n[0], K), gemm_fuse_tensor(b.data() + n[0] * K, n[1], K),
        gemm_fuse_tensor(b.data() + (n[0] + n[1]) * K, n[2], K),
        gemm_fuse_tensor(fused[0].data(), M, n[0]), gemm_fuse_tensor(fused[1].data(), M, n[1]),
        gemm_fuse_tensor(fused[2].data(), M, n[2]), M, n[0], n[1], n[2], K);
    if (rc != RAD_OK) {
        std::fprintf(stderr, "    M=%lld heads=%lld: gemm_nt_multi returned %d\n", (long long)M,
                     (long long)heads, rc);
        return 1;
    }
    int fails = 0;
    for (int i = 0; i < 3; ++i) {
        if (std::memcmp(sep[i].data(), fused[i].data(), sep[i].size() * 2)) {
            std::fprintf(stderr, "    M=%lld heads=%lld: slice %d (N=%lld) differs from gemm_nt\n",
                         (long long)M, (long long)heads, i, (long long)n[i]);
            ++fails;
        }
    }
    return fails;
}

/* Two slices through the fused op: the MLA pair's shape, where b2 and y2 are absent and the
 * seven-operand schema gets a null tensor for each. */
int gemm_fuse_multi_pair(const GemmFuseKernel& k, const RadTensor& a, const RadTensor& b0,
                         const RadTensor& b1, const RadTensor& y0, const RadTensor& y1,
                         int64_t M, int64_t N0, int64_t N1, int64_t K) {
    const RadParam ps[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("N0", N0),
                            RAD_INT("N1", N1), RAD_STR("dtype", "bf16") };
    const RadTensor ts[] = { a, b0, b1, RadTensor{}, y0, y1, RadTensor{} };
    RadArgs args{};
    args.t = ts;
    args.n_t = 7;
    args.p = ps;
    args.n_p = (int)(sizeof ps / sizeof ps[0]);
    args.world_size = 1;
    return k.gemm_nt_multi(&args, nullptr);
}

/* Two slices through the fused op over TWO activations: the KDA forget_b/gate_b pair, with
 * src0=0 and src1=1. b2 and y2 are absent; a1 is the trailing second input. */
int gemm_fuse_multi_pair2(const GemmFuseKernel& k, const RadTensor& a0, const RadTensor& a1,
                          const RadTensor& b0, const RadTensor& b1, const RadTensor& y0,
                          const RadTensor& y1, int64_t M, int64_t N0, int64_t N1, int64_t K) {
    const RadParam ps[] = { RAD_INT("M", M), RAD_INT("K", K), RAD_INT("N0", N0),
                            RAD_INT("N1", N1), RAD_STR("dtype", "bf16"), RAD_INT("src0", 0),
                            RAD_INT("src1", 1) };
    const RadTensor ts[] = { a0, b0, b1, RadTensor{}, y0, y1, RadTensor{}, a1 };
    RadArgs args{};
    args.t = ts;
    args.n_t = 8;
    args.p = ps;
    args.n_p = (int)(sizeof ps / sizeof ps[0]);
    args.world_size = 1;
    return k.gemm_nt_multi(&args, nullptr);
}

/* The MLA block's q_a (1536 x 4096) and kv_a (512 x 4096), both replicated, at one row count.
 * Returns the number of byte differences between the fused pair and the two separate GEMMs. */
int gemm_fuse_check_mla(const GemmFuseKernel& k, int64_t M) {
    const int64_t K = 4096, n[2] = { 1536, 512 };
    std::mt19937 rng((uint32_t)(M * 977 + 5));
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<uint16_t> a((size_t)(M * K)), b((size_t)((n[0] + n[1]) * K));
    for (auto& v : a) v = gemm_fuse_bf16(u(rng));
    for (auto& v : b) v = gemm_fuse_bf16(u(rng));
    std::vector<uint16_t> sep[2], fused[2];
    const RadTensor at = gemm_fuse_tensor(a.data(), M, K);
    for (int i = 0; i < 2; ++i) {
        sep[i].assign((size_t)(M * n[i]), 0);
        fused[i].assign((size_t)(M * n[i]), 0);
        const int64_t off = i == 0 ? 0 : n[0];
        const RadTensor bt = gemm_fuse_tensor(b.data() + off * K, n[i], K);
        const int rc = gemm_fuse_one(k, at, bt, gemm_fuse_tensor(sep[i].data(), M, n[i]), M, n[i], K);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "    M=%lld: separate MLA slice %d returned %d\n", (long long)M, i,
                         rc);
            return 1;
        }
    }
    const int rc = gemm_fuse_multi_pair(
        k, at, gemm_fuse_tensor(b.data(), n[0], K), gemm_fuse_tensor(b.data() + n[0] * K, n[1], K),
        gemm_fuse_tensor(fused[0].data(), M, n[0]), gemm_fuse_tensor(fused[1].data(), M, n[1]), M,
        n[0], n[1], K);
    if (rc != RAD_OK) {
        std::fprintf(stderr, "    M=%lld: the fused MLA pair returned %d\n", (long long)M, rc);
        return 1;
    }
    int fails = 0;
    for (int i = 0; i < 2; ++i) {
        if (std::memcmp(sep[i].data(), fused[i].data(), sep[i].size() * 2)) {
            std::fprintf(stderr, "    M=%lld: MLA slice %d (N=%lld) differs from gemm_nt\n",
                         (long long)M, i, (long long)n[i]);
            ++fails;
        }
    }
    return fails;
}

/* The KDA forget_b/gate_b pair: two width x 128 projections over two different low-rank
 * outputs. At each TP world's width (8192/4096/2048/1024), the fused pair must equal the two
 * separate gemm_nt calls byte for byte. */
int gemm_fuse_check_kda_up(const GemmFuseKernel& k, int64_t M, int64_t width) {
    const int64_t K = 128, n[2] = { width, width };
    std::mt19937 rng((uint32_t)(M * 313 + width));
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<uint16_t> a[2], b[2];
    for (int i = 0; i < 2; ++i) {
        a[i].resize((size_t)(M * K));
        b[i].resize((size_t)(n[i] * K));
        for (auto& v : a[i]) v = gemm_fuse_bf16(u(rng));
        for (auto& v : b[i]) v = gemm_fuse_bf16(u(rng));
    }
    std::vector<uint16_t> sep[2], fused[2];
    for (int i = 0; i < 2; ++i) {
        sep[i].assign((size_t)(M * n[i]), 0);
        fused[i].assign((size_t)(M * n[i]), 0);
        const int rc = gemm_fuse_one(k, gemm_fuse_tensor(a[i].data(), M, K),
                                     gemm_fuse_tensor(b[i].data(), n[i], K),
                                     gemm_fuse_tensor(sep[i].data(), M, n[i]), M, n[i], K);
        if (rc != RAD_OK) {
            std::fprintf(stderr, "    M=%lld width=%lld: separate up slice %d returned %d\n",
                         (long long)M, (long long)width, i, rc);
            return 1;
        }
    }
    const int rc = gemm_fuse_multi_pair2(
        k, gemm_fuse_tensor(a[0].data(), M, K), gemm_fuse_tensor(a[1].data(), M, K),
        gemm_fuse_tensor(b[0].data(), n[0], K), gemm_fuse_tensor(b[1].data(), n[1], K),
        gemm_fuse_tensor(fused[0].data(), M, n[0]), gemm_fuse_tensor(fused[1].data(), M, n[1]), M,
        n[0], n[1], K);
    if (rc != RAD_OK) {
        std::fprintf(stderr, "    M=%lld width=%lld: the fused up pair returned %d\n", (long long)M,
                     (long long)width, rc);
        return 1;
    }
    int fails = 0;
    for (int i = 0; i < 2; ++i) {
        if (std::memcmp(sep[i].data(), fused[i].data(), sep[i].size() * 2)) {
            std::fprintf(stderr, "    M=%lld width=%lld: up slice %d differs from gemm_nt\n",
                         (long long)M, (long long)width, i);
            ++fails;
        }
    }
    return fails;
}

}  /* namespace */

/* ==================================================================== the MLA store fusion */
namespace {

struct NormStoreKernel {
    void* handle = nullptr;
    RadLaunchFn rmsnorm = nullptr;
    RadLaunchFn kv_store = nullptr;
    RadLaunchFn fused = nullptr;
};

bool norm_store_open(const char* lib, NormStoreKernel* k) {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return false;
    const std::string path = std::string(home) + "/kernels/" + lib;
    k->handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!k->handle) return false;
    auto open = (int (*)(void))dlsym(k->handle, "rad_plugin_open");
    if (open && open() < 0) return false;
    auto count = (int (*)(void))dlsym(k->handle, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(k->handle, "rad_kernel_at");
    if (!count || !at) return false;
    for (int i = 0; i < count(); ++i) {
        const RadKernelInfo* row = at(i);
        if (!row || !row->op) continue;
        if (!std::strcmp(row->op, "rmsnorm")) k->rmsnorm = row->launch;
        if (!std::strcmp(row->op, "kv_store")) k->kv_store = row->launch;
        if (!std::strcmp(row->op, "rmsnorm_kv_store")) k->fused = row->launch;
    }
    return true;
}

/* rmsnorm [M,512] into y, then y's two 256-wide halves into the paged cache at one of bf16 /
 * fp8_e4m3 / i8. The fused launch must write the same y and the same whole cache as the two
 * separate launches. */
int norm_store_check(const NormStoreKernel& k, int64_t M, uint32_t cache_dtype) {
    const int64_t n = 512, hd = 256, kvh = 1, bs = 4;
    const int64_t nb = (M + bs - 1) / bs + 2;
    const bool i8 = cache_dtype == RAD_I8;
    const int64_t rowe = i8 ? 2 * hd + 4 : 2 * hd;
    const int64_t cbytes = nb * kvh * bs * rowe * (cache_dtype == RAD_BF16 ? 2 : 1);
    const char* cdt = cache_dtype == RAD_I8 ? "i8"
                    : cache_dtype == RAD_BF16 ? "bf16" : "fp8_e4m3";
    std::mt19937 rng((uint32_t)(M * 41 + (int64_t)cache_dtype));
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<uint16_t> x((size_t)(M * n));
    std::vector<float> gain((size_t)n);
    for (auto& v : x) v = gemm_fuse_bf16(u(rng));
    for (auto& v : gain) v = u(rng);
    std::vector<int32_t> slots((size_t)M);
    for (int64_t t = 0; t < M; ++t) slots[(size_t)t] = (int32_t)t;

    auto cache_tensor = [&](std::vector<uint8_t>& c) {
        RadTensor t{};
        t.data = c.data();
        t.dtype = cache_dtype;
        t.rank = 4;
        t.shape[0] = nb; t.shape[1] = kvh; t.shape[2] = bs; t.shape[3] = rowe;
        int64_t s = 1;
        for (int d = 3; d >= 0; --d) { t.stride[d] = s; s *= t.shape[d]; }
        return t;
    };
    auto run = [&](bool fused, std::vector<uint16_t>* y, std::vector<uint8_t>* cache) {
        y->assign((size_t)(M * n), 0);
        cache->assign((size_t)cbytes, 0);
        std::mt19937 crng((uint32_t)(cbytes + M));
        for (auto& v : *cache) v = (uint8_t)(crng() & 0xff);
        RadTensor xt = gemm_fuse_tensor(x.data(), M, n);
        RadTensor wt{};
        wt.data = gain.data(); wt.dtype = RAD_F32; wt.rank = 1;
        wt.shape[0] = n; wt.stride[0] = 1;
        RadTensor yt = gemm_fuse_tensor(y->data(), M, n);
        RadTensor st{};
        st.data = slots.data(); st.dtype = RAD_I32; st.rank = 1;
        st.shape[0] = M; st.stride[0] = 1;
        RadTensor ct = cache_tensor(*cache);
        if (fused) {
            const RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("head_dim", hd),
                                    RAD_INT("n_head_kv", kvh), RAD_INT("block_size", bs),
                                    RAD_STR("kv_dtype", cdt), RAD_F64("eps", 1e-5),
                                    RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16") };
            const RadTensor ts[] = { xt, wt, yt, st, ct };
            RadArgs a{};
            a.t = ts; a.n_t = 5; a.p = ps;
            a.n_p = (int)(sizeof ps / sizeof ps[0]); a.world_size = 1;
            return k.fused(&a, nullptr);
        }
        const RadParam np[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_F64("eps", 1e-5),
                                RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16") };
        const RadTensor nt[] = { xt, wt, yt };
        RadArgs na{};
        na.t = nt; na.n_t = 3; na.p = np;
        na.n_p = (int)(sizeof np / sizeof np[0]); na.world_size = 1;
        int rc = k.rmsnorm(&na, nullptr);
        if (rc < 0) return rc;
        RadTensor kk = yt, vv = yt;
        kk.rank = vv.rank = 2;
        kk.shape[0] = vv.shape[0] = M;
        kk.shape[1] = vv.shape[1] = hd;
        kk.stride[0] = vv.stride[0] = n;
        kk.stride[1] = vv.stride[1] = 1;
        vv.data = (uint8_t*)yt.data + rad_dtype_bytes(yt.dtype, hd);
        const RadParam sp[] = { RAD_INT("M", M), RAD_INT("head_dim", hd),
                                RAD_INT("n_head_kv", kvh), RAD_INT("block_size", bs),
                                RAD_STR("kv_dtype", cdt) };
        const RadTensor stt[] = { kk, vv, st, ct };
        RadArgs sa{};
        sa.t = stt; sa.n_t = 4; sa.p = sp;
        sa.n_p = (int)(sizeof sp / sizeof sp[0]); sa.world_size = 1;
        return k.kv_store(&sa, nullptr);
    };

    std::vector<uint16_t> y_sep, y_fused;
    std::vector<uint8_t> c_sep, c_fused;
    if (run(false, &y_sep, &c_sep) != RAD_OK || run(true, &y_fused, &c_fused) != RAD_OK) {
        std::fprintf(stderr, "    M=%lld dtype=%u: a store launch returned an error\n",
                     (long long)M, cache_dtype);
        return 1;
    }
    int fails = 0;
    if (std::memcmp(y_sep.data(), y_fused.data(), y_sep.size() * 2)) {
        std::fprintf(stderr, "    M=%lld dtype=%u: the fused y differs from rmsnorm's\n",
                     (long long)M, cache_dtype);
        ++fails;
    }
    if (std::memcmp(c_sep.data(), c_fused.data(), c_sep.size())) {
        std::fprintf(stderr, "    M=%lld dtype=%u: the fused cache differs from kv_store's\n",
                     (long long)M, cache_dtype);
        ++fails;
    }
    return fails;
}

}  /* namespace */

TEST(mla_fused_rmsnorm_kv_store_is_bit_identical_to_the_two_separate_ops) {
    for (const char* lib : { "libref.so", "libavx.so" }) {
        NormStoreKernel k;
        if (!norm_store_open(lib, &k) || !k.fused || !k.rmsnorm || !k.kv_store)
            ARTIFACT_MISSING(std::string(lib) + "'s rmsnorm_kv_store");
        for (const int64_t M : { (int64_t)1, (int64_t)4, (int64_t)9, (int64_t)32, (int64_t)65 })
            for (const uint32_t dt : { (uint32_t)RAD_BF16, (uint32_t)RAD_F8E4M3, (uint32_t)RAD_I8 })
                CHECK_EQ(norm_store_check(k, M, dt), 0);
    }
}

TEST(rmsnorm_kv_store_rejects_invalid_y_rank_and_stride) {
    for (const char* lib : { "libref.so", "libavx.so" }) {
        NormStoreKernel k;
        if (!norm_store_open(lib, &k) || !k.fused)
            ARTIFACT_MISSING(std::string(lib) + "'s rmsnorm_kv_store");
        const int64_t M = 2, n = 512, hd = 256, kvh = 1, bs = 4, nb = 3;
        std::vector<uint16_t> x((size_t)(M * n), 0x3f80u);
        std::vector<float> gain((size_t)n, 1.0f);
        std::vector<uint16_t> y((size_t)(M * n * 2), 0xbeefu);
        std::vector<int32_t> slots = { 0, 1 };
        std::vector<uint16_t> cache((size_t)(nb * kvh * bs * 2 * hd), 0);
        RadTensor xt = gemm_fuse_tensor(x.data(), M, n);
        RadTensor wt{};
        wt.data = gain.data(); wt.dtype = RAD_F32; wt.rank = 1;
        wt.shape[0] = n; wt.stride[0] = 1;
        RadTensor st{};
        st.data = slots.data(); st.dtype = RAD_I32; st.rank = 1;
        st.shape[0] = M; st.stride[0] = 1;
        RadTensor ct{};
        ct.data = cache.data(); ct.dtype = RAD_BF16; ct.rank = 4;
        ct.shape[0] = nb; ct.shape[1] = kvh; ct.shape[2] = bs; ct.shape[3] = 2 * hd;
        ct.stride[3] = 1; ct.stride[2] = 2 * hd; ct.stride[1] = bs * 2 * hd;
        ct.stride[0] = kvh * bs * 2 * hd;
        const RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("head_dim", hd),
                                RAD_INT("n_head_kv", kvh), RAD_INT("block_size", bs),
                                RAD_STR("kv_dtype", "bf16"), RAD_F64("eps", 1e-5),
                                RAD_F64("wadd", 0.0), RAD_STR("dtype", "bf16") };

        /* Non-unit inner stride on y must be rejected before rmsnorm mutates y. */
        RadTensor yt = gemm_fuse_tensor(y.data(), M, n);
        yt.stride[0] = n * 2;
        yt.stride[1] = 2;
        const RadTensor ts_stride[] = { xt, wt, yt, st, ct };
        RadArgs a{};
        a.t = ts_stride; a.n_t = 5; a.p = ps;
        a.n_p = (int)(sizeof(ps) / sizeof(ps[0])); a.world_size = 1;
        CHECK_EQ(k.fused(&a, nullptr), (int)RAD_E_STRIDE);
        CHECK_EQ((int)y[0], 0xbeef);

        /* Rank-1 y must be rejected with RAD_E_SHAPE before rmsnorm mutates y. */
        RadTensor y1{};
        y1.data = y.data(); y1.dtype = RAD_BF16; y1.rank = 1;
        y1.shape[0] = M * n; y1.stride[0] = 1;
        const RadTensor ts_rank[] = { xt, wt, y1, st, ct };
        a.t = ts_rank;
        CHECK_EQ(k.fused(&a, nullptr), (int)RAD_E_SHAPE);
        CHECK_EQ((int)y[0], 0xbeef);
    }
}

TEST(kda_fused_down_projection_is_bit_identical_to_the_three_separate_gemms) {
    for (const char* lib : { "libref.so", "libavx.so" }) {
        GemmFuseKernel k;
        if (!gemm_fuse_open(lib, &k) || !k.gemm_nt_multi || !k.gemm_nt)
            ARTIFACT_MISSING(std::string(lib) + "'s gemm_nt_multi");
        for (const int64_t heads : { (int64_t)64, (int64_t)32, (int64_t)16, (int64_t)8 })
            for (const int64_t M : { (int64_t)1, (int64_t)4, (int64_t)9, (int64_t)32, (int64_t)65 })
                CHECK_EQ(gemm_fuse_check_kda(k, M, heads), 0);
    }
}

TEST(mla_fused_q_a_kv_a_are_bit_identical_to_the_two_separate_gemms) {
    for (const char* lib : { "libref.so", "libavx.so" }) {
        GemmFuseKernel k;
        if (!gemm_fuse_open(lib, &k) || !k.gemm_nt_multi || !k.gemm_nt)
            ARTIFACT_MISSING(std::string(lib) + "'s gemm_nt_multi");
        for (const int64_t M : { (int64_t)1, (int64_t)4, (int64_t)9, (int64_t)32, (int64_t)65 })
            CHECK_EQ(gemm_fuse_check_mla(k, M), 0);
    }
}

TEST(kda_fused_up_projections_are_bit_identical_to_the_two_separate_gemms) {
    for (const char* lib : { "libref.so", "libavx.so" }) {
        GemmFuseKernel k;
        if (!gemm_fuse_open(lib, &k) || !k.gemm_nt_multi || !k.gemm_nt)
            ARTIFACT_MISSING(std::string(lib) + "'s gemm_nt_multi");
        for (const int64_t width : { (int64_t)8192, (int64_t)4096, (int64_t)2048, (int64_t)1024 })
            for (const int64_t M : { (int64_t)1, (int64_t)4, (int64_t)9, (int64_t)32, (int64_t)65 })
                CHECK_EQ(gemm_fuse_check_kda_up(k, M, width), 0);
    }
}

TEST(kda_state_core_splits_mixed_batches_and_preserves_absolute_prefill_offsets) {
    using namespace rad::arch;
    RadBuilder b;
    Names nm("");
    Geom g{};
    g.n_embd = 4096;
    g.max_tok = 32;
    g.world = 4;
    g.max_spec = 3;
    RadKVGroupDecl sd{};
    sd.kind = RAD_KV_LINEAR;
    sd.dtype = RAD_F32;
    sd.n_head_kv = 16;
    sd.state_dim[0] = sd.state_dim[1] = 128;
    RadKVGroupDecl cd{};
    cd.kind = RAD_KV_CONV;
    cd.dtype = RAD_BF16;
    cd.n_head_kv = 1;
    cd.head_dim = 6144;
    cd.conv_width = 4;
    const rad_kvgroup st = rad_decl_kv_group(&b, "state", &sd),
                      cv = rad_decl_kv_group(&b, "conv", &cd);
    KdaState::Wire w;
    w.qkv = decl_b(&b, "qkv", RAD_BF16, { 32, 6144 });
    w.conv = decl_b(&b, "filtered", RAD_BF16, { 32, 6144 });
    w.a = decl_b(&b, "a", RAD_BF16, { 32, 2048 });
    w.beta = decl_b(&b, "beta", RAD_BF16, { 32, 16 });
    w.gate = decl_b(&b, "gate", RAD_BF16, { 32, 2048 });
    w.out = decl_b(&b, "out", RAD_BF16, { 32, 16, 128 });
    KdaState::Src src{ "attn.q_conv1d.weight", "attn.k_conv1d.weight", "attn.v_conv1d.weight",
                       "attn.A_log",           "attn.dt_bias",         "attn.o_norm.weight" };
    KdaState block;
    KdaState::Config cfg;
    REQUIRE_EQ(block.declare(&b, nm, g, 0, st, cv, cfg, w, src), RAD_OK);
    CHECK_EQ(b.weights[block.taps - 1].d.n_row_parts, 3);
    for (int p = 0; p < 3; ++p) CHECK_EQ(b.weights[block.taps - 1].d.row_parts[p], 2048);
    CHECK_EQ(b.weights[block.bias - 1].d.shape[0], 2048);
    for (rad_op op : { block.op_prefill, block.op_verify }) {
        bool found = false;
        for (const auto& p : b.ops[op - 1].p)
            if (p.key == "state_form") {
                CHECK_EQ(p.sval, std::string("anchor"));
                found = true;
            }
        CHECK(found);
    }
    int32_t cu[] = { 0, 3, 8 }, ctxlens[] = { 11, 0 }, accepted[] = { 2, 1 };
    int32_t indices[] = { 0, 0, 0, 2, 2, 2, 1, 1, 1, 3, 3, 3 }, conv_indices[] = { 0, 1 };
    RadKVGroupBatch kv[2]{};
    kv[0].group = st;
    kv[0].state_index = indices;
    kv[0].state_index_pitch = 6;
    kv[1].group = cv;
    kv[1].state_index = conv_indices;
    kv[1].state_index_pitch = 1;
    RadBatch batch{};
    batch.phase = RAD_PHASE_MIXED;
    batch.n_tok = 8;
    batch.n_seq = 2;
    batch.n_seq_decode = 1;
    batch.n_tok_decode = 3;
    batch.cu_seqlens = cu;
    batch.ctx_lens = ctxlens;
    batch.num_accepted = accepted;
    batch.kv = kv;
    batch.n_kv_groups = 2;
    RadCtx ctx;
    ctx.b = &b;
    ctx.batch = &batch;
    block.step(&ctx, &batch);
    REQUIRE_EQ(ctx.issues.size(), (size_t)5);
    CHECK_EQ(ctx.issues[0].op, block.op_conv);
    CHECK_EQ(ctx.issues[0].n, 3);
    CHECK_EQ(ctx.issues[1].op, block.op_verify);
    CHECK_EQ(ctx.issues[1].opd[0].cols, 2048);
    CHECK_EQ(ctx.issues[1].opd[1].offset, 2048);
    CHECK_EQ(ctx.issues[1].opd[2].offset, 4096);
    CHECK_EQ(ctx.issues[2].op, block.op_conv);
    CHECK_EQ(ctx.issues[2].n, 8);
    CHECK(ctx.issues[2].opd[3].raw == cu + 1);
    CHECK_EQ(ctx.issues[2].opd[7].kind, RAD_OPK_NONE);
    CHECK_EQ(ctx.issues[3].op, block.op_prefill);
    CHECK(ctx.issues[3].opd[8].raw == indices + 6);
    CHECK(ctx.issues[3].opd[9].raw == cu + 1);
    CHECK_EQ(ctx.issues[3].opd[0].offset, 0);
    CHECK_EQ(ctx.issues[3].opd[0].rows, 8);
    CHECK_EQ(ctx.issues[4].op, block.op_norm);
}

/* ==================================================================== the pinned graph and steps */

/* GLM declares and steps the pinned graph and launches at one and eight ranks: a 4096-row prefill
 * after history, a mixed step, a decode step, a verify and its draft passes, at eight in both
 * MLA forms. */
/* An IQ8R trunk with IQR experts declares at every rank count, its experts whole at one and two
 * ranks and split by width at four and eight (as MXFP4's are), with rotated int8 pairs at the trunk's 256 and the routed arm's 128, and KDA, the indexer and the router as they
 * were. Where the norms cannot write the codes (a CPU engine), each linear quantises the bf16 plane
 * and the routed arm takes its own rotated copy of the block input. */
TEST(glm53_v2_declares_an_iq8r_trunk_with_iqr_experts) {
    const RadModelMeta meta = glm_meta();
    for (const int max_spec : { 0, 3 })
        for (const bool fed : { true, false })
            for (const int world : { 1, 2, 4, 8 }) {
                GlmRig rig = GlmRig::v2(0, world, max_spec);
                RadBuilder& b = rig.b;
                RadBuildCtx& ctx = rig.ctx;
                if (!fed) b.undeclared = { "rmsnorm_had_quant_i8g" };
                REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
                CHECK(glm_maps_are_unique(b));
                const int64_t T = 256;
                const RecBuf* nq = find_b(b, "normalized.q8");
                const RecBuf* ns = find_b(b, "normalized.s8");
                REQUIRE(nq && ns);
                CHECK_EQ(nq->d.dtype, (uint32_t)RAD_I8);
                CHECK_EQ(ns->d.shape[1], 4096 / 256);
                /* The E4M3 pair only where the norm cannot write the codes. */
                CHECK_EQ(find_b(b, "normalized.q") != nullptr, !fed);
                const RecBuf* eq = find_b(b, "expert_ff.q8");
                const RecBuf* es = find_b(b, "expert_ff.s8");
                REQUIRE(eq && es);
                CHECK_EQ(eq->d.shape[0], 8 * T);
                const int64_t FE = world <= 2 ? 2048 : 2048 / world;  /* split by width from four */
                CHECK_EQ(eq->d.shape[1], FE);
                CHECK_EQ(es->d.shape[1], FE / 128);
                CHECK(find_b(b, "expert_ff.q") == nullptr);
                CHECK_EQ(find_b(b, "normalized_rot.q8") != nullptr, !fed);
                for (const char* n : { "q_low.q8", "expanded.q8", "dense_ff.q8", "shared_ff.q8" })
                    CHECK(find_b(b, n) != nullptr);
                for (const char* n : { "expanded.q", "dense_ff.q", "shared_ff.q" })
                    CHECK(find_b(b, n) == nullptr);
                /* The trunk's int8 GEMMs are IQ8R's; KDA's projections stay bf16 GEMMs. */
                int iq8r = 0;
                for (const auto& o : b.ops)
                    if (o.op == "gemm_nt_q" && pstr(&o, "dtype") == "i8a8h") {
                        CHECK_EQ(pint(&o, "group"), 256);
                        ++iq8r;
                    }
                /* 3 dense x 2 + (11 or 12) MLA x 4 + (42 or 43) shared x 2. */
                const int n_mla = max_spec > 0 ? 12 : 11;
                const int n_routed = max_spec > 0 ? 43 : 42;
                CHECK_EQ(iq8r, 3 * 2 + n_mla * 4 + n_routed * 2);
                CHECK(count_op(b, "swiglu_clamped_had_quant_i8g") >= 3 + 2 * n_routed);
                CHECK(count_op(b, "moe_gemm_q") > 0);
                CHECK(count_op(b, "gemm_nt") > 0);
                CHECK(find_op(b, "quant_act_fp8") == nullptr);
                /* A mixed step (two decode rows beside a 200-row prefill chunk) issues every op with
                 * the int8 pairs written before they are read. */
                auto k = kit(b, { 1, 1 }, { 200 }, 300);
                if (max_spec > 0) {
                    auto hp = history_pass(b, *k);
                    auto cp = context_pass(b, *k);
                    auto rp = round_pass(b, k->b.n_seq, 2);
                    auto passes = run_passes(b, glm5next::step, { k.get(), hp.get(), rp.get() }, 0, world);
                    CHECK_PASSES(b, passes);
                    auto ctx_passes = run_passes(b, glm5next::step, { k.get(), cp.get() }, 0, world);
                    CHECK_PASSES(b, ctx_passes);
                } else {
                    auto passes = run_passes(b, glm5next::step, { k.get() }, 0, world);
                    CHECK_PASSES(b, passes);
                }
            }
}

/* A protected bf16 expert pair among IQR experts is declared at the expert's own width (2048),
 * not the dense layers' (12288), on one card where the experts are declared as one width slice. */
TEST(glm53_v2_protected_experts_take_the_expert_width) {
    const RadModelMeta meta = glm_meta();
    RadBuilder b;
    b.kv_block = 4;
    const RadEncoding bf = rad_enc_plain(RAD_BF16);
    b.encs = { { "blk.3.ffn_gate_up_exps.0.", bf }, { "blk.3.ffn_down_exps.0.", bf },
               { "blk.3.ffn_gate_up_exps.1.", bf }, { "blk.3.ffn_down_exps.1.", bf } };
    for (const auto& e : glm_v2_encs(glm_iqr())) b.encs.push_back(e);
    RadBuildCtx ctx = spec_ctx(0, 1, 0);
    ctx.max_tok = 256;
    ctx.max_seqs = 4;
    ctx.max_ctx = 32768;
    REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
    const RecWeight* gu = find_w(b, "blk.3.ffn_gate_up_exps.0.weight");
    const RecWeight* dn = find_w(b, "blk.3.ffn_down_exps.1.weight");
    REQUIRE(gu && dn);
    CHECK_EQ(gu->d.shape[0], 2 * 2048);
    CHECK_EQ(dn->d.shape[1], 2048);
}

/* An IQ8R trunk's experts read its rotated int8 codes, so bf16 or unrotated experts beside it, and
 * IQR experts beside a bf16 trunk, are refused; so is the MLA row form, which views int8 weights. */
/* The 2.x container's latent cache at each --kv-cache-dtype: bf16 (default and stated), fp8 and the
 * int8 row. Only the latent group narrows, at head_dim 256 and blocks of 4 on every rank; every MLA
 * layer's store and its head-form attention name the cache (the attention states no kv_dtype at
 * bf16, the op it always declared); the index tail, the DSA index and the KDA groups keep theirs.
 * IQ8R serves the head form and no MTP layer, so 11 stores and 11 attentions a rank. f16 is
 * refused. */
TEST(glm53_v2_kv_cache_dtype_narrows_the_latent_group_only) {
    const RadModelMeta meta = glm_meta();
    struct Want { int dtype; uint32_t group; const char* store; const char* attn; };
    const Want wants[] = {
        { (int)RAD_DT_INVALID, RAD_BF16, "bf16", "<absent>" },
        { (int)RAD_BF16, RAD_BF16, "bf16", "<absent>" },
        { (int)RAD_F8E4M3, RAD_F8E4M3, "fp8_e4m3", "fp8_e4m3" },
        { (int)RAD_I8, RAD_I8, "i8", "i8" },
        /* The rotated int6 cache (abi/rad_kv_i4r.h): 388-byte rows, read by plugin/glm's
         * glm_mla_attn_i6rkv and written by libr4d's kv_store_i6r. */
        { (int)RAD_I6R, RAD_I6R, "i6r", "i6r" },
    };
    for (const int max_spec : { 0, 3 })
        for (const Want& w : wants)
            for (const int world : { 1, 4, 8 })
                for (int rank = 0; rank < world; rank += world > 1 ? world - 1 : 1) {
                    GlmRig rig = GlmRig::v2(rank, world, max_spec);
                    RadBuilder& b = rig.b;
                    RadBuildCtx& ctx = rig.ctx;
                    ctx.kv_dtype = w.dtype;
                    REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
                    std::map<std::string, RadKVGroupDecl> groups;
                    for (const auto& g : b.kv_groups) groups[g.name] = g.d;
                    CHECK_EQ(groups["kv_latent"].dtype, w.group);
                    CHECK_EQ(groups["kv_latent"].head_dim, 256);
                    CHECK_EQ(groups["kv_latent"].n_head_kv, 1);
                    CHECK_EQ(groups["kv_index_tail"].dtype, (uint32_t)RAD_BF16);
                    CHECK_EQ(groups["kv_dsa_index"].dtype, (uint32_t)RAD_U8);
                    CHECK_EQ(groups["kv_kda"].dtype, (uint32_t)RAD_F32);
                    CHECK_EQ(groups["kv_kda_conv"].dtype, (uint32_t)RAD_BF16);
                    int stores = 0, attns = 0;
                    for (const auto& o : b.ops) {
                        if (o.op == "kv_store" || o.op == "kv_store_streamed") {
                            ++stores;
                            CHECK_EQ(pstr(&o, "kv_dtype"), w.store);
                        }
                        if (o.op == "mla_attn") {
                            ++attns;
                            CHECK_EQ(pstr(&o, "kv_dtype"), w.attn);
                            CHECK_EQ(pint(&o, "block_size"), 4);
                        }
                    }
                    const int n_mla = max_spec > 0 ? 12 : 11;
                    CHECK(stores >= n_mla);
                    CHECK_EQ(attns, n_mla);
                }
    GlmRig rig = GlmRig::v2(0, 4, 0);
    RadBuilder& b = rig.b;
    RadBuildCtx& ctx = rig.ctx;
    ctx.kv_dtype = RAD_F16;
    CHECK_EQ(glm5next::declare(&b, &meta, &ctx), RAD_E_UNSUPPORTED);
    /* The rotated int4 cache has no MLA device row, so the deploy-time dtype check refuses it by
     * name rather than declaring a cache nothing reads. */
    ctx.kv_dtype = RAD_I4R;
    CHECK_EQ(glm5next::declare(&b, &meta, &ctx), RAD_E_UNSUPPORTED);
}

/* The clamped SwiGLU in front of an int8 consumer is one swiglu_clamped_had_quant_i8g where a loaded
 * library declares it (the GLM kernel plugin), at the consumer's group: 128 for the routed and
 * shared experts, IQ8R's 256 for the dense down projections. Where none does, it is the pair it
 * replaces, swiglu_clamped then had_quant_act_i8g, and the fused op is never asked for. */
TEST(glm53_v2_fuses_the_clamped_swiglu_where_a_library_declares_it) {
    const RadModelMeta meta = glm_meta();
    for (const bool declared : { true, false }) {
        GlmRig rig = GlmRig::v2(0, 4, 0);
        RadBuilder& b = rig.b;
        RadBuildCtx& ctx = rig.ctx;
        if (!declared) b.undeclared = { "swiglu_clamped_had_quant_i8g" };
        REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
        int fused = 0, clamped = 0, quant = 0;
        std::set<long long> groups;
        for (const auto& o : b.ops) {
            if (o.op == "swiglu_clamped_had_quant_i8g") {
                ++fused;
                for (const auto& p : o.p)
                    if (p.key == "group") groups.insert(p.ival);
            }
            if (o.op == "swiglu_clamped") ++clamped;
            if (o.op == "had_quant_act_i8g") ++quant;
        }
        if (declared) {
            /* Three dense layers and 42 routed ones (their routed and shared arms), plus the
             * vision tower's own unquantised swiglu_clamped, which feeds no int8 consumer. */
            CHECK(fused >= 3 + 2 * 42);
            CHECK(groups == (std::set<long long>{ 128, 256 }));
            CHECK(clamped < fused);
        } else {
            CHECK_EQ(fused, 0);
            CHECK(clamped >= 3 + 2 * 42);
            CHECK(quant >= clamped - 1);
        }
        CHECK(std::find(b.asked_undeclared.begin(), b.asked_undeclared.end(),
                        "swiglu_clamped_had_quant_i8g") == b.asked_undeclared.end());
    }
}

TEST(glm53_v2_refuses_mixed_trunks_and_the_row_form) {
    const RadModelMeta meta = glm_meta();
    const auto declare = [&](const std::vector<std::pair<std::string, RadEncoding>>& encs,
                             int rows) {
        RadBuilder b;
        b.kv_block = 4;
        b.encs = encs;
        RadBuildCtx ctx = spec_ctx(0, 4, 0);
        ctx.max_tok = 256;
        ctx.max_seqs = 4;
        ctx.max_ctx = 32768;
        ctx.tp_attn_rows = rows;
        return glm5next::declare(&b, &meta, &ctx);
    };
    CHECK_EQ(declare(glm_v2_encs(rad_enc_plain(RAD_BF16)), 0), RAD_E_UNSUPPORTED);
    CHECK_EQ(declare({ { "ffn_gate_up_exps", glm_iqr() }, { "ffn_down_exps", glm_iqr() } }, 0),
             RAD_E_UNSUPPORTED);
    CHECK_EQ(declare(glm_v2_encs(glm_iqr()), 2048), RAD_E_UNSUPPORTED);
    /* Native MTP on IQ8R + IQR declares at every rank count with and without norm-fed codes. */
    for (const bool fed : { true, false })
        for (const int world : { 1, 2, 4, 8 }) {
            GlmRig rig = GlmRig::v2(0, world, 3);
            RadBuilder& b = rig.b;
            RadBuildCtx& ctx = rig.ctx;
            if (!fed) b.undeclared = { "rmsnorm_had_quant_i8g" };
            CHECK_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
            CHECK(glm_maps_are_unique(b));
        }
    /* Layer-45 experts in plain bf16 on an IQ8R trunk are refused. */
    {
        RadBuilder b;
        b.kv_block = 4;
        b.encs = { { "mtp.blk.45.ffn_gate_up_exps", rad_enc_plain(RAD_BF16) },
                   { "mtp.blk.45.ffn_down_exps", rad_enc_plain(RAD_BF16) } };
        for (const auto& e : glm_v2_encs(glm_iqr())) b.encs.push_back(e);
        RadBuildCtx ctx = spec_ctx(0, 4, 3);
        ctx.max_tok = 256;
        ctx.max_seqs = 4;
        ctx.max_ctx = 32768;
        CHECK_EQ(glm5next::declare(&b, &meta, &ctx), RAD_E_UNSUPPORTED);
    }
    /* Container converted with --max-spec 0 (layer-45 experts omitted) is refused for native MTP,
     * but accepted when draft_head_off is set (e.g. --spec-ngram). */
    {
        const RadEncoding q = glm_iq8r(), iqr = glm_iqr();
        std::vector<std::pair<std::string, RadEncoding>> no_mtp = {
            { "ffn_gate_up_shexp", q },  { "ffn_down_shexp", q },
            { "ffn_gate_up.weight", q }, { "ffn_down.weight", q },
            { "attn_q_a.weight", q },    { "attn_kv_a.weight", q },
            { "attn_q_b.weight", q } };
        for (int l = 3; l < 45; ++l) {
            no_mtp.push_back({ "blk." + std::to_string(l) + ".ffn_gate_up_exps", iqr });
            no_mtp.push_back({ "blk." + std::to_string(l) + ".ffn_down_exps", iqr });
            if (l % 4 == 3) no_mtp.push_back({ "blk." + std::to_string(l) + ".attn_output.", q });
        }
        for (const int draft_off : { 0, 1 }) {
            RadBuilder b;
            b.kv_block = 4;
            b.encs = no_mtp;
            RadBuildCtx ctx = spec_ctx(0, 4, 3);
            ctx.draft_head_off = draft_off;
            ctx.max_tok = 256;
            ctx.max_seqs = 4;
            ctx.max_ctx = 32768;
            CHECK_EQ(glm5next::declare(&b, &meta, &ctx), draft_off ? RAD_OK : RAD_E_UNSUPPORTED);
        }
    }
}

/* Expert parallelism gives every rank a disjoint whole-expert window: no width spans, the router
 * still scores all 288 experts, and each grouped table holds only that rank's experts. */
TEST(glm53_v2_expert_parallel_declares_one_expert_window_per_rank) {
    const RadModelMeta meta = glm_meta();
    for (const int world : { 4, 8 }) {
        const int64_t n_local = 288 / world;
        for (int rank = 0; rank < world; ++rank) {
            GlmRig rig = GlmRig::v2(rank, world, 0);
            RadBuilder& b = rig.b;
            RadBuildCtx& ctx = rig.ctx;
            /* IQR experts split by width at four and eight ranks; the drive tier keeps them whole. */
            ctx.expert_file_tier = 1;
            REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
            CHECK(glm_maps_are_unique(b));

            const auto& m = *glm5next::models[rank];
            const auto& c = m.moe_src[(size_t)3].cfg;
            const int64_t base = rank * n_local;
            CHECK_EQ(c.n_expert, n_local);
            CHECK_EQ(c.n_expert_all, 288);
            CHECK_EQ(c.expert_base, base);
            CHECK_EQ(c.probed_expert, base);
            CHECK_EQ(c.probed_count, 1);
            CHECK_EQ(c.n_ff_exp, 2048);
            CHECK_EQ(c.ff_lo[0], 0);
            CHECK_EQ(c.ff_hi[0], 0);
            CHECK_EQ(c.ff_lo[1], 0);
            CHECK_EQ(c.ff_hi[1], 0);

            /* Every owned expert has both projections; no neighbour's expert leaks onto this rank.
             * EP weights are whole and have neither a width span nor row parts. */
            for (int e = 0; e < 288; ++e) {
                const bool owned = e >= base && e < base + n_local;
                const auto gu = find_w(b, "blk.3.ffn_gate_up_exps." + std::to_string(e) + ".weight");
                const auto dn = find_w(b, "blk.3.ffn_down_exps." + std::to_string(e) + ".weight");
                CHECK_EQ(gu != nullptr, owned);
                CHECK_EQ(dn != nullptr, owned);
                if (!owned) continue;
                REQUIRE(gu && dn);
                CHECK_EQ(gu->d.shard, (int)RAD_SHARD_NONE);
                CHECK_EQ(dn->d.shard, (int)RAD_SHARD_NONE);
                CHECK(!gu->span_set && gu->d.n_row_parts == 0);
                CHECK(!dn->span_set && dn->d.n_row_parts == 0);
            }

            /* Layer 3 has one gate-up and one down grouped GEMM. Each takes one code and one scale
             * table entry for each regular expert (two parity classes). */
            std::vector<const RecOp*> tables;
            std::set<rad_weight> entries;
            for (const auto& o : b.ops) {
                if (o.op != "moe_gemm_q" || o.w.empty()) continue;
                if (b.weights[(size_t)o.w.front() - 1].name.rfind("blk.3.ffn_", 0) != 0) continue;
                tables.push_back(&o);
                entries.insert(o.w.begin(), o.w.end());
            }
            REQUIRE_EQ(tables.size(), (size_t)2);
            for (const auto* o : tables) {
                CHECK_EQ(pint(o, "n_expert"), n_local);
                CHECK_EQ(o->w.size(), (size_t)(2 * n_local));
            }
            CHECK_EQ(entries.size(), (size_t)(4 * n_local));
            for (rad_weight h : entries) {
                const auto& w = b.weights[(size_t)h - 1];
                CHECK_EQ(w.d.shard, (int)RAD_SHARD_NONE);
                CHECK(!w.span_set && w.d.n_row_parts == 0);
            }
        }
    }
}

/* Protection is a whole-expert pair: both projections of a pair survive beside IQR. One lone
 * expert leaves an odd count, which two parity tables cannot split; this rank owns whole experts,
 * so its layer takes four classes instead. A half-protected expert mixes encodings in one table. */
TEST(glm53_v2_protected_bf16_experts_need_a_full_pair) {
    const RadModelMeta meta = glm_meta();
    const int base = 72;                 /* rank 1 of world 4 */
    const RadEncoding bf = rad_enc_plain(RAD_BF16);
    auto encs_with = [&](const std::vector<int>& gate_up, const std::vector<int>& down) {
        auto encs = glm_v2_encs(glm_iqr());
        for (int e : gate_up)
            encs.insert(encs.begin(),
                        { "blk.3.ffn_gate_up_exps." + std::to_string(e) + ".", bf });
        for (int e : down)
            encs.insert(encs.begin(), { "blk.3.ffn_down_exps." + std::to_string(e) + ".", bf });
        return encs;
    };
    auto declare = [&](const std::vector<int>& gate_up, const std::vector<int>& down,
                       int rank = 1, int world = 4) {
        RadBuilder b;
        b.kv_block = 4;
        b.encs = encs_with(gate_up, down);
        RadBuildCtx ctx = spec_ctx(rank, world, 0);
        ctx.max_tok = 256;
        ctx.max_seqs = 4;
        ctx.max_ctx = 32768;
        const int rc = glm5next::declare(&b, &meta, &ctx);
        if (rc == RAD_OK) CHECK(glm_maps_are_unique(b));
        return rc;
    };

    /* Experts 72 and 73 are the rank's first local places (0 and 1). */
    {
        RadBuilder b;
        b.kv_block = 4;
        b.encs = encs_with({ 72, 73 }, { 72, 73 });
        RadBuildCtx ctx = spec_ctx(1, 4, 0);
        ctx.max_tok = 256;
        ctx.max_seqs = 4;
        ctx.max_ctx = 32768;
        REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
        CHECK(glm_maps_are_unique(b));

        const auto& m = *glm5next::models[1];
        const auto& c = m.moe_src[(size_t)3].cfg;
        CHECK_EQ(c.expert_base, base);
        CHECK_EQ(c.probed_expert, base);
        CHECK_EQ(c.probed_count, 3);       /* bf16, bf16, then the first IQR expert */
        const std::vector<int64_t> want_prot{ 0, 1 };
        CHECK(m.layers[3].moe.prot == want_prot);
        CHECK_EQ(m.layers[3].moe.n_reg, 70);

        for (int e : { 72, 73 }) {
            const auto gu = find_w(b, "blk.3.ffn_gate_up_exps." + std::to_string(e) + ".weight");
            const auto dn = find_w(b, "blk.3.ffn_down_exps." + std::to_string(e) + ".weight");
            REQUIRE(gu && dn);
            CHECK_EQ(gu->d.dtype, (uint32_t)RAD_BF16);
            CHECK_EQ(dn->d.dtype, (uint32_t)RAD_BF16);
            CHECK_EQ(gu->d.shape[0], 2 * 2048);
            CHECK_EQ(dn->d.shape[1], 2048);
            CHECK_EQ(gu->d.shard, (int)RAD_SHARD_NONE);
            CHECK_EQ(dn->d.shard, (int)RAD_SHARD_NONE);
            CHECK(!gu->span_set && gu->d.n_row_parts == 0);
            CHECK(!dn->span_set && dn->d.n_row_parts == 0);
        }

        /* The sort's protect list uses the rank-local places, after its model-numbered base. */
        /* The sort is moe_scatter, moe_scatter_inv or the fused router's: the op with the list. */
        const RecOp* scatter = nullptr;
        for (const auto& o : b.ops)
            if (param(&o, "protect") && pint(&o, "expert_base") == base) { scatter = &o; break; }
        REQUIRE(scatter);
        CHECK_EQ(pint(scatter, "expert_base"), base);
        CHECK_EQ(pstr(scatter, "protect"), "0,1");

        std::vector<const RecOp*> tables;
        for (const auto& o : b.ops) {
            if (o.op != "moe_gemm_q" || o.w.empty()) continue;
            if (b.weights[(size_t)o.w.front() - 1].name.rfind("blk.3.ffn_", 0) == 0)
                tables.push_back(&o);
        }
        REQUIRE_EQ(tables.size(), (size_t)2);
        for (const auto* o : tables) {
            CHECK_EQ(pint(o, "n_expert"), 70);
            CHECK_EQ(o->w.size(), (size_t)140);
        }
    }

    /* Without EP (world 1), an odd regular count is refused. */
    CHECK_EQ(stderr_of_rc([&] { return declare({ 0 }, { 0 }, 0, 1); }), RAD_E_INVAL);
    /* One protected expert leaves 71 regular experts, which cannot form two parity tables. The
     * rank owns whole experts (72 of 288), so the layer takes four whole-width classes instead
     * (moe_gemm_q_mod4, the first 71 % 4 tables one longer) rather than refusing. */
    {
        RadBuilder b;
        b.kv_block = 4;
        b.encs = encs_with({ 72 }, { 72 });
        RadBuildCtx ctx = spec_ctx(1, 4, 0);
        ctx.max_tok = 256;
        ctx.max_seqs = 4;
        ctx.max_ctx = 32768;
        REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
        CHECK(glm_maps_are_unique(b));
        CHECK_EQ(glm5next::models[1]->layers[3].moe.n_reg, 71);
        std::vector<const RecOp*> tables;
        for (const auto& o : b.ops) {
            if (o.w.empty()) continue;
            if (b.weights[(size_t)o.w.front() - 1].name.rfind("blk.3.ffn_", 0) != 0) continue;
            CHECK(o.op != "moe_gemm_q");
            if (o.op == "moe_gemm_q_mod4") tables.push_back(&o);
        }
        REQUIRE_EQ(tables.size(), (size_t)2);
        for (const auto* o : tables) {
            CHECK_EQ(pint(o, "n_expert"), 71);
            CHECK_EQ(o->w.size(), (size_t)142);
        }
    }
    /* Expert 73 has one BF16 projection and one IQR projection: no whole-expert encoding. */
    CHECK_EQ(stderr_of_rc([&] { return declare({ 72, 73 }, { 72 }); }), RAD_E_DTYPE);
}

/* The width split is for all-MXFP4 experts alone: anything else keeps whole experts at four ranks
 * and up, because a plain bf16 expert, even one protected among MXFP4 ones, cannot be sliced. */
/* ==================================================================== GLM-5.3's vision tower */
namespace {

/* GLM-5.3-Flash's container keys with its vision_config, the tower cut to two blocks at the real
 * widths, enough to see a block repeat. */
MetaKV glm53_vl_meta() {
    RadModelMeta m{};
    m.n_layers = 45;
    m.n_embd = 4096;
    m.n_vocab = 154880;
    m.rms_eps = 1e-5f;
    MetaKV k(m);
    k.set("num_nextn_predict_layers", "1").set("hc_mult", "4").set("n_routed_experts", "288")
     .set("index_topk", "2048")
     .set("vision_config.model_type", "glm5_next_vision")
     .set("vision_config.depth", "2")
     .set("vision_config.hidden_size", "1024")
     .set("vision_config.num_heads", "16")
     .set("vision_config.intermediate_size", "4096")
     .set("vision_config.patch_size", "14")
     .set("vision_config.temporal_patch_size", "2")
     .set("vision_config.in_channels", "3")
     .set("vision_config.spatial_merge_size", "2")
     .set("vision_config.out_hidden_size", "4096")
     .set("vision_config.projection_intermediate_size", "10240")
     .set("vision_config.swiglu_limit", "10")
     .set("vision_config.hidden_act", "silu")
     .set("vision_config.attention_bias", "1")
     .set("vision_config.rms_norm_eps", "1.0000000000000001e-05");
    return k;
}

void glm53_encs(RadBuilder& b) {
    const auto mx = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto fp8 = rad_enc_affine(RAD_F8E4M3, RAD_F32, 128, 128);
    b.kv_block = 4;
    b.encs = glm_mx_encs();
}

RadBuildCtx glm53_vl_ctx(int rank, int world, int64_t patches, int max_spec = 3) {
    RadBuildCtx c = spec_ctx(rank, world, max_spec);
    c.max_tok = 512;
    c.max_seqs = 4;
    c.max_ctx = 4096;
    c.max_enc_patches = patches;
    return c;
}

}  /* namespace */

/* The latent and the index cache are computed whole on every rank (rad_block_glm_mla.h,
 * rad_block_glm_indexer.h) and the plugin says so, which lets the host tier keep each once a slot
 * under tensor parallelism instead of once a rank. The linear groups travel in the checkpoint
 * store and carry no such flag. The flag is outside graph_hash(), so the pinned graphs stand. */
TEST(glm53_declares_its_latent_and_index_caches_replicated) {
    const RadModelMeta meta = glm_meta();
    auto ends_with = [](const std::string& s, const char* t) {
        const size_t n = std::strlen(t);
        return s.size() >= n && s.compare(s.size() - n, n, t) == 0;
    };
    for (int world : { 1, 2, 8 }) {
        for (int rank : { 0, world - 1 }) {
            GlmRig rig = GlmRig::v2(rank, world, 0, 512, 4, 4096);
            RadBuilder& b = rig.b;
            RadBuildCtx& ctx = rig.ctx;
            REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
            REQUIRE_EQ(b.kv_groups.size(), 5u);
            int replicated = 0;
            for (const RecKV& g : b.kv_groups) {
                const bool want = ends_with(g.name, "kv_latent") || ends_with(g.name, "kv_dsa_index");
                CHECK(g.replicated == want);
                CHECK(!g.zero);
                replicated += g.replicated;
            }
            CHECK_EQ(replicated, 2);
        }
    }
}

/* The tower is declared only with an encoder budget, last, its weights replicated in their own
 * groups past the 45 layers and the MTP layer's, its 2-D rotary the axial one at sixteen
 * frequencies an axis, gate and up joined gate first; one scatter over the trunk's embedding and
 * one over the draft head's. */
/* What the tower does not serve is refused by name at declare, not computed as another model. */
/* An encoder pass issues the tower and nothing else: the stem, two blocks, the post-norm, the
 * downsample's unfold and GEMM, and the merger, over two pictures of 8 x 8 patches. The rotary
 * reads the row and column planes, attention and the unfold the segment bounds. */
/* A prefill chunk whose tokens 1..4 are a picture's rows: the trunk writes them over the lookup
 * before the embedding's all-reduce, and so does the draft head's history pass over its own
 * lookup; a text-only step on the same program issues no scatter. */
/* A sizing declare with the tower is the real graph at fewer rows: the same ops with the same
 * fixed parameters (the attention's longest segment included), and nothing declared to the core. */
RAD_TEST_MAIN()

/* ==================================================================== the row rule */

/* GlmTp::run_rows is the one rule the MLA's and the indexer's runs follow: ceil(T / world) for
 * the MLA's 8192-byte rows, 4 * ceil(T / (4 * world)) for the indexer's 4-byte lengths. At the
 * split threshold, around a chunk and at the largest step, for every world: run_of covers the
 * step once with no overlap, the last run short where the step ends inside it, and a rank whose
 * run lies wholly past a small step takes the first run instead, so the planes it writes and
 * gathers are never unwritten. */
TEST(glm_tp_row_rule_rounds_to_whole_words_and_covers_a_step_once) {
    using namespace rad::arch;
    for (int world : { 1, 2, 4, 8 })
        for (int64_t T : { 1, 5, 6, 48, 255, 256, 257, 300, 2047, 2048, 2049, 4096 }) {
            const int64_t wide = GlmTp::run_rows(T, world, 8192);
            const int64_t narrow = GlmTp::run_rows(T, world, 4);
            CHECK_EQ(wide, (T + world - 1) / world);
            CHECK_EQ(narrow, 4 * ((T + 4 * world - 1) / (4 * world)));
            CHECK_EQ(GlmMla::rows_for(T, world), wide);
            CHECK_EQ(DsaCache::part_rows(T, world), narrow);
            CHECK(world * wide >= T);
            CHECK(world * narrow >= T);
            CHECK_EQ(narrow % 4, 0);
            for (int64_t row_bytes : { 8192, 4 }) {
                const int64_t run = GlmTp::run_rows(T, world, row_bytes);
                int64_t covered = 0, next = 0;
                for (int rank = 0; rank < world; ++rank) {
                    const GlmTp::Run r = GlmTp::run_of(T, world, rank, row_bytes);
                    CHECK_EQ(r.run, run);
                    CHECK(r.rows >= 1 && r.rows <= run);
                    if ((int64_t)rank * run < T) {
                        CHECK_EQ(r.first, next);
                        CHECK_EQ(r.rows, std::min(run, T - r.first));
                        next = r.first + r.rows;
                        covered += r.rows;
                    } else {
                        CHECK_EQ(r.first, 0);
                        CHECK_EQ(r.rows, run);
                    }
                }
                CHECK_EQ(covered, T);
            }
        }
}

/* ==================================================================== the op schemas */
namespace {

/* The op schemas the kernel libraries under $RADIANCE_HOME/kernels declare: libr4d's first, the
 * served vocabulary, then libref's for what it lacks, then the GLM kernel plugin's own ops
 * (plugin/glm, which glm5next issues only where that library declares them). Empty without a
 * home or a library, as arch_test's libref vocabulary is. `n_required` is the count below which
 * an issue is refused: the schema's operands less its trailing optional ones, which a caller may
 * leave off (core/runtime/issue.cpp, the trailing-optional rule). */
static const LoadedSchemas& glm_loaded_schemas() {
    static const LoadedSchemas s =
        load_kernel_schemas({ "libr4d.so", "libgeneric.so", "libref.so", "glm.so" });
    return s;
}

}  /* namespace */

/* Every op the plugin issues carries as many operands as its schema declares, less any trailing
 * optional ones it leaves off (moe_gemm_q's `split`, set only on a checkpoint-cut step), counted as
 * core/runtime/issue.cpp counts them (an absent optional operand is one of them), and every op it
 * declares names as many weights as rad_builder.cpp admits. The 2.x fixture is head-form at
 * max_spec 0, so it covers the same trunk steps without MTP or the vision tower: at eight ranks and
 * at one, a mixed step over the split threshold (two decode rows beside a 498-row chunk), a step
 * under it, a six-row verify and six single-row decodes, and a verify of eight sequences at 32k of
 * context, where the indexer splits a decode. The engine refuses a step at the first mismatch,
 * which the recording fakes do not check, so a missing optional operand reaches no other host
 * test. */
TEST(glm53_issues_every_op_with_the_operand_count_its_schema_declares) {
    const LoadedSchemas& lib = glm_loaded_schemas();
    if (lib.ops.empty()) {
        fprintf(stderr, "    no kernel library under $RADIANCE_HOME/kernels; nothing to count\n");
        return;
    }
    const RadModelMeta meta = glm_meta();
    std::set<std::string> uncovered, wrong;
    for (int world : { 8, 1 }) {
        const int rank = world == 8 ? 3 : 0;
        GlmRig rig = GlmRig::v2(rank, world, 3, 4096, 8, 65536);
        RadBuilder& b = rig.b;
        RadBuildCtx& ctx = rig.ctx;
        ctx.kv_dtype = RAD_I8;
        ctx.max_out_rows = 48;
        REQUIRE_EQ(glm5next::declare(&b, &meta, &ctx), RAD_OK);
        for (const RecOp& r : b.ops) {
            auto it = lib.ops.find(r.op);
            if (it == lib.ops.end()) {
                uncovered.insert(r.op);
                continue;
            }
            const OpSpec& s = it->second;
            const int n_w = (int)r.w.size();
            const bool ok = s.n_tab > 0 ? n_w - s.w_max >= s.n_tab
                                        : n_w >= s.w_req && n_w <= s.w_max;
            if (!ok && wrong.insert(r.op + " (declare)").second)
                fprintf(stderr,
                        "    world %d: '%s' declares %d weights; the schema has %d (%d required) "
                        "and %d tables\n",
                        world, r.op.c_str(), n_w, s.w_max, s.w_req, s.n_tab);
        }
        std::vector<std::unique_ptr<Kit>> kits;
        kits.push_back(kit(b, { 1, 1 }, { 498 }, 100));
        kits.push_back(history_pass(b, *kits.back()));
        kits.push_back(round_pass(b, kits[0]->b.n_seq, 2));
        kits.push_back(kit(b, {}, { 255 }));
        kits.push_back(context_pass(b, *kits.back()));
        kits.push_back(kit(b, { 6 }, {}));
        kits.push_back(kit(b, std::vector<int>(6, 1), {}));
        {
            auto dec = kit(b, std::vector<int>(8, 6), {});
            const int64_t pitch = 8192;
            dec->table.resize((size_t)(8 * pitch));
            for (int64_t i = 0; i < 8 * pitch; ++i) dec->table[(size_t)i] = (int32_t)i;
            for (auto& g : dec->kv) {
                g.block_table = dec->table.data();
                g.block_table_pitch = g.max_blocks = pitch;
            }
            dec->b.max_ctx_len = 32000;
            kits.push_back(std::move(dec));
        }
        std::vector<const Kit*> passes;
        for (const auto& k : kits) passes.push_back(k.get());
        auto v = run_passes(b, glm5next::step, passes, rank, world);
        CHECK_PASSES(b, v);
        for (size_t p = 0; p < v.size(); ++p)
            for (const RecIssue& issue : v[p]->issues) {
                const RecOp* op = b.op_of(issue.op);
                REQUIRE(op);
                auto it = lib.ops.find(op->op);
                if (it == lib.ops.end()) {
                    uncovered.insert(op->op);
                    continue;
                }
                const int n = (int)issue.opd.size();
                if ((n < it->second.n_required || n > it->second.n_operands) &&
                    wrong.insert(op->op).second)
                    fprintf(stderr,
                            "    world %d pass %zu: '%s' issued with %d operands; the schema "
                            "declares %d (%d required)\n",
                            world, p, op->op.c_str(), n, it->second.n_operands,
                            it->second.n_required);
            }
    }
    CHECK(wrong.empty());
    for (const auto& o : uncovered) fprintf(stderr, "    no schema loaded for '%s'\n", o.c_str());
    if (lib.r4d) CHECK(uncovered.empty());
}

/* ==================================================================== the container's names */
namespace {

/* The served container, GLM-5.3-Flash-Quark-MXFP4-vision.rad, as `rad-info -v` lists it: each
 * weight's name and stored encoding, for the model, one KDA layer (0, with the dense feed-forward
 * of layers 0 to 2), one MLA layer (3, with its experts 0 and 287), the MTP layer under its
 * `mtp.` scope (the fp8 linears of its layer under `mtp.mtp.`, as the converter wrote them) and
 * the tower's first block. The other layers of a kind carry the same names at their own index. */
struct ContainerWeight {
    const char* name;
    const char* enc;
};
const ContainerWeight kGlm53Container[] = {
    { "output.weight", "bf16" },
    { "output_norm.weight", "bf16" },
    { "token_embd.weight", "bf16" },
    { "v.downsample.bias", "bf16" },
    { "v.downsample.weight", "bf16" },
    { "v.merger.down.weight", "bf16" },
    { "v.merger.gate_up.weight", "bf16" },
    { "v.merger.norm.bias", "bf16" },
    { "v.merger.norm.weight", "bf16" },
    { "v.merger.proj.weight", "bf16" },
    { "v.patch.bias", "bf16" },
    { "v.patch.weight", "bf16" },
    { "v.post_norm.weight", "bf16" },
    { "blk.0.attn_beta.weight", "bf16" },
    { "blk.0.attn_forget_a.weight", "bf16" },
    { "blk.0.attn_forget_b.weight", "bf16" },
    { "blk.0.attn_gate_a.weight", "bf16" },
    { "blk.0.attn_gate_b.weight", "bf16" },
    { "blk.0.attn_norm.weight", "bf16" },
    { "blk.0.attn_output.weight", "bf16" },
    { "blk.0.attn_qkv.weight", "bf16" },
    { "blk.0.ffn_down.weight", "fp8_e4m3*f32[128x128]" },
    { "blk.0.ffn_gate_up.weight", "fp8_e4m3*f32[128x128]" },
    { "blk.0.ffn_norm.weight", "bf16" },
    { "blk.0.hc_attn.base", "f32" },
    { "blk.0.hc_attn.fn", "bf16" },
    { "blk.0.hc_attn.scale", "f32" },
    { "blk.0.hc_ffn.base", "f32" },
    { "blk.0.hc_ffn.fn", "bf16" },
    { "blk.0.hc_ffn.scale", "f32" },
    { "blk.0.ssm_a", "f32" },
    { "blk.0.ssm_conv.weight", "bf16" },
    { "blk.0.ssm_dt_bias", "f32" },
    { "blk.0.ssm_norm.weight", "bf16" },
    { "blk.3.attn_kv_a.weight", "fp8_e4m3*f32[128x128]" },
    { "blk.3.attn_kv_a_norm.weight", "bf16" },
    { "blk.3.attn_kv_b.weight", "bf16" },
    { "blk.3.attn_norm.weight", "bf16" },
    { "blk.3.attn_output.weight", "fp8_e4m3*f32[128x128]" },
    { "blk.3.attn_q_a.weight", "fp8_e4m3*f32[128x128]" },
    { "blk.3.attn_q_a_norm.weight", "bf16" },
    { "blk.3.attn_q_b.weight", "fp8_e4m3*f32[128x128]" },
    { "blk.3.ffn_down_shexp.weight", "fp4_e2m1*e8m0[1x32]" },
    { "blk.3.ffn_gate_up_shexp.weight", "fp4_e2m1*e8m0[1x32]" },
    { "blk.3.ffn_norm.weight", "bf16" },
    { "blk.3.glm_router.correction", "f32" },
    { "blk.3.glm_router.weight", "bf16" },
    { "blk.3.hc_attn.base", "f32" },
    { "blk.3.hc_attn.fn", "bf16" },
    { "blk.3.hc_attn.scale", "f32" },
    { "blk.3.hc_ffn.base", "f32" },
    { "blk.3.hc_ffn.fn", "bf16" },
    { "blk.3.hc_ffn.scale", "f32" },
    { "blk.3.index_ape", "bf16" },
    { "blk.3.index_head.weight", "bf16" },
    { "blk.3.index_key_gate.weight", "bf16" },
    { "blk.3.index_norm.bias", "bf16" },
    { "blk.3.index_norm.weight", "bf16" },
    { "blk.3.index_query.weight", "bf16" },
    { "blk.3.ffn_gate_up_exps.0.weight", "fp4_e2m1*e8m0[1x32]" },
    { "blk.3.ffn_down_exps.0.weight", "fp4_e2m1*e8m0[1x32]" },
    { "blk.3.ffn_gate_up_exps.287.weight", "fp4_e2m1*e8m0[1x32]" },
    { "blk.3.ffn_down_exps.287.weight", "fp4_e2m1*e8m0[1x32]" },
    { "mtp.blk.45.attn_kv_a_norm.weight", "bf16" },
    { "mtp.blk.45.attn_kv_b.weight", "bf16" },
    { "mtp.blk.45.attn_norm.weight", "bf16" },
    { "mtp.blk.45.attn_q_a_norm.weight", "bf16" },
    { "mtp.blk.45.ffn_norm.weight", "bf16" },
    { "mtp.blk.45.index_ape", "bf16" },
    { "mtp.blk.45.index_head.weight", "bf16" },
    { "mtp.blk.45.index_norm.bias", "bf16" },
    { "mtp.blk.45.index_norm.weight", "bf16" },
    { "mtp.eh_proj.weight", "bf16" },
    { "mtp.enorm.weight", "bf16" },
    { "mtp.hnorm.weight", "bf16" },
    { "mtp.mtp.blk.45.attn_kv_a.weight", "fp8_e4m3*f32[128x128]" },
    { "mtp.mtp.blk.45.attn_output.weight", "fp8_e4m3*f32[128x128]" },
    { "mtp.mtp.blk.45.attn_q_a.weight", "fp8_e4m3*f32[128x128]" },
    { "mtp.mtp.blk.45.attn_q_b.weight", "fp8_e4m3*f32[128x128]" },
    { "mtp.mtp.blk.45.ffn_down_shexp.weight", "fp8_e4m3*f32[128x128]" },
    { "mtp.mtp.blk.45.ffn_gate_up_shexp.weight", "fp8_e4m3*f32[128x128]" },
    { "mtp.mtp.blk.45.glm_router.correction", "f32" },
    { "mtp.mtp.blk.45.glm_router.weight", "bf16" },
    { "mtp.mtp.blk.45.index_key_gate.weight", "bf16" },
    { "mtp.mtp.blk.45.index_query.weight", "bf16" },
    { "mtp.output_norm.weight", "bf16" },
    { "mtp.blk.45.ffn_gate_up_exps.0.weight", "fp8_e4m3*f32[128x128]" },
    { "mtp.blk.45.ffn_down_exps.0.weight", "fp8_e4m3*f32[128x128]" },
    { "mtp.blk.45.ffn_gate_up_exps.287.weight", "fp8_e4m3*f32[128x128]" },
    { "mtp.blk.45.ffn_down_exps.287.weight", "fp8_e4m3*f32[128x128]" },
    { "v.blk.0.down.bias", "bf16" },
    { "v.blk.0.down.weight", "bf16" },
    { "v.blk.0.gate_up.bias", "bf16" },
    { "v.blk.0.gate_up.weight", "bf16" },
    { "v.blk.0.k_norm.weight", "bf16" },
    { "v.blk.0.norm1.weight", "bf16" },
    { "v.blk.0.norm2.weight", "bf16" },
    { "v.blk.0.proj.bias", "bf16" },
    { "v.blk.0.proj.weight", "bf16" },
    { "v.blk.0.q_norm.weight", "bf16" },
    { "v.blk.0.qkv.bias", "bf16" },
    { "v.blk.0.qkv.weight", "bf16" },
};

RadEncoding container_enc(const std::string& e) {
    if (e == "fp8_e4m3*f32[128x128]") return rad_enc_affine(RAD_F8E4M3, RAD_F32, 128, 128);
    if (e == "fp4_e2m1*e8m0[1x32]") return rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    if (e == "f32") return rad_enc_plain(RAD_F32);
    if (e != "bf16") fprintf(stderr, "    unknown container encoding '%s'\n", e.c_str());
    return rad_enc_plain(RAD_BF16);
}

/* The table above expanded to every layer: a KDA layer's names from layer 0 (its dense
 * feed-forward in layers 0 to 2 only), an MLA layer's from layer 3, the MoE's from layer 3 into
 * every layer from 3, the tower's 24 blocks from block 0. `encs` answers rad_weight_encoding as
 * the container would; an expert's key stands without its index, so every expert matches it,
 * and the keys run longest first, because the fake matches a key anywhere in the name asked
 * (`output.weight` is inside `blk.3.attn_output.weight`). */
struct Glm53Container {
    std::set<std::string> names;
    std::map<std::string, std::string> enc;
    std::vector<std::pair<std::string, RadEncoding>> encs;
};
const Glm53Container& glm53_container() {
    static Glm53Container c;
    static bool built = false;
    if (built) return c;
    built = true;
    std::set<std::string> keys;
    auto put = [&](const std::string& name, const char* e) {
        if (!c.names.insert(name).second) return;
        c.enc[name] = e;
        std::string key = name;
        const size_t ex = key.find("_exps.");
        if (ex != std::string::npos) key = key.substr(0, ex + 5);
        if (keys.insert(key).second) c.encs.push_back({ key, container_enc(e) });
    };
    auto at_layer = [](const std::string& n, size_t prefix, int l) {
        return "blk." + std::to_string(l) + "." + n.substr(prefix);
    };
    for (const ContainerWeight& w : kGlm53Container) {
        const std::string n = w.name;
        if (n.rfind("blk.0.", 0) == 0) {
            const bool dense = n.find(".ffn_") != std::string::npos;
            for (int l = 0; l < 45; ++l)
                if (l % 4 != 3 && (!dense || l < 3)) put(at_layer(n, 6, l), w.enc);
        } else if (n.rfind("blk.3.", 0) == 0) {
            const bool moe = n.find(".ffn_") != std::string::npos ||
                             n.find(".glm_router.") != std::string::npos;
            for (int l = 3; l < 45; ++l)
                if (moe || l % 4 == 3) put(at_layer(n, 6, l), w.enc);
        } else if (n.rfind("v.blk.0.", 0) == 0) {
            for (int l = 0; l < 24; ++l) put("v.blk." + std::to_string(l) + "." + n.substr(8), w.enc);
        } else {
            put(n, w.enc);
        }
    }
    std::stable_sort(c.encs.begin(), c.encs.end(), [](const auto& a, const auto& b) {
        return a.first.size() > b.first.size();
    });
    return c;
}

/* An expert's entry stands for its siblings: any index reads as expert 0's. */
std::string as_expert_zero(std::string n) {
    const size_t ex = n.find("_exps.");
    if (ex == std::string::npos) return n;
    const size_t dot = n.find('.', ex + 6);
    return dot == std::string::npos ? n : n.substr(0, ex + 6) + "0" + n.substr(dot);
}

}  /* namespace */

/* Every weight the plugin declares reads an entry the served container holds: under its own name,
 * or through `source` for a view (a scale plane, the row form's full-width projections), and
 * every GEMM names the dtype its weight's stored encoding calls for: `fp8a8f32` on the f32-scaled
 * block FP8, `mxfp4a8` on the MXFP4 experts, `bf16` on the plain linears. The encodings come
 * from the table, as the container would answer. A full-width view declared as its own weight
 * at `fp8a8` passed every host test and left 88 bands with no kernel at the eight-card start. */
/* plugin/glm declines a machine whose cards are all another family's (rad_plugin_open, as libr4d
 * does), so its schema cannot pick a fused form no device row serves there. Its check reads the
 * KFD topology from a directory, here fake trees: no topology and a CPU node alone keep it, a
 * gfx1151 card alone declines it, and any gfx12 card keeps it. */
TEST(glm_plugin_declines_a_machine_with_only_another_familys_cards) {
    const char* home = std::getenv("RADIANCE_HOME");
    void* h = home ? dlopen((std::string(home) + "/kernels/glm.so").c_str(), RTLD_NOW | RTLD_LOCAL)
                   : nullptr;
    if (!h) SKIP("glm.so is not built here");
    auto check = (int (*)(const char*))dlsym(h, "rad_glm_machine_check");
    REQUIRE(check != nullptr);
    REQUIRE(dlsym(h, "rad_plugin_open") != nullptr);
    const std::string root = radtest::make_tmp_dir("glm_kfd");
    int n = 0;
    auto node = [&](const char* gfx) {
        const std::string dir = root + "/" + std::to_string(n++);
        REQUIRE(mkdir(dir.c_str(), 0700) == 0);
        FILE* f = std::fopen((dir + "/properties").c_str(), "w");
        REQUIRE(f != nullptr);
        std::fprintf(f, "cpu_cores_count 0\ngfx_target_version %s\nnum_sdma_engines 2\n", gfx);
        std::fclose(f);
    };
    CHECK_EQ(check((root + "/absent").c_str()), (int)RAD_OK);
    node("0");                                    /* a CPU node */
    CHECK_EQ(check(root.c_str()), (int)RAD_OK);
    node("110501");                               /* gfx1151 */
    CHECK_EQ(check(root.c_str()), (int)RAD_E_UNSUPPORTED);
    node("120001");                               /* gfx1201 beside it */
    CHECK_EQ(check(root.c_str()), (int)RAD_OK);
    dlclose(h);
}

TEST(glm5next_probe_guards_enc_merge_overflow) {
    const RadModelMeta empty{};
    MetaKV ok(empty);
    ok.set("vision_config.model_type", "glm5_next_vision")
      .set("vision_config.spatial_merge_size", "2");
    RadArchProbe p{};
    CHECK_OK(glm5next::probe(ok.meta(), &p));
    CHECK_EQ(p.enc_merge, 4);

    for (const char* bad : { "3037000500", "9223372036854775807" }) {
        MetaKV ov(empty);
        ov.set("vision_config.model_type", "glm5_next_vision")
          .set("vision_config.spatial_merge_size", bad);
        RadArchProbe q{};
        CHECK_OK(glm5next::probe(ov.meta(), &q));
        CHECK_EQ(q.enc_merge, 0);
    }
}
