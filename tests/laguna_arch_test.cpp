/* Laguna's declaration and step, without a GPU or a 236 GB checkpoint. */
#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "rad_plugin.h"
#include "../arch/laguna/laguna.cpp"

using namespace rad_fake;

static MetaKV laguna_meta(int expert_used = 10) {
    RadModelMeta m{};
    m.arch_id = "laguna";
    m.n_layers = 48;
    m.n_embd = 3072;
    m.n_head = 48;
    m.n_head_kv = 8;
    m.head_dim = 128;
    m.n_ff = 12288;
    m.n_vocab = 100352;
    m.n_ctx_train = 1048576;
    m.n_expert = 256;
    m.n_expert_used = expert_used;
    m.n_expert_shared = 1;
    m.rms_eps = 1e-6f;
    m.rope_theta = 500000;
    MetaKV k(m);
    std::string types, heads;
    for (int l = 0; l < 48; ++l) {
        const bool full = l % 4 == 0;
        types += (l ? " " : "") + std::string(full ? "full_attention" : "sliding_attention");
        heads += (l ? " " : "") + std::string(full ? "48" : "72");
    }
    k.set("num_attention_heads", "48")
     .set("layer_types", types.c_str())
     .set("num_attention_heads_per_layer", heads.c_str())
     .set("mlp_only_layers", "0")
     .set("decoder_sparse_step", "1")
     .set("gating", "per-head")
     .set("hidden_act", "silu")
     .set("tie_word_embeddings", "0")
     .set("sliding_window", "512")
     .set("moe_routed_scaling_factor", "2.5")
     .set("rope_parameters.full_attention.rope_type", "yarn")
     .set("rope_parameters.full_attention.rope_theta", "500000")
     .set("rope_parameters.full_attention.partial_rotary_factor", "0.5")
     .set("rope_parameters.full_attention.factor", "128")
     .set("rope_parameters.full_attention.original_max_position_embeddings", "8192")
     .set("rope_parameters.full_attention.beta_fast", "32")
     .set("rope_parameters.full_attention.beta_slow", "1")
     .set("rope_parameters.full_attention.attention_factor", "1.4852030263919618")
     .set("rope_parameters.sliding_attention.rope_type", "default")
     .set("rope_parameters.sliding_attention.rope_theta", "10000")
     .set("rope_parameters.sliding_attention.partial_rotary_factor", "1");
    return k;
}

/* Poolside Laguna XS 2.1: 40 layers, top-8, 48/64 query heads per layer, 512-wide experts,
 * every fourth layer global. The numbers are the checkpoint's real config, verbatim. */
static MetaKV laguna_xs_meta(int expert_used = 8) {
    RadModelMeta m{};
    m.arch_id = "laguna";
    m.n_layers = 40;
    m.n_embd = 2048;
    m.n_head = 48;
    m.n_head_kv = 8;
    m.head_dim = 128;
    m.n_ff = 8192;
    m.n_vocab = 100352;
    m.n_ctx_train = 1048576;
    m.n_expert = 256;
    m.n_expert_used = expert_used;
    m.n_expert_shared = 1;
    m.rms_eps = 1e-6f;
    m.rope_theta = 500000;
    MetaKV k(m);
    std::string types, heads;
    for (int l = 0; l < 40; ++l) {
        const bool full = l % 4 == 0;
        types += (l ? " " : "") + std::string(full ? "full_attention" : "sliding_attention");
        heads += (l ? " " : "") + std::string(full ? "48" : "64");
    }
    k.set("num_attention_heads", "48")
     .set("layer_types", types.c_str())
     .set("num_attention_heads_per_layer", heads.c_str())
     .set("mlp_only_layers", "0")
     .set("decoder_sparse_step", "1")
     .set("moe_intermediate_size", "512")
     .set("shared_expert_intermediate_size", "512")
     .set("gating", "per-head")
     .set("hidden_act", "silu")
     .set("tie_word_embeddings", "0")
     .set("sliding_window", "512")
     .set("moe_routed_scaling_factor", "2.5")
     .set("rope_parameters.full_attention.rope_type", "yarn")
     .set("rope_parameters.full_attention.rope_theta", "500000")
     .set("rope_parameters.full_attention.partial_rotary_factor", "0.5")
     .set("rope_parameters.full_attention.factor", "32")
     .set("rope_parameters.full_attention.original_max_position_embeddings", "8192")
     .set("rope_parameters.full_attention.beta_fast", "64")
     .set("rope_parameters.full_attention.beta_slow", "1")
     .set("rope_parameters.full_attention.attention_factor", "1.3465735902799727")
     .set("rope_parameters.sliding_attention.rope_type", "default")
     .set("rope_parameters.sliding_attention.rope_theta", "10000")
     .set("rope_parameters.sliding_attention.partial_rotary_factor", "1");
    return k;
}

TEST(declares_hybrid_attention_per_head_softplus_gate_and_the_moe) {
    MetaKV k = laguna_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(laguna::declare(&b, k.meta(), &ctx), RAD_OK);
    CHECK_EQ(count_op(b, "attn_paged"), 48);
    CHECK_EQ(count_op(b, "scale_rows"), 48);
    CHECK_EQ(count_op(b, "rope"), 96);
    CHECK(count_op(b, "rmsnorm") >= 48 * 3); /* input norm + q/k head norm per layer */
    CHECK(count_op(b, "silu_mul") >= 1);   /* layer 0's dense MLP and the MoE arms */
    CHECK_EQ(count_op(b, "logits_gemm"), 1);
    for (int l = 0; l < 48; ++l) {
        const RecOp* a = find_op(b, "attn_paged", l);
        const RecOp* sp = find_op(b, "scale_rows", l);
        REQUIRE(a && sp);
        CHECK_EQ(pint(a, "window"), l % 4 == 0 ? 0 : 512);
        CHECK_EQ(pint(a, "gqa"), l % 4 == 0 ? 6 : 9);
        CHECK_EQ(pstr(sp, "act"), std::string("softplus"));
        CHECK_EQ(pint(sp, "n"), 128);
    }
    const RecOp* q = find_op(b, "rope", 0);
    const RecOp* kv = find_op(b, "rope", 1);
    REQUIRE(q && kv);
    CHECK_EQ(pint(q, "rotary_dim"), 64);      /* global: partial rotary 0.5 */
    CHECK_EQ(pint(kv, "rotary_dim"), 64);
    CHECK(pflt(q, "yarn_factor") > 1.0);
    q = find_op(b, "rope", 2);
    kv = find_op(b, "rope", 3);
    REQUIRE(q && kv);
    CHECK_EQ(pint(q, "rotary_dim"), 128);      /* sliding: full rotary */
    CHECK_EQ(pint(kv, "rotary_dim"), 128);
    for (const auto& o : b.ops) if (o.resolved) CHECK(o.uses_declared);
}

TEST(prefill_and_decode_issue_a_liveness_safe_graph) {
    MetaKV k = laguna_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(laguna::declare(&b, k.meta(), &ctx), RAD_OK);
    for (int n : {1, 8}) {
        RadBatch batch = decode_batch();
        batch.n_tok = n;
        batch.max_q_len = n;
        RadCtx c{.b = &b, .batch = &batch};
        laguna::step(&c, &batch);
        CHECK_LINT(b, &c);
        CHECK(c.step_fail.empty());
    }
}

TEST(tensor_parallel_splits_heads_experts_and_the_dense_ffn) {
    for (int world : {1, 2, 4}) {
        for (int rank = 0; rank < world; ++rank) {
            MetaKV k = laguna_meta();
            RadBuilder b;
            RadBuildCtx ctx = build_ctx();
            ctx.world_size = world;
            ctx.rank = rank;
            REQUIRE_EQ(laguna::declare(&b, k.meta(), &ctx), RAD_OK);
            const RecWeight* q = find_w(b, "blk.0.attn_q.weight");
            const RecWeight* o = find_w(b, "blk.0.attn_output.weight");
            const RecWeight* gu = find_w(b, "blk.0.ffn_gate_up.weight");
            REQUIRE(q && o && gu);
            CHECK_EQ(q->d.shard, (int)RAD_SHARD_ROW);
            CHECK_EQ(o->d.shard, (int)RAD_SHARD_COL);
            CHECK_EQ(gu->d.shard, (int)RAD_SHARD_ROW);
            CHECK_EQ(gu->d.n_row_parts, 2);
            const rad::arch::Geom& g = laguna::models[rank].g;
            CHECK_EQ(q->d.shape[0], 48 / world * 128);
            CHECK_EQ(gu->d.shape[0], 2 * 12288 / world);
            if (world == 1) CHECK_EQ(count_op(b, "all_reduce"), 0);
            else            CHECK(count_op(b, "all_reduce") > 0);
            RadBatch batch = decode_batch();
            batch.n_tok = batch.max_q_len = 8;
            RadCtx c{.b = &b, .batch = &batch, .rank = rank, .world = world};
            laguna::step(&c, &batch);
            CHECK_LINT(b, &c);
            CHECK(c.step_fail.empty());
        }
    }
}

TEST(xs_2_1_is_a_second_geometry_with_40_layers_top_8_and_512_wide_experts) {
    MetaKV k = laguna_xs_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    REQUIRE_EQ(laguna::declare(&b, k.meta(), &ctx), RAD_OK);
    CHECK_EQ(count_op(b, "attn_paged"), 40);
    for (int l = 0; l < 40; ++l) {
        const RecOp* a = find_op(b, "attn_paged", l);
        REQUIRE(a);
        CHECK_EQ(pint(a, "window"), l % 4 == 0 ? 0 : 512);
        CHECK_EQ(pint(a, "gqa"), l % 4 == 0 ? 6 : 8); /* 48/8 global, 64/8 sliding */
    }
    const RecWeight* gu = find_w(b, "blk.0.ffn_gate_up.weight"); /* the dense layer 0 MLP */
    REQUIRE(gu);
    CHECK_EQ(gu->d.shape[0], 2 * 8192);
    RadBatch batch = decode_batch();
    batch.n_tok = batch.max_q_len = 8;
    RadCtx c{.b = &b, .batch = &batch};
    laguna::step(&c, &batch);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());
}

TEST(xs_2_1_splits_heads_and_the_dense_ffn_over_tp2) {
    MetaKV k = laguna_xs_meta();
    RadBuilder b;
    RadBuildCtx ctx = build_ctx();
    ctx.world_size = 2;
    ctx.rank = 0;
    REQUIRE_EQ(laguna::declare(&b, k.meta(), &ctx), RAD_OK);
    const RecWeight* q = find_w(b, "blk.0.attn_q.weight");
    const RecWeight* gu = find_w(b, "blk.0.ffn_gate_up.weight");
    REQUIRE(q && gu);
    CHECK_EQ(q->d.shape[0], 48 / 2 * 128);
    CHECK_EQ(gu->d.shape[0], 2 * 8192 / 2);
    CHECK(count_op(b, "all_reduce") > 0);
    RadBatch batch = decode_batch();
    batch.n_tok = batch.max_q_len = 8;
    RadCtx c{.b = &b, .batch = &batch, .rank = 0, .world = 2};
    laguna::step(&c, &batch);
    CHECK_LINT(b, &c);
    CHECK(c.step_fail.empty());
}

TEST(refuses_each_size_the_other_size_s_routing) {
    RadBuildCtx ctx = build_ctx();
    MetaKV xs = laguna_xs_meta(10); /* 40 layers, top-10: nobody ships this */
    RadBuilder b1;
    CHECK_EQ(laguna::declare(&b1, xs.meta(), &ctx), RAD_E_UNSUPPORTED);
    MetaKV s = laguna_meta(8);    /* 48 layers, top-8: likewise */
    RadBuilder b2;
    CHECK_EQ(laguna::declare(&b2, s.meta(), &ctx), RAD_E_UNSUPPORTED);
}

RAD_TEST_MAIN()
