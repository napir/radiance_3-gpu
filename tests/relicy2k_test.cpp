#define RAD_ARCH_NO_EXPORTS 1
#include "arch_fakes.h"
#include "../arch/relicy2k/relicy2k.cpp"

namespace {
MetaKV relic_config() {
    RadModelMeta m{};
    m.n_layers = 50;
    m.n_embd = 4480;
    m.n_ff = 22400;
    m.n_head = 64;
    m.n_head_kv = 8;
    m.head_dim = 128;
    m.n_vocab = m.n_ctx_train = 131072;
    m.rms_eps = 1e-6f;
    m.rope_theta = 1000000.f;
    MetaKV kv(m);
    std::string kinds;
    for (int l = 0; l < 50; ++l) {
        if (l) kinds += ' ';
        kinds += l % 5 == 4 ? "full_attention" : "sliding_attention";
    }
    kv.set("model_type", "qwen3").set("architectures", "Y2kSwaForCausalLM")
      .set("rope_local_base_freq", "10000").set("hidden_act", "silu")
      .set("use_sliding_window", "1").set("sliding_window", "1024")
      .set("layer_types", kinds.c_str());
    return kv;
}

void iq8r(RadBuilder& b) {
    const auto head = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    auto trunk = head;
    rad_enc_copy_str(trunk.transform, "fwht128");
    b.encs = {{"token_embd", rad_enc_plain(RAD_BF16)}, {"blk.", trunk}, {"output.weight", head}};
}
}

TEST(relicy2k_bf16_declares_per_layer_windows_and_rotary_bases) {
    auto cfg = relic_config();
    RadBuilder b;
    auto ctx = build_ctx();
    REQUIRE_EQ(relicy2k::declare(&b, cfg.meta(), &ctx), RAD_OK);
    REQUIRE_EQ(count_op(b, "attn_paged"), 50);
    REQUIRE_EQ(count_op(b, "rope"), 100);
    for (int i = 0; i < 50; ++i) {
        const bool full = i % 5 == 4;
        CHECK_EQ(pint(find_op(b, "attn_paged", i), "window"), full ? 0 : 1024);
        for (int j : {2 * i, 2 * i + 1})
            CHECK_EQ(pflt(find_op(b, "rope", j), "theta"), full ? 1000000.0 : 10000.0);
    }
}

TEST(relicy2k_preserves_every_fifth_layer_across_the_local_window) {
    auto cfg = relic_config();
    RadBuilder b;
    iq8r(b);
    auto ctx = build_ctx();
    REQUIRE_EQ(relicy2k::declare(&b, cfg.meta(), &ctx), RAD_OK);
    auto prefill = kit(b, {}, {128}, 1000);
    auto decode = kit(b, {1}, {}, 1128);
    for (const auto* input : {prefill.get(), decode.get()}) {
        auto passes = run_passes(b, relicy2k::step, {input}, 0, 1);
        CHECK_PASSES(b, passes);
    }
    REQUIRE_EQ(b.kv_groups.size(), 2u);
    CHECK_EQ(b.kv_groups[0].d.kind, RAD_KV_WINDOW);
    CHECK_EQ(b.kv_groups[0].d.window, 1024);
    CHECK_EQ(b.kv_groups[1].d.kind, RAD_KV_FULL);
    REQUIRE_EQ(b.binds.size(), 50u);
    for (int i = 0; i < 50; ++i) {
        CHECK_EQ(b.binds[i].first, i);
        CHECK_EQ(b.binds[i].second, i % 5 == 4 ? 2u : 1u);
    }
}

TEST(relicy2k_rejects_invalid_geometry_schedule_and_quantization) {
    auto cfg = relic_config();
    for (int rank : {0, 1}) {
        RadBuilder b;
        iq8r(b);
        auto ctx = build_ctx(rank, 2);
        CHECK_EQ(relicy2k::declare(&b, cfg.meta(), &ctx), RAD_E_UNSUPPORTED);
    }
    auto ctx = build_ctx();
    RadBuilder b;
    iq8r(b);
    b.encs.insert(b.encs.begin(), {"blk.2.ffn_down", rad_enc_plain(RAD_BF16)});
    CHECK_EQ(relicy2k::declare(&b, cfg.meta(), &ctx), RAD_E_DTYPE);
    RadBuilder bad;
    std::string kinds = rad_meta_gets(cfg.meta(), "layer_types", "");
    kinds.replace(0, std::strlen("sliding_attention"), "full_attention");
    cfg.set("layer_types", kinds.c_str());
    CHECK_EQ(relicy2k::declare(&bad, cfg.meta(), &ctx), RAD_E_UNSUPPORTED);
    cfg.set("layer_types", "sliding_attention");
    CHECK_EQ(relicy2k::declare(&bad, cfg.meta(), &ctx), RAD_E_FORMAT);
}

RAD_TEST_MAIN()
